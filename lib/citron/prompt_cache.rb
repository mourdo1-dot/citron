require 'digest'
require 'fileutils'
require 'tmpdir'
require_relative 'generation'
require_relative 'session_codec'

module Citron
  # File-backed checkpoints spill to a file in TMPDIR that is unlinked as soon as
  # it is opened: they cost disk space instead of memory, and the space is
  # freed whenever the process exits. The page cache keeps recent ones warm.
  class SpillFile
    def self.open
      path = File.join(Dir.tmpdir,"citron-#{Process.pid}-#{Random.rand(1<<32).to_s(16)}")
      flags = File::RDWR | File::CREAT | File::EXCL | File::BINARY
      # Let Windows unlink the live spill handle, including on abrupt exit.
      flags |= File::SHARE_DELETE if defined?(File::SHARE_DELETE)
      io = File.open(path,flags,0600)
      begin
        File.unlink(path)
      rescue Errno::EACCES, Errno::EPERM
        # Windows keeps an open file's name unless it was opened for sharing delete: remove it at exit instead.
        at_exit { File.delete(path) rescue nil }
        io.define_singleton_method(:close) { super(); File.delete(path) rescue nil }
      end
      io
    rescue SystemCallError
      io&.close
      raise
    end

    def initialize(slot_bytes)
      @io = self.class.open
      @slot, @free, @refs = slot_bytes, [], []
    end

    # Save each state range directly, without joining a whole checkpoint in RAM.
    def store(parts)
      raise ArgumentError, 'checkpoint larger than its slot' if parts.sum(&:bytesize) > @slot
      index = @free.last || @refs.size
      pos = index*@slot
      parts.each do |data|
        raise IOError, 'short checkpoint write' unless @io.pwrite(data,pos) == data.bytesize
        pos += data.bytesize
      end
      @free.pop
      @refs[index] = 1
      index
    end

    def load(index,sizes)
      pos = index*@slot
      sizes.map do |bytes|
        data = @io.pread(bytes,pos)
        raise IOError, 'short checkpoint read' unless data.bytesize == bytes
        pos += bytes
        data
      end
    end

    # An unkeyed fork may still use a checkpoint held by the parked branch.
    def retain(index) = @refs[index] += 1
    def release(index)
      @refs[index] -= 1
      @free << index if @refs[index].zero?
    end
    def close = @io.close
  end

  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    class Cancelled < StandardError; end
    SPACING = 8192
    PARK_LOSS = 2048
    # Upstream 446456c: older recurrent checkpoints may be thinned relative
    # to their distance from the active tail. Windows keeps its dense policy
    # and budget by default since the optimum depends on actual rewind patterns.
    GROWTH = 0.5
    def self.thin_checkpoints(positions, tail, protected: [])
      kept = [tail]
      older = positions.select { |n| n < tail }.sort.reverse
      older.each_with_index do |n,i|
        newer = kept.last
        kept << n if protected.include?(n) || newer - (older[i+1] || 0) > [SPACING, GROWTH*(tail-newer)].max
      end
      kept.drop(1)
    end
    # A parked conversation lends its start to another one when at least this many tokens are shared (copy_start).
    SHARED_MIN = 4096
    MAX_CHECKPOINTS = 32
    # After horrified-dev/citron 3953094. A new chat, a subagent or another OpenCode session shares the client's
    # system prompt with the cached conversation, but has its own cache key, so it used to start from nothing
    # (OpenCode's ~25K-token system prompt read again, ~15 s). The checkpoint where the system prompt ends is kept
    # as a branch, for the last few system prompts, across conversations; a request with another key starts there
    # when its tokens up to it are the same.
    BRANCHES = 3
    # Sessions kept in a file between runs (--cache-file): this header, then the fingerprint of everything the
    # saved rows and states depend on. At most STORE_LIMIT bytes of sessions, newest first.
    STORE = "citron sessions 1\n"
    STORE_LIMIT = 6 << 30
    SESSION_MAGIC = "CITRON-KV\x03".b
    CHECKPOINT_MAGIC = "CITRON-CKPT\x01".b
    # Append-only KV log record types. A record carries its KV entry index and
    # the token offset it starts at; RESET discards everything before it so a
    # divergent history can rewrite the log without touching the committed
    # prefix of a previous session.
    KV_RECORD = 0
    KV_RESET = 1
    KV_RECORD_HEADER = 25
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    attr_reader :cached_tokens

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, prefill_batch: nil,
                   storage: :ram, images: nil, store: nil)
      @thin_checkpoints = ENV['CITRON_CACHE_THIN'] == '1'
      raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      @file_backed = storage == :file
      @images = images
      # --cache-file keeps RAM-held sessions between runs; file-backed sessions live in unlinked temporary files.
      warn '[citron] cache: --cache-file is ignored with --cache-storage file' if store && @file_backed
      @store = @file_backed ? nil : store
      @branches = []
      @changes = 0
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @prefill_batch = prefill_batch
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @restored = false
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      save_sessions if @store && @target
      trim_parked(0,0)
      release_graph
      @spill&.close
    end

    # [used, budget, card size, budget known] and the GPU name, once the model is on the card.
    # The tokens whose state the device holds now (they can run past the last emitted token after a draft round).
    def live_tokens = @target ? @target.tokens.dup : []

    def vram
      ctx = @target&.first_context
      ctx && [Compute.vram(ctx), Compute.device_name(ctx)]
    end

    def loaded? = !@target.nil?

    # Allocate the model and verifier graphs without a prompt. The HTTP server
    # exposes this as POST /v1/load, so the arbiter owns loading before a request.
    def load(sampling:)
      return if loaded?
      bind(sampling, nil)
      @key = nil
      @cached_tokens = 0
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      self.checkpoints = {}
      @branches = []
      @slot_restored = false
    end

    # Persist the live conversation. The target KV is an append-only log of
    # length-tagged records in "#{path}.kv": a save reads only the KV added
    # since the previous save and appends it, never rewriting the whole KV.
    # The small session state file (which carries the manifest: committed KV
    # size, token count and generation) is written to a temporary file and
    # renamed last, so it is the atomic commit point: a crash mid-append leaves
    # the previous commit restorable, and the uncommitted tail is discarded by
    # the next save. The token/recurrent/draft snapshots are serialized with
    # SessionCodec.
    def save_session(path, fingerprint:)
      raise ArgumentError, 'model is not loaded' unless @target
      tokens = @target.tokens.dup
      raise ArgumentError, 'no live conversation to save' if tokens.empty?
      kv_path = "#{path}.kv"
      kv_bytes = @target.kv_bytes(tokens.size)
      images = @images&.save_entries(tokens)
      previous = read_manifest(path, fingerprint)
      raise ArgumentError, "existing slot is incompatible; choose a different filename" if File.file?(path) && !previous
      # Only trust the log up to the committed size; a larger file holds an
      # uncommitted tail from a crashed save, a smaller one is unusable.
      committed = previous && File.file?(kv_path) && File.size(kv_path) >= previous[:kv_size] ?
                  previous[:kv_size] : 0
      # Appending is lossless only while the live token history still extends
      # the committed one: a rewind with different tokens changes the prefix KV.
      incremental = !previous.nil? && committed == previous[:kv_size] &&
                    tokens.size >= previous[:tokens].size &&
                    tokens.first(previous[:tokens].size) == previous[:tokens]
      temporary = "#{path}.tmp.#{Process.pid}.#{rand(1 << 32)}"
      begin
        File.open(kv_path, File.exist?(kv_path) ? 'rb+' : 'wb+') do |kv|
          # Discard any uncommitted tail and continue appending at the commit
          # point; truncate leaves the position at the start of the file.
          kv.truncate(committed)
          kv.seek(committed)
          kv.write([KV_RESET,0,0,0].pack('CQ<Q<Q<')) unless incremental
          from = incremental ? previous[:tokens].size : 0
          entry = 0
          @target.each_kv(tokens.size, from: from) do |chunk|
            # Empty deltas add nothing; a full save keeps every entry index on
            # record so the log always describes the complete layout.
            unless incremental && chunk.empty?
              kv.write([KV_RECORD,entry,from,chunk.bytesize].pack('CQ<Q<Q<'))
              kv.write(chunk)
            end
            entry += 1
          end
          kv.flush
          kv.fsync
        end
        metadata = {version: 3, fingerprint: fingerprint, capacity: @capacity, configuration: @configuration,
                    tokens: tokens, target: @target.snapshot, draft: @drafter&.snapshot, images: images,
                    kv_bytes: kv_bytes, kv_size: File.size(kv_path),
                    generation: previous ? previous[:generation] + 1 : 1}
        File.open(temporary, 'wb') do |file|
          file.write(SESSION_MAGIC)
          SessionCodec.dump(metadata, file)
          file.flush
          file.fsync
        end
        File.rename(temporary, path)
        persist_checkpoints(path, fingerprint, metadata[:generation])
        [tokens.size, File.size(path) + File.size(kv_path)]
      ensure
        File.unlink(temporary) if File.exist?(temporary)
      end
    end

    # Load a saved conversation into the graph the server built with /v1/load.
    # The session is rejected if the model, capacity, draft or graph configuration
    # differs: those layouts cannot be reinterpreted safely. Only the committed
    # prefix of the KV log is replayed; an uncommitted tail from a crashed save
    # is ignored.
    def restore_session(path, fingerprint:)
      raise ArgumentError, 'model is not loaded' unless @target
      kv_path = "#{path}.kv"
      bytes = File.size(path) + (File.file?(kv_path) ? File.size(kv_path) : 0)
      metadata = File.open(path, 'rb') do |file|
        raise ArgumentError, 'not a Citron session file' unless file.read(SESSION_MAGIC.bytesize) == SESSION_MAGIC
        SessionCodec.load(file)
      end
      raise ArgumentError, 'unsupported session version' unless metadata.is_a?(Hash) && metadata[:version] == 3
      raise ArgumentError, 'session belongs to another model' unless metadata[:fingerprint] == fingerprint
      raise ArgumentError, 'session capacity mismatch' unless metadata[:capacity] == @capacity
      raise ArgumentError, 'session graph configuration mismatch' unless metadata[:configuration] == @configuration
      draft = metadata[:draft]
      raise ArgumentError, 'session draft configuration mismatch' unless draft.nil? == @drafter.nil?
      tokens = metadata[:tokens]
      raise ArgumentError, 'invalid session tokens' unless tokens.is_a?(Array) && tokens.size <= @capacity
      # Image tokens resolve against the encoder; a vision session restores its
      # prepared images before the rope replays positions from the token history.
      if tokens.any?(&:negative?)
        raise ArgumentError, 'session contains image tokens' unless @images
        entries = metadata[:images]
        raise ArgumentError, 'session image data is missing' unless entries.is_a?(Array) && !entries.empty?
        @images.restore(entries)
      end
      expected = metadata[:kv_bytes]
      committed = metadata[:kv_size]
      raise ArgumentError, 'invalid session manifest' unless committed.is_a?(Integer) && !committed.negative?
      raise ArgumentError, 'truncated session KV file' unless File.file?(kv_path) && File.size(kv_path) >= committed
      chunks, total = replay_kv(kv_path, committed)
      raise ArgumentError, 'session KV length mismatch' unless total == expected
      restored_checkpoints = load_checkpoints(path, fingerprint, metadata[:generation])
      @target.transfer_kv(tokens.size, chunks, tokens.size)
      @target.tokens.replace(tokens)
      @target.rewind(tokens.size, metadata[:target])
      @drafter&.rewind(draft)
      self.checkpoints = restored_checkpoints
      @branches = []
      @key = nil
      @cached_tokens = tokens.size
      @slot_restored = true
      [tokens.size, bytes]
    end

    # Replacing the table returns slots that no checkpoint uses any more.
    private def checkpoints=(table)
      if @spill
        live = table.values.map { |target,_| target.first }
        @checkpoints.each_value { |target,_| @spill.release(target.first) unless live.include?(target.first) }
      end
      @checkpoints = table
    end

    # Position 0 has no checkpoint: nil states reset the target.
    private def saved_state(entry)
      target, draft = entry
      return [target,draft] unless @file_backed && target
      slot, sizes, history = target
      parts = @spill.load(slot,sizes)
      draft = [draft[0],draft[1],parts.pop(draft.last)] if draft
      [[parts,history],draft]
    end

    private def snapshot
      target, draft = @target.snapshot, @drafter&.snapshot
      return [target,draft] unless @file_backed

      # The target and drafter share one slot. Keep the embedding history
      # and draft ring positions with the range lengths in memory.
      parts = target.first
      if draft
        first, next_pos, ranges = draft
        parts += ranges
        draft = [first,next_pos,ranges.size]
      end
      @spill ||= SpillFile.new(state_bytes)
      [[@spill.store(parts),parts.map(&:bytesize),target.last],draft]
    end

    # prefix_at: where the static system/tools prefix ends (PolyStrata's prefix_at). A checkpoint is kept there, so a
    # new chat, a subagent or a compacted conversation with the same system prompt reads only its own messages.
    # progress: called with (tokens of the prompt in place, of them reused from the cache) while the prompt is read.
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, prefix_at: nil, stops: [], progress: nil, &emit)
      @thin_request_stops = stops.uniq.sort.last(12) if @thin_checkpoints
      @pinned = prefix_at if prefix_at
      sampling = sampling.for_generation(@vocab, ids)
      if @slot_restored
        # A restored graph is only valid for the configuration it was saved
        # with. A different sampling config needs a fresh graph; do not park the
        # incompatible GPU layout.
        release_graph if configuration_key(sampling) != @configuration
        @key = key
        @slot_restored = false
      end
      bind(sampling,ids.size-1)
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = saved_state(@checkpoints[position])
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        self.checkpoints = @checkpoints.reject { |n,_| n > position }
        @branches.delete_if { |n| n > position }
      end
      # The branch a request starts from, or the one it will save, is the newest.
      @branches << @branches.delete(prefix_at) if prefix_at && @branches.include?(prefix_at)
      @changes += 1
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      progress&.call(@cached_tokens, @cached_tokens)
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        stop = prefix_at if prefix_at && prefix_at > pos && prefix_at < stop
        # Turn boundaries where the next request will part from this one (Server#turn_stops); kept among the
        # last eight non-grid checkpoints.
        stop = [stop, *stops.select { |n| n > pos && n < stop }].min if stops && !stops.empty?
        draft_prefill_from = pos if @drafter
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos), ahead: ids.slice(stop,SPACING) || []) do |first,n|
          progress&.call(first+n, @cached_tokens)
          timings&.advance_prompt(n)
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop, branch: stop == prefix_at)
        draft_prefill_from = nil
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      # A client can disconnect on the final prompt event. Queue features
      # before calling it so the live target and drafter agree on position.
      @drafter&.inject(boundary,1,defer:true)
      timings&.finish_prompt
      if @drafter
        # Schedule sampled proposals before drawing each candidate. Keep
        # sampled learning separate so it does not change the greedy chooser.
        # Fixed mode bypasses the adaptive estimator but retains its cutoff.
        persist = ENV['CITRON_DFLASH2_PERSIST'] != '0'
        if sampling.greedy_throughout?
          adaptive = persist ? (@adaptive ||= DFlash2::AdaptiveWindow.new) : DFlash2::AdaptiveWindow.new
        elsif ENV.fetch('CITRON_DFLASH2_SAMPLED','adaptive') != 'fixed'
          adaptive = persist ? (@sampled_adaptive ||= DFlash2::CausalAdaptiveWindow.new) : DFlash2::CausalAdaptiveWindow.new
        end
        switch = persist ? (@rate_switch ||= DFlash2::RateSwitch.new) : nil
        rounds,emitted,proposed,accepted,elapsed = DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),0.35,adaptive,history:ids,rate_switch:switch,&emit)
        if rounds.to_i.positive? || elapsed[:plain_tokens].positive?
          warn format('[citron] dflash2: %d rounds, %d of %d drafted tokens accepted (%.0f%%), %.2f tokens per round; ' \
                      'draft %.2fs, verify %.2fs, commit %.2fs; %d tokens decoded plainly in %.2fs%s', rounds, accepted, proposed,
                      100.0*accepted/[proposed,1].max, (emitted-elapsed[:plain_tokens]-elapsed[:lookup_rounds]-elapsed[:lookup_accepted]).to_f/[rounds,1].max, elapsed[:inject_and_draft],
                      elapsed[:verify], elapsed[:commit], elapsed[:plain_tokens], elapsed[:plain],
                      adaptive ? (sampling.greedy_throughout? ? ' (adaptive window)' : ' (sampled: adaptive window)') : ' (sampled: fixed window)')
          if elapsed[:lookup_rounds].to_i.positive?
            warn format('[citron] prompt lookup: %d rounds copied from the conversation, %d of %d tokens accepted (%.0f%%), %.2fs',
                        elapsed[:lookup_rounds], elapsed[:lookup_accepted], elapsed[:lookup_proposed],
                        100.0*elapsed[:lookup_accepted]/[elapsed[:lookup_proposed],1].max, elapsed[:lookup])
          end
        end
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue Cancelled
      preserve_after_disconnect(draft_prefill_from)
      raise
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    ensure
      @thin_request_stops = nil if @thin_checkpoints
    end

    private

    def preserve_after_disconnect(draft_prefill_from)
      if draft_prefill_from
        # The target can be ahead of the drafter, which may have discarded
        # earlier rows in expectation of a complete sliding window. Restore
        # both to the same fully captured checkpoint (or to the empty root).
        pos = @checkpoints.keys.select { |n| n <= draft_prefill_from }.max || 0
        target_state, draft_state = saved_state(@checkpoints[pos])
        @target.rewind(pos,target_state)
        @drafter.rewind(draft_state)
        self.checkpoints = @checkpoints.select { |n,_| n <= pos }
        @branches.delete_if { |n| n > pos }
      else
        # Decode yields only after target commit and queued feature injection.
        # Complete that injection before another request can use the arenas.
        @drafter&.flush_injection
      end
    rescue StandardError
      # A cancellation must not hide a second, genuine recovery failure.
      release_graph
      raise
    end

    def configuration_key(sampling)
      batch = @prefill_batch || Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      candidates = Sampling::MAX_TOP_K
      [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
    end

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = @prefill_batch || Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      # The head always returns the 64 best candidates and top-k is applied on the host (Sampling#target), so a
      # request with another top-k or a greedy one (OpenCode's title request) reuses the loaded model instead of
      # rebuilding it (~8 s, and the cached conversation is moved out and back). Penalties stay in the graph.
      candidates = Sampling::MAX_TOP_K
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      if @configuration
        warn format('[citron] rebuilding the model graph for new sampling settings (presence penalty %s -> %s, repetition %s -> %s)',
                    @configuration[2], key[2], @configuration[3], key[3])
      end
      park(@session_limit) if @target
      release_graph
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Graph.extra_vram['DFlash2 drafter'] = draft.vram_bytes if draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:nil, # general tails: the first request's length must not shape the rest
                         extra_vram_bytes:@draft ? (File.size(@draft)*1.05).to_i + 64*1024**2 : 0) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
      restore_sessions if @store && !@restored
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      # Compare complete spans in Ruby's native array loop. A mismatch still
      # needs its exact position to select the correct recurrent checkpoint.
      while n + 4096 <= max && ids[n,4096] == tokens[n,4096]
        n += 4096
      end
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = if !reuse || live.empty?
                 0
               elsif key == @key
                 reusable(live,@checkpoints,ids,boundary)
               else
                 # Another conversation: it may start at a branch (where a system prompt ends) whose tokens it shares.
                 shared_branch(live,ids,boundary)
               end
      report_divergence(live,ids,active) if reuse && key == @key && !live.empty?
      best = nil
      position = active
      shared = shared_at = nil
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          if key.nil? && n*4 < entry.tokens.size
            # Too little of this conversation to take it over, but its start can be copied (below).
            shared, shared_at = entry, n if !@file_backed && n >= SHARED_MIN && n > (shared_at || 0)
            next
          end
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        resume(best,position)
      elsif shared && shared_at > position
        copy_start(shared,shared_at)
        position = shared_at
      elsif !live.empty? && (key != @key || (reuse && !key && (@checkpoints.keys.max || 0) - active > PARK_LOSS))
        # Park the live conversation whenever the new request drops more than PARK_LOSS tokens of its prompt history
        # (upstream: half of all its tokens; a long reply alone never parks). OpenCode's subagents share a large system prompt, so they shared over half of an early
        # conversation and wiped its cache; now it waits in RAM like PolyStrata's conversation cache.
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories, past the branch this one starts from.
        @branches = @branches.select { |n| n <= position && @checkpoints.key?(n) }
        self.checkpoints = @checkpoints.slice(*@branches)
        warn format('[citron] cache: new conversation starts at the shared system prompt (%d tokens)', position) if position.positive?
      end
      position
    end

    def shared_branch(live, ids, boundary)
      @branches.select { |n| n <= boundary && n <= live.size && @checkpoints.key?(n) && live[0,n] == ids[0,n] }.max || 0
    end

    # 2026-12-16 15:00: OpenCode's conversation summary (no tools, so it shares only 11 tokens with the chat) took the
    # card, the 194K-token chat was parked, and the first request after the summary (tools and system prompt again,
    # then the summary) shared only its first ~30K tokens with that parked chat: under a quarter of it, so it was
    # read from zero (48,358 tokens, 25 s). A parked conversation in RAM can lend its start without being taken
    # over: its KV up to a checkpoint is copied to the card and it stays parked for the chat it belongs to.
    def copy_start(entry,position)
      park if !@target.tokens.empty? && (@checkpoints.keys.max || 0) > PARK_LOSS
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      @target.tokens.replace(entry.tokens.first(position))
      target,draft = saved_state(entry.checkpoints.fetch(position))
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @branches = @branches.select { |n| @checkpoints.key?(n) }
      warn format('[citron] cache: the first %d tokens were copied from a parked conversation (%d tokens) that shares them', position, entry.tokens.size)
    end

    def resume(entry,position)
      park unless entry.key && entry.key == @key
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      @target.tokens.replace(entry.tokens.first(position))
      state = position == entry.tokens.size ? [entry.target,entry.draft] : entry.checkpoints.fetch(position)
      target,draft = saved_state(state)
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = {}
      @checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @checkpoints.each_value { |t,_| @spill.retain(t.first) } if @file_backed
    ensure
      discard(entry)
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def discard(entry)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    def trim_parked(count, reserved_bytes)
      discard(@parked.shift) while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      if @key && (old = @parked.find { |entry| entry.key == @key })
        @parked.delete(old)
        discard(old)
      end
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      kv = @file_backed ? SpillFile.open : []
      begin
        @target.transfer_kv(tokens.size,kv)
        if tip
          target,draft = tip
          @spill&.retain(target.first)
          points[tokens.size] = tip
        else
          target,draft = snapshot
        end
        points.each_value { |state,_| @spill.retain(state.first) } if @file_backed
      rescue StandardError
        kv.close if @file_backed
        raise
      end
      @parked << Parked.new(@key,tokens.dup,kv,target,draft,points,bytes)
    end

    # Why a turn reads old tokens again: the prompt stopped matching the cached conversation at token `same`, and the
    # recurrent layers can only go back to a saved checkpoint at or before it. CITRON_CACHE_LOG=0 turns this off.
    def report_divergence(live, ids, kept)
      return if ENV['CITRON_CACHE_LOG'] == '0'
      same = 0
      max = [live.size, ids.size].min
      same += 1 while same < max && ids[same] == live[same]
      return if same == live.size || ids.size - kept < 64
      text = ->(list) { list.map { |i| Vocab.piece(@vocab,i).dup.force_encoding('UTF-8').scrub }.join.gsub(/\s+/,' ')[0,90] }
      warn format('[citron] cache: the prompt differs from the cached conversation at token %d of %d; back to the checkpoint at %d, so %d tokens are read again',
                  same, live.size, kept, ids.size - kept)
      warn "[citron] cache:   before: #{text.(live[[same-12,0].max...same])}"
      warn "[citron] cache:   cached: #{text.(live[same,24] || [])}"
      warn "[citron] cache:   now:    #{text.(ids[same,24] || [])}"
    rescue StandardError => e
      warn "[citron] cache: divergence report failed: #{e.message}"
    end

    def checkpoint(position, branch: false)
      # Keep the 8K grid, the system-prefix end and the newest earlier prompt boundaries (a reply continued after a
      # thinking wrap-up adds a boundary of its own; the next turn still rewinds to the turn's own prompt end).
      kept = @checkpoints.dup
      extra = kept.keys.reject { |n| (n % SPACING).zero? || n == @pinned || @branches.include?(n) }
      # Keep the last eight turn boundaries, not one: OpenCode rewrites a recent turn (drops old thinking, swaps a tool
      # result for a pruned one), and an exact boundary there saves re-reading up to 8K tokens from the 8K grid.
      # (2026-12-16: twelve, so the uncut-thinking stops of Server#turn_stops outlast a few turns.)
      if @thin_checkpoints
        protected = (extra.last(12) + (@thin_request_stops || []) + @branches + [@pinned]).compact.uniq
        survivors = PromptCache.thin_checkpoints(kept.keys,position,protected:protected)
        # Replacing a checkpoint at exactly this position must release its
        # previous spill slot through checkpoints= before saving the new one.
        kept.select! { |n,_| survivors.include?(n) }
      else
        extra[0...-12].each { |n| kept.delete(n) }
      end
      bytes = state_bytes
      if bytes > @budget
        self.checkpoints = kept
        return
      end
      if branch
        @branches << position unless @branches.include?(position)
        while @branches.size > BRANCHES
          old = @branches.shift
          kept.delete(old) unless (old % SPACING).zero? || protected&.include?(old)
        end
      end
      while !kept.empty? && (kept.size >= MAX_CHECKPOINTS || (kept.size+1)*bytes + parked_bytes > @budget)
        # Branches outlive the checkpoints of the conversation around them.
        old = kept.each_key.find { |n| !protected.include?(n) } if protected
        old ||= kept.each_key.find { |n| !@branches.include?(n) } || kept.each_key.first
        kept.delete(old)
        @branches.delete(old)
      end
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
    end

    # The session state file doubles as the manifest: it is small, rewritten on
    # every save and renamed atomically last, which makes it the single commit
    # point for the append-only KV log beside it. A stale, corrupt or
    # incompatible manifest simply forces a full rewrite of the log.
    def read_manifest(path, fingerprint)
      return nil unless File.file?(path)
      File.open(path, 'rb') do |file|
        return nil unless file.read(SESSION_MAGIC.bytesize) == SESSION_MAGIC
        metadata = SessionCodec.load(file)
        return nil unless metadata.is_a?(Hash) && metadata[:version] == 3
        return nil unless metadata[:fingerprint] == fingerprint
        return nil unless metadata[:capacity] == @capacity
        return nil unless metadata[:configuration] == @configuration
        return nil unless metadata[:tokens].is_a?(Array)
        return nil unless metadata[:kv_size].is_a?(Integer) && !metadata[:kv_size].negative?
        return nil unless metadata[:generation].is_a?(Integer) && metadata[:generation].positive?
        metadata
      end
    rescue StandardError
      nil
    end

    # Replay the committed prefix of the append-only KV log into one chunk per
    # entry. Records past the committed size are an uncommitted tail from a
    # crashed save and are never read; a record straddling the commit point is
    # uncommitted and stops the replay.
    def replay_kv(kv_path, committed)
      chunks, total = [], 0
      File.open(kv_path, 'rb') do |file|
        while (start = file.pos) < committed
          header = file.read(KV_RECORD_HEADER)
          break unless header && header.bytesize == KV_RECORD_HEADER
          break if start + KV_RECORD_HEADER > committed
          type, entry, _from, size = header.unpack('CQ<Q<Q<')
          break if start + KV_RECORD_HEADER + size > committed
          raise ArgumentError, 'unknown session KV record type' unless [KV_RECORD, KV_RESET].include?(type)
          if type == KV_RESET
            chunks, total = [], 0
            next
          end
          chunk = file.read(size)
          raise ArgumentError, 'truncated session KV' unless chunk && chunk.bytesize == size
          chunks[entry] = (chunks[entry] || +''.b).b << chunk
          total += size
        end
      end
      [chunks.each_with_index.map { |chunk, _| chunk || +''.b }, total]
    end

    # Checkpoint files live beside the session file, one per turn-boundary
    # position, so vram-mux can score and evict them model-agnostically.
    def persist_checkpoints(path, fingerprint, generation)
      Dir.glob("#{path}.ckpt.*").each { |stale| File.unlink(stale) }
      stamp = Time.now.to_i
      @checkpoints.each do |position, states|
        target_state, draft_state = states
        checkpoint_path = "#{path}.ckpt.#{position}"
        temporary = "#{checkpoint_path}.tmp.#{Process.pid}.#{rand(1 << 32)}"
        begin
          File.open(temporary, 'wb') do |file|
            file.write(CHECKPOINT_MAGIC)
            SessionCodec.dump({version: 1, position: position, timestamp: stamp,
                               key: @key, fingerprint: fingerprint, generation: generation}, file)
            SessionCodec.dump(target_state, file)
            SessionCodec.dump(draft_state, file)
            file.flush
            file.fsync
          end
          File.rename(temporary, checkpoint_path)
        ensure
          File.unlink(temporary) if File.exist?(temporary)
        end
      end
    end

    def load_checkpoints(path, fingerprint, generation)
      checkpoints = {}
      Dir.glob("#{path}.ckpt.*").sort.each do |checkpoint_path|
        next unless File.file?(checkpoint_path) && checkpoint_path.match?(/\.ckpt\.\d+\z/)
        File.open(checkpoint_path, 'rb') do |file|
          unless file.read(CHECKPOINT_MAGIC.bytesize) == CHECKPOINT_MAGIC
            raise ArgumentError, 'not a Citron checkpoint file'
          end
          metadata = SessionCodec.load(file)
          unless metadata.is_a?(Hash) && metadata[:version] == 1
            raise ArgumentError, 'unsupported checkpoint version'
          end
          unless metadata[:fingerprint] == fingerprint
            raise ArgumentError, 'checkpoint belongs to another model'
          end
          # If a crash interrupted checkpoint replacement, only the matching generation is safe.
          next unless metadata[:generation] == generation
          position = metadata[:position]
          checkpoints[position] = [SessionCodec.load(file), SessionCodec.load(file)]
        end
      end
      checkpoints
    end

    public

    # Writes the sessions (the live one and the parked ones, newest first, up to STORE_LIMIT) to the cache file.
    # Called when the server stops and by the server's idle saver; skipped when nothing changed since the last save.
    def save_sessions
      return unless @store && !@file_backed && @target && @changes != @saved_changes
      entries = @parked.dup
      live = live_entry
      entries << live if live
      # Image tokens are IDs into this run's Images table, which starts empty after a restart: a session holding
      # a picture would read another picture (or none) when restored, so it is not written.
      entries.reject! { |entry| entry.tokens.any?(&:negative?) }
      kept, bytes = [], 0
      entries.reverse_each do |entry|
        break if bytes+entry.bytes > STORE_LIMIT
        kept.unshift(entry)
        bytes += entry.bytes
      end
      return if kept.empty?
      FileUtils.mkdir_p(File.dirname(@store))
      temporary = "#{@store}.#{Process.pid}.tmp"
      File.open(temporary,'wb') do |file|
        file.write(STORE,fingerprint,"\n")
        Marshal.dump([kept.map(&:to_a),@key],file)
      end
      File.delete(@store) if File.exist?(@store)
      File.rename(temporary,@store)
      @saved_changes = @changes
      warn format('[citron] cache: kept %d session(s) (%d MiB) in %s', kept.size, bytes >> 20, @store)
    rescue StandardError => e
      warn "[citron] cache: the sessions were not kept: #{e.message}"
      File.delete(temporary) if temporary && File.exist?(temporary)
    end

    private

    # The live conversation as a parked entry, without parking it (the device keeps it).
    def live_entry
      tokens = @target.tokens
      return if tokens.empty?
      bytes = @target.kv_bytes(tokens.size) + state_bytes*(1+@checkpoints.size) + tokens.size*8
      return if bytes > STORE_LIMIT
      kv = []
      @target.transfer_kv(tokens.size,kv)
      Parked.new(@key,tokens.dup,kv,@target.snapshot,@drafter&.snapshot,@checkpoints.dup,bytes)
    end

    # Everything the saved rows and states depend on: the model files and drafter, the context size, the sampling
    # configuration the graph was built for, and the code and shaders that lay the states out.
    def fingerprint
      root = File.expand_path('../..',__dir__)
      stamp = ->(path) { st = File.stat(path); [File.basename(path),st.size,st.mtime.to_i] }
      inputs = Dir[@model.path.sub(/-\d{5}-of-(\d{5})\.gguf\z/) { "-*-of-#{$1}.gguf" }]
      inputs << @draft if @draft.is_a?(String)
      # Files that only steer the request (HTTP, chat text, sampling, the draft loop's choices, logging) do not change
      # what a saved session holds, so editing them keeps the file usable (2026-12-16: every such edit discarded a
      # 140K-token session and cost a 90 s re-read).
      host_only = %w[server.rb chat.rb sampling.rb loop_guard.rb context_fit.rb log_tee.rb dflash2.rb console.rb]
      code = Dir[File.join(root,'lib/**/*.rb'),File.join(root,'build/{,workspace/}*.spv')].select { |f| File.file?(f) }
      code = code.reject { |f| host_only.include?(File.basename(f)) }.sort.map do |f|
        [f.delete_prefix(root),Digest::SHA256.file(f).hexdigest]
      end
      native = Dir[File.join(root,'build/citron-native/*.so')].sort.map(&stamp)
      Digest::SHA256.hexdigest(Marshal.dump([inputs.sort.map(&stamp),code,native,@capacity,@configuration,!!@looped,!!@langfix,
                                             !!@images,state_bytes,@target.kv_bytes(1024)]))
    end

    # Reads the sessions of an earlier run as parked ones (once, after the first graph is built).
    def restore_sessions
      @restored = true
      return unless @store && File.exist?(@store)
      entries = File.open(@store,'rb') do |file|
        next unless file.gets == STORE && file.gets&.chomp == fingerprint
        values, _key = Marshal.load(file)
        values.map { |v| Parked.new(*v) }
      end
      return warn("[citron] cache: #{@store} is from another build or model and was not read") unless entries
      entries.shift while !entries.empty? && (entries.size+@parked.size > @session_limit-1 || entries.sum(&:bytes)+parked_bytes > @budget)
      @parked = entries+@parked
      warn format('[citron] cache: %d session(s) (%d MiB) read from %s', entries.size, entries.sum(&:bytes) >> 20, @store)
    rescue StandardError => e
      warn "[citron] cache: #{@store} was not read: #{e.message}"
    end
  end
end
