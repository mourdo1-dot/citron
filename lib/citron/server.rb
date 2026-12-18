require 'json'
require 'securerandom'
require 'digest/sha2'
require 'uri'
require 'webrick'
require_relative '../citron'
require_relative 'chat'
require_relative 'prompt_cache'
require_relative 'loop_guard'
require_relative 'gpu_sensors'
require_relative 'context_fit'

# Server mode reads GGUF metadata more than once. Ignore the same unused
# string-array payloads as GGUF#value, but scan bounded chunks instead of
# seeking once per vocabulary entry. The serving/session fingerprint is unchanged.
module Citron
  module BufferedGgufHeader
    private

    def value(type, keep_array: false)
      return super unless type == 9
      element = number(4)
      length = number(10)
      if element != 8
        return read(length * GGUF::SIZES.fetch(element)).unpack(GGUF::FORMATS.fetch(element) + '*') if keep_array
        @io.seek(length * GGUF::SIZES.fetch(element), IO::SEEK_CUR)
        return {array_length: length}
      end
      pos = @io.pos
      base = pos
      buffer = ''.b
      length.times do
        at = pos - base
        if at + 8 > buffer.bytesize
          @io.seek(pos, IO::SEEK_SET)
          base = pos
          buffer = @io.read(64 * 1024) || ''.b
          at = 0
          raise EOFError if buffer.bytesize < 8
        end
        pos += 8 + buffer.unpack1('Q<', offset: at)
      end
      @io.seek(pos, IO::SEEK_SET)
      {array_length: length}
    end
  end
end
Citron::GGUF.prepend(Citron::BufferedGgufHeader) unless ENV['CITRON_BUFFERED_GGUF'] == '0'


module Citron
  # The draft file includes shared/output data and host tables, so its file
  # size overstates what the draft needs on the card. Use its planned GPU
  # arena plus an allowance while leaving the driver and placement caps alone.
  module ServerDraftArenaReservation
    def open(*args, extra_vram_bytes: 0, **options, &work)
      if Gem.win_platform? && extra_vram_bytes.positive? &&
         ENV['CITRON_STAGING'] != 'vram' && ENV['CITRON_DRAFT_PLAN_FILE'] != '1'
        arena = Graph.extra_vram['DFlash2 drafter'].to_i
        if arena.positive?
          reserve = [extra_vram_bytes, arena + 96 * 1024**2].min
          warn format('[citron] DFlash2 VRAM plan: %.0f MiB arena + allowance, %.0f MiB reserved',
                      arena / 1048576.0, reserve / 1048576.0)
          extra_vram_bytes = reserve
        end
      end
      super(*args,extra_vram_bytes:extra_vram_bytes,**options,&work)
    end
  end
  Qwen4Verifier.singleton_class.prepend(ServerDraftArenaReservation)
end

module Citron
  # The server may prefill one request in multiple checkpoint segments.
  # Do not release cache that a later segment of the same request will need.
  module ServerPromptResidency
    KEY = :citron_server_prompt_residency_end

    module Request
      def generate(ids, ...)
        old = Thread.current[KEY]
        Thread.current[KEY] = ids.size
        super
      ensure
        Thread.current[KEY] = old
      end
    end

    module Window
      def reach(tokens, prompt: false)
        finish = Thread.current[KEY] if prompt
        return super(tokens, prompt: prompt) unless finish
        if finish > @resident
          # Let normal lookahead grow the window without shrinking it first.
          @short = 0
          super(tokens, prompt: false)
        else
          super([tokens, finish].max, prompt: true)
        end
      end
    end
  end
  PromptCache.prepend(ServerPromptResidency::Request)
  ExpertFollowing::ContextResidency.prepend(ServerPromptResidency::Window)
end

module Citron
  # Read startup tensor regions in GGUF file order. Destination offsets and
  # native packing are unchanged; the original keyed order is retained.
  module ServerWeightFileOrder
    module OrderedValues
      def each_value
        return enum_for(:each_value) unless block_given?
        values.sort_by { |_,tensor,_| tensor.offset }.each { |value| yield value }
        self
      end
    end

    module GraphRun
      def run(...)
        if Gem.win_platform? && ENV['CITRON_WEIGHT_FILE_ORDER'] != 'off' &&
           is_a?(Qwen4VerifierGraph) && !@owner && @weights &&
           !@weights.singleton_class.ancestors.include?(OrderedValues)
          @weights.singleton_class.prepend(OrderedValues)
        end
        super
      end
    end
  end
  Graph.prepend(ServerWeightFileOrder::GraphRun)
end

module Citron
  class Server
    # Prepare the exact graph the first request would use. No dummy prompt,
    # generation, cache eviction or change to the session file fingerprint.
    class ServingCache < PromptCache
    # Called with the server's generation lock held. Reclaim only a parked
    # entry; the live target, checkpoints and persistent save stay untouched.
    def discard_oldest_for_memory(protected_key = nil)
      index = @parked.index { |entry| protected_key.nil? || entry.key != protected_key }
      return 0 unless index
      entry = @parked.delete_at(index)
      bytes = entry.bytes
      discard(entry)
      bytes
    end

      def prepare(sampling)
        return if @configuration
        bind(sampling, 0)
        @saved_changes = @changes
      rescue StandardError
        release_graph
        raise
      end

      def phase_change
        @rate_switch&.phase_change
      end

      def generate(ids, limit, prefix_at: nil, **options, &emit)
        @request_prefix_end = prefix_at
        super(ids, limit, prefix_at: prefix_at, **options, &emit)
      ensure
        @request_prefix_end = nil
      end

      private

      # A new keyed chat can arrive while a different, long conversation is
      # parked (including just after server restart). Borrow only the exact
      # system/tools prefix at an existing checkpoint, never the donor's key or
      # its user messages. The portable session and checkpoint formats stay the same.
      def select_session(key, ids, boundary, reuse)
        at = @request_prefix_end
        new_key = key && key != @key && @parked.none? { |entry| entry.key == key }
        position = super
        return position unless reuse && new_key && !@file_backed && at &&
                               ENV['CITRON_PARKED_PREFIX'] != '0' &&
                               at >= self.class::SHARED_MIN && position < at && at <= boundary

        prefix = ids.first(at)
        return position if prefix.any?(&:negative?)
        donor = @parked.reverse_each.find do |entry|
          entry.key != key && entry.checkpoints.key?(at) && entry.tokens.first(at) == prefix
        end
        return position unless donor

        # Stock selection already parked the old live chat if necessary.
        # Don't let copy_start park that chat again with the pruned checkpoints.
        self.checkpoints = {}
        copy_start(donor, at)
        self.checkpoints = @checkpoints.slice(at)
        @branches = [at]
        at
      end
    end

    class Timings
      attr_reader :predicted_n
      # Called with llama.cpp's prompt_progress fields during prefill.
      attr_accessor :on_progress

      def start_prompt(fresh, cached)
        @prompt_n, @cache_n = fresh, cached
        @predicted_n = 0
        @start = clock
        @processed = cached
        report_progress
      end

      def advance_prompt(n)
        @processed += n
        report_progress
      end

      def finish_prompt
        @decode_start = clock
        @processed = @cache_n + @prompt_n
        report_progress
      end

      private def report_progress
        @on_progress&.call(total: @cache_n + @prompt_n, cache: @cache_n, processed: @processed,
                           time_ms: (clock - @start).round)
      end

      def record_token
        @predicted_n += 1
        @last_token = clock
      end

      def to_h
        prompt_ms = @prompt_n.positive? ? @decode_start - @start : 0.0
        steps = [@predicted_n - 1, 0].max
        decode_ms = steps.positive? ? @last_token - @decode_start : 0.0
        {cache_n: @cache_n, prompt_n: @prompt_n, prompt_ms: prompt_ms,
         prompt_per_token_ms: @prompt_n.positive? ? prompt_ms / @prompt_n : 0.0,
         prompt_per_second: prompt_ms.positive? ? 1000 * @prompt_n / prompt_ms : 0.0,
         predicted_n: @predicted_n, predicted_ms: decode_ms,
         predicted_per_token_ms: steps.positive? ? decode_ms / steps : 0.0,
         predicted_per_second: decode_ms.positive? ? 1000 * steps / decode_ms : 0.0}
      end

      private def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)
    end

    # Token pieces can split a UTF-8 character or a requested stop sequence.
    # Hold the unfinished suffix until the next token or end of generation.
    class Output
      def initialize(stops, &emit)
        @stops, @emit = stops, emit
        @decoder = Encoding::Converter.new('UTF-8', 'UTF-16LE', invalid: :replace, undef: :replace)
        @pending = +''
      end

      def write(bytes)
        @pending << @decoder.convert(bytes).encode('UTF-8')
        if (at = @stops.filter_map { |s| @pending.index(s) }.min)
          @emit.call(@pending[0,at]) if at.positive?
          return false
        end
        keep = @stops.map do |s|
          [s.size-1, @pending.size].min.downto(1).find { |n| @pending.end_with?(s[0,n]) } || 0
        end.max || 0
        n = @pending.size - keep
        @emit.call(@pending.slice!(0,n)) if n.positive?
        true
      end

      def finish
        @pending << @decoder.finish.encode('UTF-8')
        @emit.call(@pending) unless @pending.empty?
      end
    end

    UI_DIRS = %w[deps/llama.cpp/ui/apps/chat/dist build/citron-ui/dist].map { |p| File.expand_path("../../#{p}", __dir__) }.freeze
    SAMPLE_FIELDS = %w[temperature reasoning_temperature top_k top_p min_p presence_penalty repetition_penalty].freeze

    def self.listen(path, host: '127.0.0.1', port: 8080, **options)
      # API-only serving is supported; the bundled UI is used only when built.
      ui = UI_DIRS.find { |dir| File.file?(File.join(dir, 'index.html')) }
      app = new(path, **options)
      server = app.http(host, port, ui)
      yield server if block_given?
      app.start_preload if ENV['CITRON_PRELOAD'] == '1'
      url_host = host.include?(':') ? "[#{host}]" : host
      warn "Citron chat UI at http://#{url_host}:#{port}/" if ui
      server.start
    ensure
      app&.close
    end

    def initialize(path, context_size:, draft: nil, looped: nil, langfix: false, gpu_index: nil, cache_sessions: 4, cache_ram: 8192, prefill_batch: nil, alias_name: nil,
                   cache_storage: :ram, mmproj: nil, model_id: nil, cache_file: nil, slot_save_path: nil, reasoning: Sampling::DEFAULT_EFFORT, seed: draft ? 42 : 1, max_output_tokens: nil, **sampling_options)
      @reasoning, @seed, @max_output_tokens = reasoning, seed, max_output_tokens
      # Thinking tokens before the thinking is wrapped up (PolyStrata's reasoning_budget_tokens; a request may send its own).
      @reasoning_budget = Integer(ENV.fetch('CITRON_REASONING_BUDGET', '49152'))
      @reasoning_budget = nil unless @reasoning_budget.positive?
      @sampling_options = sampling_options
      @defaults = Sampling.new(reasoning: reasoning, draft: draft, **sampling_options)
      @model = GGUF.new(path)
      @capacity = context_size
      Generation.validate_model(@model, @capacity)
      @name = model_id || alias_name || @model.metadata.fetch('general.name', File.basename(path, '.gguf'))
      raise ArgumentError, 'model id must not be empty' if @name.to_s.empty?
      @draft, @gpu_index = draft, gpu_index
      raise ArgumentError, "--slot-save-path requires RAM cache storage" if slot_save_path && cache_storage != :ram
      @slot_save_path = slot_save_path && File.expand_path(slot_save_path)
      @vocab = Vocab.open(path)
      @token_fragments = Chat::TokenFragments.new(@vocab) unless ENV['CITRON_TOKEN_FRAGMENTS'] == '0'
      @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
      # Longest first, the order in which llama.cpp matches them.
      @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
      @tool_start, @tool_end = %w[<tool_call> </tool_call>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
      @im_end = Vocab.tokens(@vocab, '<|im_end|>').fetch(0)
      @im_start = Vocab.tokens(@vocab, '<|im_start|>').fetch(0)
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length')) if mmproj
      @cache = ServingCache.new(@model,@vocab,@capacity,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,sessions:cache_sessions,ram_mib:cache_ram,prefill_batch:prefill_batch,
                               storage:cache_storage,images:@images,store:cache_file)
      @slot = Mutex.new
      start_session_saver if cache_file
      @created = Time.now.to_i
      @last_tokens = 0
      if @slot_save_path
        inputs = [@model.path, draft, mmproj].compact.map do |input|
          stat = File.stat(input)
          [File.expand_path(input), stat.size, stat.mtime.to_r]
        end
        @fingerprint = Digest::SHA256.hexdigest([@name, @capacity, inputs].inspect)[0, 24]
      end
      @live = {busy: false, phase: 'idle'}
      @live_lock = Mutex.new
    end

    # Closing the console window ends Citron without a chance to save, so the sessions are also written after
    # CITRON_SAVE_IDLE seconds (default 120) without a request, once per change.
    def start_session_saver
      idle = Integer(ENV.fetch('CITRON_SAVE_IDLE','120'))
      return unless idle.positive?
      @last_request = Time.now
      Thread.new do
        loop do
          sleep 15
          (@last_request = Time.now; next) if @slot.locked?
          next if Time.now - @last_request < idle
          @slot.synchronize { @cache.save_sessions } rescue warn("[citron] cache: idle save failed: #{$!.message}")
        end
      end
    end

    # Reserve the inference slot before accepting requests. HTTP status remains
    # available while weights and parked sessions load. A failed preload leaves
    # normal lazy loading available on the next request.
    def start_preload
      return if @preload
      ready = Queue.new
      @preload = Thread.new do
        @slot.synchronize do
          started = clock
          live_update(busy: true, phase: 'loading')
          ready << true
          begin
            @cache.prepare(@defaults)
            warn format('[citron] graph and session preload complete in %.2f s', clock - started)
          rescue StandardError => e
            warn "[citron] preload failed, retrying on demand: #{e.message}"
          ensure
            live_update(busy: false, phase: 'idle')
          end
        end
      end
      ready.pop
    end

    def close
      @preload&.join
      @cache.close
      @images&.close
      Vocab.close(@vocab)
    end

    def http(host, port, ui)
      unless !@slot_save_path || %w[127.0.0.1 localhost ::1].include?(host)
        raise ArgumentError, "--slot-save-path requires a loopback listener"
      end
      # From upstream PR #8: WEBrick listens through Socket.tcp_server_sockets, which sets SO_REUSEADDR. On Windows
      # that lets Citron bind a port another program already serves, and the other program keeps getting the
      # requests (a leftover test server answered a whole comparison run on 8099 that way). TCPServer.new fails with
      # EADDRINUSE instead.
      exclusive = Gem.win_platform?
      server = WEBrick::HTTPServer.new(BindAddress: host, Port: port, **(ui ? {DocumentRoot: ui} : {}), DoNotListen: exclusive, AccessLog: [],
        DirectoryIndex: ['index.html'], MimeTypes: WEBrick::HTTPUtils::DefaultMimeTypes.merge(
          'webmanifest'=>'application/manifest+json', 'mjs'=>'application/javascript', 'wasm'=>'application/wasm'))
      server.listeners << TCPServer.new(host, port) if exclusive
      %w[/v1 /props /slots /health /tools /status].each do |prefix|
        server.mount_proc(prefix) { |req,res| handle(req,res) }
      end
      server
    end

    def handle(req, res)
      res['Content-Type'] = 'application/json'
      route = req.path
      method = req.request_method
      model = {id: @name, object: 'model', created: @created, owned_by: 'citron'}
      result = case route
               when '/health' then {status: 'ok'}
               when '/status' then live_status
               when '/v1/status'
                 machine = machine_status
                 @slot_save_path ? machine.merge(status: 'ok', started: @created, loaded: @cache.loaded?, live_tokens: @last_tokens,
                   fingerprint: @fingerprint, context_size: @capacity, draft: !@draft.nil?) : machine
               when '/props' then properties
               when '/tools' then []
               when '/slots' then [{id: 0, is_processing: @slot.locked?, n_ctx: @capacity}]
               when '/slots/0'
                 return error(res, 404, 'Unknown endpoint') unless @slot_save_path
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return slot_action(req, res)
               when '/v1/load'
                 return error(res, 404, 'Unknown endpoint') unless @slot_save_path
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return load_model(res)
               when '/v1/unload'
                 return error(res, 404, 'Unknown endpoint') unless @slot_save_path
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return unload_model(req, res)
               when '/v1/models' then {object: 'list', data: [model]}
               when "/v1/models/#{@name}" then model
               when '/v1/chat/completions', '/v1/completions'
                 return error(res, 405, 'Use POST') unless method == 'POST'
                 return error(res, 415, 'Expected application/json') unless req['content-type'].to_s.split(';').first == 'application/json'
                 data = JSON.parse(req.body.to_s)
                 raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
                 return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
                 return completion(res, data, route == '/v1/chat/completions', req['x-conversation-id'])
               else return error(res, 404, 'Unknown endpoint')
               end
      return error(res, 405, 'Use GET') unless %w[GET HEAD].include?(method)
      res.body = JSON.generate(result)
    rescue MemoryPressure
      memory_error(res)
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue Compute::OutOfVram => e
      warn "citron: #{e.message}"
      error(res, 500, "Citron: #{e.message}")
    rescue ArgumentError => e
      error(res, 400, e.message)
    rescue StandardError => e
      warn "citron: #{e.full_message}"
      error(res, 500, 'Inference failed')
    end

    private

    # GET /status in the shape PolyStrata answers it, for OpenCode's Work Plan panel:
    # busy, phase (reading / thinking / answering / tool), token counts, speed and the last 600 streamed characters.
    def live_status
      @live_lock.synchronize do
        s = @live.dup
        now = clock
        if s[:started]
          s[:elapsed_s] = (now - s[:started]).round(1)
          s[:tokens_per_s] = (s[:generated] / (now - s[:first_token])).round(1) if s[:first_token] && s[:generated].to_i > 1 && now > s[:first_token]
        end
        s.delete(:started); s.delete(:first_token)
        s.merge(model: @name)
      end
    end

    # GET /v1/status `machine`, in PolyStrata's shape: the card's load, temperatures, power, clocks, fan and VRAM (AMD's
    # driver library on Windows, lib/citron/gpu_sensors.rb), Citron's own VRAM and budget, CPU load and system RAM.
    def machine_status
      vram, name = @cache.vram unless @preload&.alive?
      @sensors ||= GpuSensors.new(name)
      gpu = {name: name.to_s}
      if vram
        used, budget, size, known = vram
        gpu[:used_mib] = (used / 1024**2).round if known
        gpu[:total_mib] = (size / 1024**2).round
        gpu[:budget_mib] = (budget / 1024**2).round if known
        gpu[:citron_mib] = gpu[:used_mib] if known
      end
      card = @sensors.gpu
      gpu[:name] = card[:name] if gpu[:name].empty? && card[:name]
      gpu[:used_mib] = card[:vram_used_mib] if card[:vram_used_mib] # the whole card, as PolyStrata shows it
      gpu[:total_mib] ||= card[:vram_total_mib]
      gpu.merge!(card.except(:name, :vram_used_mib, :vram_total_mib))
      machine = {gpu: gpu.compact}
      if (load = @sensors.cpu_load)
        machine[:cpu] = {load_pct: load}
      end
      if (ram = system_ram)
        machine[:ram] = {used_gib: (ram[0] / 1024.0**3).round(1), total_gib: (ram[1] / 1024.0**3).round(1)}
      end
      {machine: machine}
    end

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    # [used, total] bytes of system RAM (Windows: GlobalMemoryStatusEx; elsewhere /proc/meminfo), nil if unknown.
    def system_ram
      if Gem.win_platform?
        require 'fiddle'
        @memory_status ||= Fiddle::Function.new(Fiddle.dlopen('kernel32')['GlobalMemoryStatusEx'], [Fiddle::TYPE_VOIDP], Fiddle::TYPE_INT)
        buf = [64].pack('L') + "\0" * 60
        return nil if @memory_status.call(buf).zero?
        total, avail = buf.unpack('x8Q<Q<')
        [total - avail, total]
      elsif File.readable?('/proc/meminfo')
        info = File.read('/proc/meminfo').scan(/^(\w+):\s+(\d+)/).to_h { |k,v| [k, v.to_i * 1024] }
        [info['MemTotal'] - info.fetch('MemAvailable', 0), info['MemTotal']]
      end
    rescue StandardError
      nil
    end

    def live_update(**fields)
      @live_lock.synchronize { @live.merge!(fields) }
    end

    def live_token(piece, phase)
      @live_lock.synchronize do
        @live[:generated] = @live[:generated].to_i + 1
        @live[:first_token] ||= clock
        @live[:phase] = phase
        tail = (@live[:tail] || +'') + piece.to_s.dup.force_encoding('UTF-8').scrub
        @live[:tail] = tail.length > 600 ? tail[-600..] : tail
      end
    end

    def query_parameters(req)
      raw = req.respond_to?(:query_string) ? req.query_string.to_s : ''
      return URI.decode_www_form(raw).to_h unless raw.empty?
      query = req.respond_to?(:query) ? req.query : nil
      query.respond_to?(:to_h) ? query.to_h : {}
    end

    def load_model(res)
      @slot.synchronize { @cache.load(sampling: @defaults) }
      res.body = JSON.generate(status: 'loaded', loaded: @cache.loaded?)
    end

    # vram-mux's slot protocol: POST /slots/0?action=save|restore with a
    # basename in the body. The response uses llama.cpp's count field names so
    # the arbiter's existing save/restore accounting works unchanged.
    def slot_action(req, res)
      data = req.body.to_s.empty? ? {} : JSON.parse(req.body.to_s)
      raise ArgumentError, 'expected a JSON object' unless data.is_a?(Hash)
      return error(res, 404, 'Unknown model', 'model_not_found') if data['model'] && data['model'] != @name
      action = query_parameters(req)['action'] || data['action']
      raise ArgumentError, 'action must be save or restore' unless %w[save restore].include?(action)
      filename = data['filename']
      raise ArgumentError, 'filename is required' unless filename.is_a?(String) && !filename.empty?
      raise ArgumentError, 'filename must be a basename' unless filename.match?(/\A[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}\z/) &&
                                                          !filename.end_with?('.') &&
                                                          !filename.match?(/\A(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|\z)/i)
      raise ArgumentError, 'slot save path is not configured' unless @slot_save_path
      FileUtils.mkdir_p(@slot_save_path) if action == 'save'
      path = File.join(@slot_save_path, filename)
      return error(res, 404, 'session file not found') if action == 'restore' && !File.file?(path)
      @slot.synchronize do
        return error(res, 503, 'model is not loaded') unless @cache.loaded?
        if action == 'save'
          tokens, bytes = @cache.save_session(path, fingerprint: @fingerprint)
          @last_tokens = tokens
          res.body = JSON.generate(n_saved: tokens, n_written: bytes, filename: filename)
        else
          tokens, bytes = @cache.restore_session(path, fingerprint: @fingerprint)
          @last_tokens = tokens
          res.body = JSON.generate(n_restored: tokens, n_read: bytes, filename: filename)
        end
      end
    rescue JSON::ParserError
      error(res, 400, 'Invalid JSON')
    rescue ArgumentError => e
      error(res, 400, e.message)
    end

    def unload_model(req, res)
      raw = query_parameters(req)['wait']
      wait = raw.nil? ? 0.0 : Float(raw)
      raise ArgumentError, 'wait must be a nonnegative number of seconds' unless wait.finite? && wait >= 0 && wait <= 3600
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + wait
      until @slot.try_lock
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) >= deadline
          return error(res, 409, 'a turn is running; unload did not drain')
        end
        sleep 0.05
      end
      begin
        @cache.close
        @last_tokens = 0
      ensure
        @slot.unlock
      end
      res.body = JSON.generate(status: 'unloaded', loaded: @cache.loaded?)
    end

    def properties
      {role: 'model', model_alias: @name, model_path: File.basename(@model.path), total_slots: 1,
       modalities: {vision: !@images.nil?, audio: false, video: false},
       chat_template: @model.metadata['tokenizer.chat_template'],
       chat_template_caps: {reasoning_effort_levels: Sampling::EFFORTS},
       default_generation_settings: {n_ctx: @capacity, params: {reasoning_effort: @reasoning, seed: @seed || -1,
         n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
         top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
         presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
    end

    class MemoryPressure < StandardError; end

    # Inspired by brocasm/citron b21bf5d. The Windows host memory probe is
    # already supported by /v1/status. Do not treat pagefile size as free RAM.
    def memory_floor
      return @memory_floor if defined?(@memory_floor)
      default = Gem.win_platform? ? 2048 : 0
      setting = ENV.fetch('CITRON_MEMORY_FLOOR_MIB',default.to_s)
      amount = Integer(setting,10)
      raise ArgumentError unless amount.between?(0,131072)
      @memory_floor = amount << 20
    rescue ArgumentError
      warn "[citron] invalid CITRON_MEMORY_FLOOR_MIB; using #{default} MiB"
      @memory_floor = default << 20
    end

    def available_host_memory
      used,total = system_ram
      total-used if total && used
    end

    def memory_low?
      floor = memory_floor
      return false if floor.zero?
      available = available_host_memory
      available && available < floor
    end

    def release_parked_for_memory(protected_key)
      raise 'memory reclaim requires the generation lock' unless @slot.owned?
      while memory_low?
        break unless @cache.discard_oldest_for_memory(protected_key).positive?
        GC.start(full_mark:true,immediate_sweep:true)
      end
      !memory_low?
    end

    def memory_preflight(protected_key)
      return true unless memory_low?
      return false unless @slot.try_lock
      begin
        # A concurrent preload can also restore parked sessions; do not
        # change its cache while the builder owns it.
        @preload&.alive? ? false : release_parked_for_memory(protected_key)
      ensure
        @slot.unlock
      end
    end

    def memory_error(res)
      res['Retry-After'] = '2'
      error(res,503,'Not enough available host memory; wait or close other applications.','memory_guard')
    end

    def error(res, status, message, code = nil)
      res.status = status
      res.body = JSON.generate(error: {message: message, type: status >= 500 ? 'server_error' : 'invalid_request_error', code: code})
    end

    def completion(res, data, chat, conversation_id)
      raise ArgumentError, 'only one choice is supported' unless data.fetch('n',1) == 1
      if data['logprobs'] || (data['logit_bias'] && data['logit_bias'] != {}) || data['echo'] || data['suffix']
        raise ArgumentError, 'log probabilities, logit bias, echo and suffix are unsupported'
      end
      if data['continue_final_message'] || data['add_generation_prompt'] == false
        raise ArgumentError, 'continuing a partial assistant message is unsupported'
      end
      raise ArgumentError, 'only text output is supported' if data['response_format'] && data['response_format'] != {'type'=>'text'}
      raise ArgumentError, 'frequency_penalty is unsupported' unless data.fetch('frequency_penalty',0) == 0
      stream = data.fetch('stream',false)
      raise ArgumentError, 'stream must be boolean' unless [true,false].include?(stream)
      cache_key = data.fetch('prompt_cache_key',conversation_id)
      raise ArgumentError, 'prompt_cache_key must be a string' unless cache_key.nil? || cache_key.is_a?(String)
      return memory_error(res) unless memory_preflight(cache_key)
      live_timings = data.fetch('timings_per_token', false)
      raise ArgumentError, 'timings_per_token must be boolean' unless [true,false].include?(live_timings)
      progress = data.fetch('return_progress', false)
      raise ArgumentError, 'return_progress must be boolean' unless [true,false].include?(progress)
      options = data.slice(*SAMPLE_FIELDS).transform_keys(&:to_sym)
      options[:repetition_penalty] ||= data['repeat_penalty'] if data.key?('repeat_penalty')
      raise ArgumentError, 'sampling parameters must be numeric' unless options.values.all? { |v| v.is_a?(Numeric) }
      raise ArgumentError, 'top_k must be an integer' if options.key?(:top_k) && !options[:top_k].is_a?(Integer)
      if chat
        kwargs = data.fetch('chat_template_kwargs', {})
        raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
        effort = @reasoning
        effort = kwargs['enable_thinking'] ? 'high' : 'off' if kwargs.key?('enable_thinking')
        # After nampham-us f4ef4f7 / imranZMiko d6059f6: OpenAI-style names (none, minimal, medium) and an effort sent
        # in chat_template_kwargs map onto Citron's off/low/high/xhigh; an unknown name uses the server default
        # instead of failing the request with "unknown reasoning effort".
        requested = data['reasoning_effort'] || kwargs['reasoning_effort']
        effort = EFFORT_NAMES.fetch(requested.to_s.downcase, @reasoning) if requested
      end
      sampling = Sampling.new(reasoning: effort, draft: @draft, **@sampling_options.merge(options))
      if chat && effort != 'off' && LoopGuard.summary_request?(data['messages'])
        # OpenCode's conversation summary needs no thinking: the whole cap goes to the summary. The sampling
        # settings stay as they were, so the loaded graph is reused.
        warn '[citron] conversation-summary request: thinking off so the whole cap goes to the summary'
        effort = 'off'
        sampling = Sampling.new(reasoning: 'off', draft: @draft, temperature: sampling.temperature, top_p: sampling.top_p,
                                top_k: sampling.top_k, min_p: sampling.min_p, presence_penalty: sampling.presence_penalty,
                                repetition_penalty: sampling.repetition_penalty)
      end
      conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if chat
      text = chat ? conversation.prompt(sampling) : data['prompt']
      raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
      ids = chat ? Chat.tokens(@vocab, @specials, text, @token_fragments) : Vocab.tokens(@vocab, text)
      if chat && conversation.images.empty?
        summary = LoopGuard.summary_request?(data['messages'])
        reserve = summary ? 16384 : 1024
        if ids.length > @capacity - reserve
          before = ids.length
          messages, steps, = ContextFit.fit(data['messages'], @capacity - reserve, summary: summary) do |list|
            Chat.tokens(@vocab, @specials, Chat.new(list, data.fetch('tools',[]), data.fetch('tool_choice','auto')).prompt(sampling), @token_fragments).length
          end
          conversation = Chat.new(messages, data.fetch('tools',[]), data.fetch('tool_choice','auto'))
          text = conversation.prompt(sampling)
          ids = Chat.tokens(@vocab, @specials, text, @token_fragments)
          warn format('[citron] prompt of %d tokens is over the %d-token context: %s -> %d tokens',
                      before, @capacity, steps.join(', '), ids.length)
        end
      end
      if chat && !conversation.images.empty?
        live_update(phase: 'reading', prompt_total: ids.size, prompt_read: 0,
                    bottleneck: {summary: "reading #{conversation.images.size} picture(s) on the CPU", details: {}})
        started = clock
        ids = with_images(ids, conversation.images)
        warn format('[citron] %d image(s) in %.2f s, %d prompt tokens', conversation.images.size, clock - started, ids.size)
      end
      room = @capacity - ids.length
      # OpenAI's wording, which OpenCode recognises as a context overflow and answers by compacting the chat.
      raise ArgumentError, "This model's maximum context length is #{@capacity} tokens. However, your messages resulted in " \
                           "#{ids.length} tokens. (context_length_exceeded)" unless room.positive?
      pre_encode = data['n_predict'] == 0 && !data.key?('max_tokens') && !data.key?('max_completion_tokens')
      limit = data.fetch('max_completion_tokens') { data.fetch('max_tokens') { data.fetch('n_predict', @max_output_tokens || room) } }
      limit = room if limit == -1 && !data.key?('max_completion_tokens')
      raise ArgumentError, 'expected a positive integer token limit' unless pre_encode || (limit.is_a?(Integer) && limit.positive?)
      limit = [room, limit].min
      # Without --seed or a seed in the request, each request samples with its own.
      seed = data.fetch('seed') { @seed || SecureRandom.random_number(1 << 31) }
      raise ArgumentError, 'seed must be an integer' unless seed.is_a?(Integer)
      requested = data['reasoning_budget_tokens'] || data['thinking_budget_tokens'] || @reasoning_budget
      raise ArgumentError, 'reasoning_budget_tokens must be a positive integer' unless requested.nil? || (requested.is_a?(Integer) && requested.positive?)
      budget = chat && effort != 'off' ? LoopGuard.thinking_budget(limit, requested) : nil
      stops = data['stop'] || []
      stops = [stops] if stops.is_a?(String)
      raise ArgumentError, 'stop expects up to four nonempty strings' unless stops.is_a?(Array) && stops.size <= 4 && stops.all? { |s| s.is_a?(String) && !s.empty? }
      stream_options = data.fetch('stream_options', {})
      raise ArgumentError, 'expected an object for stream_options' unless stream_options.is_a?(Hash)

      base = {id: "#{chat ? 'chatcmpl' : 'cmpl'}-#{SecureRandom.hex(12)}", model: @name, created: Time.now.to_i,
              object: chat ? (stream ? 'chat.completion.chunk' : 'chat.completion') : 'text_completion'}
      reuse = data.fetch('cache_prompt',true)
      raise ArgumentError, 'cache_prompt must be boolean' unless [true,false].include?(reuse)
      timings = Timings.new
      generate = proc do |&emit|
        live_update(queued: (@live[:queued] || 0) + 1) if @slot.locked?
        @last_request = Time.now
        @slot.synchronize do
          live_update(queued: [(@live[:queued] || 0) - 1, 0].max) if @live[:queued].to_i.positive?
          if memory_low? && (@preload&.alive? || !release_parked_for_memory(cache_key))
            raise MemoryPressure,'Not enough available host memory; retry after freeing memory.'
          end
          live_update(busy: true, phase: 'reading', prompt_tokens: ids.size, prompt_total: ids.size, prompt_read: 0, generated: 0,
                      max_tokens: limit, tail: +'', tool: '', bottleneck: nil, started: clock, first_token: nil)
          reason, usage = run_completion(timings, ids, limit, seed, sampling, stops, conversation, chat && effort != 'off', reuse, cache_key,
                                         budget: budget, &emit)
          stats = timings.to_h
          @last_tokens = stats[:cache_n] + stats[:prompt_n] + stats[:predicted_n]
          warn format("citron %s: prefill %d tokens (%.2f tok/s), %d cached; decode %d tokens (%.2f tok/s)",
                      base[:id], stats[:prompt_n], stats[:prompt_per_second], stats[:cache_n],
                      stats[:predicted_n], stats[:predicted_per_second])
          [reason, usage, stats]
        ensure
          live_update(busy: false, phase: 'idle', tool: '', bottleneck: nil)
        end
      end
      if stream
        stream_response(res, base, chat, stream_options['include_usage'], live_timings && timings, generate,
                        progress && timings)
      else
        complete_response(res, base, chat, generate)
      end
    end

    def stream_response(res, base, chat, include_usage, live_timings, generate, progress = nil)
      res['Content-Type'] = 'text/event-stream'
      res['Cache-Control'] = 'no-cache'
      res.chunked = true
      res.body = proc do |socket|
        write = lambda do |data|
          socket.write(data)
        rescue Errno::EPIPE, Errno::ECONNRESET, Errno::ECONNABORTED, IOError
          # Only failures of this response socket mean cancellation. Inference
          # and cache/spill failures still go through their normal error path.
          raise PromptCache::Cancelled
        end
        send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
        chunk = lambda do |field, value, finish, stats = nil|
          choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
          event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
          event[:timings] = stats if stats
          send_event.call(event)
        end
        chunk.call(:role, 'assistant', nil) if chat
        # With return_progress, report prefill progress as llama-server does.
        if progress
          progress.on_progress = lambda do |fields|
            choice = chat ? {delta: {}} : {text: ''}
            send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
          end
        end
        begin
          reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
        rescue PromptCache::Cancelled
          raise
        rescue MemoryPressure => e
          send_event.call(error: {type: 'server_error', code: 'memory_guard', message: e.message})
          write.call("data: [DONE]\n\n")
          next
        rescue StandardError => e
          warn(e.is_a?(Compute::OutOfVram) ? "citron: #{e.message}" : "citron: #{e.full_message}")
          send_event.call(error: {type: 'server_error', message: e.is_a?(Compute::OutOfVram) ? "Citron: #{e.message}" : 'Inference failed'})
          write.call("data: [DONE]\n\n")
          next
        end
        chunk.call(nil,nil,reason,stats)
        send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
        write.call("data: [DONE]\n\n")
      rescue PromptCache::Cancelled
        # Stop this streaming request without unloading a coherent graph.
      end
    end

    def complete_response(res, base, chat, generate)
      message = {role: 'assistant', content: +''}
      reason, usage, stats = generate.call do |field,value|
        if field == :tool_calls
          (message[field] ||= []).concat(value.map { |call| call.reject { |key,_| key == :index } })
        else
          (message[field] ||= +'') << value
        end
      end
      message[:content] = nil if message[:tool_calls] && message[:content].empty?
      choice = chat ? {message: message} : {text: message[:content]}
      res.body = JSON.generate(base.merge(choices: [choice.merge(index: 0, finish_reason: reason)], usage: usage, timings: stats))
    end

    # Each <|image_pad|> of an image part becomes that image's tokens.
    def with_images(ids, images)
      return ids if images.empty?
      raise ArgumentError, 'images need a server started with --mmproj' unless @images
      raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
      expanded = images.map { |bytes| @images.ids(bytes) }
      ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }
    end

    # Generation with PolyStrata's guards (lib/citron/loop_guard.rb): answer and tool-call loops end the reply,
    # a thinking loop or the thinking budget wraps the thinking up once so the model answers, a reply that ends
    # inside its thinking is continued once with the thinking closed, and a tool call written inside the thinking
    # is run as a call. CITRON_LOOP_GUARD=0 turns the guards off.
    def run_completion(timings, ids, limit, seed, sampling, stops, conversation, thinking, reuse, cache_key, budget: nil)
      field = thinking ? :reasoning_content : :content
      guard = LoopGuard::Reply.new(->(i) { Vocab.piece(@vocab,i).dup.force_encoding('UTF-8').scrub }) unless ENV['CITRON_LOOP_GUARD'] == '0'
      reasoning = +''
      answered = false
      emit = proc do |s|
        yield field,s
        if field == :reasoning_content
          reasoning << s
          reasoning = reasoning[-200_000..] if reasoning.size > 400_000
        else
          answered ||= !s.strip.empty?
          if guard && (hit = guard.content(s))
            throw :segment, [:end, hit]
          end
        end
      end
      output = Output.new(stops, &emit)
      call_bytes = nil
      calls = 0
      tools = conversation && !conversation.tools.empty?
      history = ids
      used = 0
      thought = 0
      next_check = LoopGuard::LOOP_CHECK_EVERY
      wraps = 0
      close_retried = false
      call_resumes = 0
      ended = nil
      segment_timings = timings
      reason = catch(:stop) do
        loop do
          seg = []
          action = catch(:segment) do
            @cache.generate(history, limit - used, sampling: sampling, seed: seed + 7919 * call_resumes, reuse: reuse || history != ids, key: cache_key,
                            timings: segment_timings, prefix_at: prefix_end(ids), stops: turn_stops(history), progress: history.equal?(ids) ? read_progress(ids) : nil) do |id|
              seg << id
              used += 1
              timings.record_token
              piece = Vocab.piece(@vocab,id)
              live_token(piece, call_bytes ? 'tool' : (thinking ? 'thinking' : 'answering'))
              if guard && (hit = guard.token(id, call_bytes ? :call : (thinking ? :reasoning : :content)))
                throw :segment, [:end, hit]
              end
              if call_bytes && id == @tool_end
                body = call_bytes.force_encoding('UTF-8').scrub
                if (parsed = conversation.parse_calls(body))
                  parsed.each do |call|
                    yield :tool_calls, [call.merge(index: calls)]
                    calls += 1
                  end
                  answered = true
                else
                  throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
                end
                call_bytes = nil
                live_update(tool: '')
              elsif call_bytes
                call_bytes << piece
                if call_bytes.size < 200 && (name = call_bytes.dup.force_encoding('UTF-8').scrub[/<function=([^>\n]+)>/, 1])
                  live_update(tool: name.strip)
                end
                if guard && (hit = guard.call(piece.dup.force_encoding('UTF-8').scrub))
                  throw :segment, [:end, hit]
                end
              elsif id == @tool_start && tools
                @cache.phase_change if @draft
                output.finish
                if thinking
                  # A call written inside the thinking is run as a call (PolyStrata's reasoning-call handling):
                  # otherwise the model waits for a result that never comes and the reply ends empty.
                  thinking = false
                  field = :content
                end
                output = Output.new(stops, &emit)
                call_bytes = +''.b
                guard&.call_start
              elsif thinking && id == @end_thinking
                @cache.phase_change if @draft
                output.finish
                field = :content
                thinking = false
                output = Output.new(stops, &emit)
              else
                throw :stop, 'stop' unless output.write(piece)
                if thinking
                  thought += 1
                  throw :segment, [:wrap, "thinking budget of #{budget} tokens reached"] if budget && thought >= budget
                  if guard && thought >= next_check
                    next_check = thought + (reasoning.size > 40_000 ? 512 : LoopGuard::LOOP_CHECK_EVERY)
                    coverage = LoopGuard.reasoning_coverage(reasoning)
                    hesitation = LoopGuard.hesitation_score(reasoning)
                    deferred = LoopGuard.deferrals(reasoning)
                    if coverage >= LoopGuard::LOOP_COVERAGE || hesitation >= LoopGuard::LOOP_HESITATION ||
                       deferred >= LoopGuard::LOOP_DEFERRALS
                      why = format('reasoning loop (coverage %.3f, hesitation %.3f, %d announced actions)', coverage, hesitation, deferred)
                      throw :segment, [wraps.zero? ? :loop_wrap : :end, why]
                    end
                  end
                end
              end
            end
            :done
          end
          kind, why = action == :done ? [:done, nil] : action
          case kind
          when :end
            warn "[citron] loop guard: #{why} at #{used} tokens; reply ended"
            ended = why
            break
          when :wrap, :loop_wrap
            extra = Vocab.tokens(@vocab, LoopGuard::REASONING_WRAP_UP)
            break if limit - used - extra.size < 1
            output.finish # still in the thinking: no answer guard runs here
            yield :reasoning_content, LoopGuard::REASONING_WRAP_UP.split("\n</think>").first
            field = :content
            thinking = false
            output = Output.new(stops, &emit)
            wraps += 1 if kind == :loop_wrap
            budget = nil
            warn "[citron] #{why} at #{used} tokens: wrapping up the thinking so the model answers"
            history = continuation(history, seg) + extra
            used = history.size - ids.size
            segment_timings = Timings.new
          else
            # 2026-12-15 (a local project): twice a long file write ended with the end-of-reply token in
            # the middle of the file content (20388 and 37859 tokens into the reply). The open call could not be
            # parsed, so it reached OpenCode as text, nothing was written and the model rewrote the whole file in
            # later turns. An end of reply inside an open tool call is never a finished answer: continue the same
            # call from where it stopped, with a fresh draw for the next token, up to CALL_RESUMES times.
            if call_bytes && call_resumes < CALL_RESUMES && used < limit
              call_resumes += 1
              warn "[citron] the reply ended inside an open tool call (#{call_bytes.bytesize} bytes written): continuing the call (#{call_resumes}/#{CALL_RESUMES})"
              history = continuation(history, seg)
              used = history.size - ids.size
              segment_timings = Timings.new
              next
            end
            if thinking && !close_retried && calls.zero? && !answered && call_bytes.nil? && used < limit
              close_retried = true
              extra = Vocab.tokens(@vocab, LoopGuard::REASONING_CLOSE)
              if limit - used - extra.size >= 1
                output.finish
                field = :content
                thinking = false
                output = Output.new(stops, &emit)
                warn '[citron] the reply ended inside its thinking with no answer: closing the thinking once and continuing'
                history = continuation(history, seg) + extra
                used = history.size - ids.size
                segment_timings = Timings.new
                next
              end
            end
            break
          end
        end
        # The last text flushed can still trip the answer guard; that only changes the finish reason.
        late = catch(:segment) do
          throw :stop, 'stop' if call_bytes && !ended && !output.write('<tool_call>'.b + call_bytes)
          output.finish
          nil
        end
        ended ||= late&.last
        if ended || used >= limit
          'length'
        elsif calls.positive?
          'tool_calls'
        else
          'stop'
        end
      end
      [reason, {prompt_tokens: ids.size, prompt_tokens_details: {cached_tokens: @cache.cached_tokens},
                completion_tokens: timings.predicted_n, total_tokens: ids.size + timings.predicted_n}]
    end

    # Work Plan board: prompt_read / prompt_total / reused / prefill_tok_s under bottleneck.details, as PolyStrata sends.
    def read_progress(history)
      total = history.size
      started = nil
      reported = 0
      lambda do |read, reused|
        # The first call comes before anything is read (read == reused); timing from the first finished batch
        # gave rates like 4095968811 tok/s.
        started ||= clock
        rate = started && read > reused ? ((read - reused) / (clock - started)).round : nil
        details = {prompt_read: [read, total].min, prompt_total: total, reused: reused, prefill_tok_s: rate}
        live_update(phase: 'reading', prompt_total: total, prompt_read: [read, total].min,
                    bottleneck: {summary: rate ? "reading the prompt at #{rate} tok/s" : 'reading the prompt', details: details})
        if read.zero?
          warn format('[citron] reading %d prompt tokens', total)
        elsif read + 1 >= total || read - reported >= 1024
          reported = read
          warn format('[citron] reading the prompt: %d of %d tokens%s', [read, total].min, total,
                      rate&.positive? ? " at #{rate} tok/s" : '')
        end
      end
    end

    UNCUT_STOPS = 3

    # End of the first system turn (effort header, tools): the static prefix every request of a session shares.
    # Places in this prompt where the next request of the conversation is likely to part from it, so the cache keeps
    # a checkpoint there (the recurrent layers can only go back to a saved place):
    # - the trailing effort turn (CITRON_EFFORT_END): the next request has the reply and new messages where this
    #   prompt had its effort line, so every turn used to go back to the 8K grid and read up to 8K tokens again;
    # - the last assistant turn before it: reasoning-trim cuts that turn's thinking once a newer one exists.
    def turn_stops(ids)
      starts, ends = [], []
      i = 0
      while i < ids.size
        id = ids[i]
        starts << i if id == @im_start && i + 1 < ids.size
        ends << i if id == @end_thinking
        i += 1
      end
      return [] if starts.size < 2
      role = ->(i) { Vocab.piece(@vocab, ids[i + 1]).to_s }
      closing = starts.last
      closing = starts[-2] if role.(closing).start_with?('assistant')
      stops = []
      stops << closing if role.(closing).start_with?('system')
      before = starts.reverse_each.find { |i| i < closing && role.(i).start_with?('assistant') }
      stops << before if before
      # 2026-12-16 15:39: reasoning-trim keeps a step's thinking whole while it is the open plan, and cuts it once a
      # later step writes a file. That step sat 15K tokens before the prompt's end, with no checkpoint near it, so
      # the cut went back to the 8K grid: 59,588 tokens read again (32 s). The earlier assistant turns whose
      # thinking is still long and uncut are the next places a request can part, so they get a checkpoint too when
      # the prompt is read through them (the newest UNCUT_STOPS of them).
      uncut = starts.reverse_each.lazy.select do |i|
        next false unless i < (before || closing) && role.(i).start_with?("assistant")
        finish = ends.bsearch { |e| e > i } or next false
        next false if finish - i < 600
        head = ids[i + 2, 10].map { |t| Vocab.piece(@vocab, t).to_s }.join
        !head.include?('[reasoning-trim]')
      end
      stops.concat(uncut.first(UNCUT_STOPS))
      stops.select { |i| i.positive? && i < ids.size - 1 }
    rescue StandardError
      []
    end

    # Where the system turns end: the start of the first user, assistant or tool turn. The chat template opens with
    # its own system block (tools and effort) and OpenCode's ~25K-token instructions follow as a second system
    # message, so the end of the first block covered only the tools. Conversations that share the instructions part
    # here, and the prompt cache keeps a branch checkpoint at this place.
    def prefix_end(ids)
      i = 0
      while (i += 1) < ids.size - 1
        next unless ids[i] == @im_start
        role = Vocab.piece(@vocab, ids[i + 1]).to_s
        return (i + 1 < ids.size - 1 ? i : nil) unless role.start_with?('system')
      end
      nil
    rescue StandardError
      i = ids.index(@im_end)
      i && i + 2 < ids.size ? i + 2 : nil
    end

    EFFORT_NAMES = {'none' => 'off', 'off' => 'off', 'minimal' => 'low', 'low' => 'low', 'medium' => 'high',
                    'high' => 'high', 'xhigh' => 'xhigh', 'max' => 'xhigh'}.freeze

    # An end of reply inside an open tool call is continued this many times (run_completion).
    CALL_RESUMES = 4

    # The token history for the next pass: what this pass emitted, plus any draft tokens the device already
    # committed after the cut (so the cached state is reused instead of read again), up to a thinking end or call.
    def continuation(history, seg)
      cur = history + seg
      live = @cache.live_tokens
      return cur unless live.size > cur.size && live[0, cur.size] == cur
      extra = live[cur.size..].take_while { |t| t != @end_thinking && t != @tool_start && !Vocab.eog?(@vocab, t) }
      cur + extra
    end
  end
end
