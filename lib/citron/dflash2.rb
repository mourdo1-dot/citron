require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Citron
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs (drafting included) by number of drafted tokens; all widths learn online, these only
      # seed the ones not tried yet. Measured 2026-12-15 on the RX 9060 XT (E:\Citron\logs\gaps\rounds.log, 590
      # sampled rounds): verify 11.1 / 13.0 / 17.1 / 17.7 / 21.3 / 23.2 / ~24 / 27.5 ms for blocks of 1-8 tokens plus
      # ~3.3 ms of drafting. Long blocks cost relatively more here than in the 7900 XTX replay the table came from
      # ([1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69]), so that table kept drafting 7 tokens where 3-4 paid better.
      RELATIVE_COST = [1.0,1.14,1.42,1.46,1.71,1.85,1.88,2.14].freeze
      attr_reader :shortened, :lengthened
      def rounds_seen = @rounds

      def initialize
        @fast_start = ENV['CITRON_DFLASH2_FAST_START'] == '1'
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            bin = bucket(p)
            survival *= (@hits[bin]+6*p)/(@seen[bin]+6)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def observe(accepted,seconds)
        n = @selected.size
        # A cache page migration can add 200+ ms to one 15-30 ms round.
        # Avoid permanently pricing that width out of the adaptive search.
        # Only the scheduler estimate is bounded. Timings retain the full cost.
        if @fast_start && @unit
          seconds = [seconds, [0.080, cost(n) * 3].max].min
        end
        unit = seconds/RELATIVE_COST.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      # Exact sampled scheduling. Decide whether to verify candidate i before
      # consuming its draw: the actual q is knowable from the committed prefix
      # and prior proposals. Never score later rows then retroactively keep i.
      # A realized previous proposal may affect later decisions, not its own.
      def begin_round
        @selected = []
        @survival = @expected = 1.0
        @rate = @rounds >= 12 ? 1.0 / cost(0) : nil
      end

      def include_next?(confidence, cutoff)
        if @rate
          depth = @selected.size + 1
          bin = bucket(confidence)
          survival = @survival * (@hits[bin] + 6*confidence) / (@seen[bin] + 6)
          expected = @expected + survival
          rate = expected / cost(depth)
          if rate < @rate
            @shortened += 1 if confidence >= cutoff
            return false
          end
          @survival, @expected, @rate = survival, expected, rate
          @lengthened += 1 if confidence < cutoff
        elsif confidence < cutoff
          return false
        end
        @selected << confidence
        true
      end

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @cost[n] || @unit*RELATIVE_COST.fetch(n)
    end

    # Keep a distinct scheduler identity for sampled requests across turns.
    # AdaptiveWindow also exposes the safe route for existing API callers.
    class CausalAdaptiveWindow < AdaptiveWindow; end

    # Chooses, between rounds, whether drafting or plain decoding emits more tokens per second on the
    # current text (code drafts well, prose often does not). Each choice uses only already committed
    # rounds, so greedy output and the sampled distribution are unchanged. CITRON_DFLASH2_SWITCH=0 turns it off.
    #
    # Rates are decayed token and time sums (ratio of sums), and a probe of drafting is several rounds long.
    # 2026-12-15, radbench on the RX 9060 XT: the earlier form averaged per-round rates and probed with one round;
    # at ~50% acceptance a probe ends on its first token half the time (one token in a full verify), which put
    # drafting under plain for another 24 tokens. Code answers drafted at 119-137 tok/s against 89-96 plain and
    # still spent about half their tokens plain.
    class RateSwitch
      PROBE_EVERY = 24   # plain tokens between draft probes while plain is faster (doubles after each lost
      PROBE_MAX = 96     # probe, up to this, and resets when drafting wins)
      PROBE_ROUNDS = 4   # draft rounds in one probe
      PLAIN_EVERY = 96   # draft rounds between plain re-measurements while drafting is faster
      DRAFT_KEEP = 0.85  # per round: about the last 7 rounds count
      PLAIN_KEEP = 0.9   # per token: about the last 10 plain tokens count

      def initialize
        @force = ENV['CITRON_DFLASH2_FORCE']
        @fast_start = ENV['CITRON_DFLASH2_FAST_START'] == '1'
        @draft_tokens = @draft_seconds = @plain_tokens = @plain_seconds = 0.0
        @plain_run = @draft_run = @probe = 0
        @probe_every = PROBE_EVERY
        @probing = false
        @measure = 4     # start by timing a few plain steps once drafting has warmed up
        @warm = 6
      end

      # A new reply on a switch kept from the last one: keep the measured rates, drop the run counters, and give
      # drafting two rounds before the rates decide (the reply starts with fresh drafter features).
      def resume
        @plain_run = @draft_run = @probe = 0
        @probe_every = PROBE_EVERY
        @probing = false
        @warm = [@warm, 2].max
        phase_change
      end

      # A change in the kind of text can invalidate the preceding drafting
      # rate. Only committed delimiters and past timings trigger a new probe.
      def phase_change
        @new_phase = true if @fast_start && plain_rate && draft_rate && draft_rate < plain_rate
      end

      def refresh_probe
        @draft_tokens *= 0.20
        @draft_seconds *= 0.20
        @probe_every = PROBE_EVERY
        @plain_run = @draft_run = 0
        @probing = false
        @measure = 0 if plain_rate
        @probe = PROBE_ROUNDS
        @new_phase = false
      end

      def draft_rate = @draft_seconds.positive? ? @draft_tokens / @draft_seconds : nil
      def plain_rate = @plain_seconds.positive? ? @plain_tokens / @plain_seconds : nil

      # CITRON_DFLASH2_FORCE=plain|draft pins the choice (diagnostics: the text of a round that never drafts).
      def plain?
        return true if @force == 'plain'
        return false if @force == 'draft'
        refresh_probe if @new_phase
        return false if @warm.positive? || @probe.positive?
        return true if @measure.positive?
        draft, plain = draft_rate, plain_rate
        if draft.nil? || plain.nil? || draft >= plain
          @probe_every, @probing = PROBE_EVERY, false
          if @draft_run >= PLAIN_EVERY
            @draft_run = 0
            @measure = 2
            return true
          end
          false
        elsif @probing
          @probing = false
          @probe_every = [@probe_every * 2, PROBE_MAX].min
          true
        elsif @plain_run >= @probe_every
          @probe = PROBE_ROUNDS
          @probing = true
          false
        else
          true
        end
      end

      def observe_round(tokens, seconds)
        @warm -= 1 if @warm.positive?
        @probe -= 1 if @probe.positive?
        @draft_run += 1
        @plain_run = 0
        # Temporary residency trades stall both paths. Do not mistake one for
        # a permanent slowdown when deciding whether to switch.
        seconds = [seconds, [0.080, 3 * tokens / draft_rate].max].min if @fast_start && draft_rate
        @draft_tokens = DRAFT_KEEP * @draft_tokens + tokens
        @draft_seconds = DRAFT_KEEP * @draft_seconds + [seconds, 1e-6].max
      end

      def observe_plain(seconds)
        @measure -= 1 if @measure.positive?
        @plain_run += 1
        @draft_run = 0
        seconds = [seconds, [0.050, 3 / plain_rate].max].min if @fast_start && plain_rate
        @plain_tokens = PLAIN_KEEP * @plain_tokens + 1
        @plain_seconds = PLAIN_KEEP * @plain_seconds + [seconds, 1e-6].max
      end
    end

    # Prompt lookup (after Strata's): when the reply repeats text already in the conversation - an edit's newString
    # copying its oldString, a file written again with small changes, a quoted receipt - the tokens that followed the
    # last few tokens earlier in the conversation are the draft. They are checked like the drafter's: a draft token
    # with probability 1 is kept with the target's probability for it, and a rejection draws from the target with
    # that token removed, so greedy text and the sampled distribution are unchanged. A lookup round replaces a
    # drafter round only when its measured hit rate times its length beats the drafter's tokens per round.
    # Off by default (CITRON_LOOKUP=on turns it on). Measured 2026-12-15 on the RX 9060 XT (E:\Citron\logs\lookup.log):
    # DFlash2 already copies repeated text with 96-99% of its drafts accepted at 7 tokens a round, lookup drafts were
    # accepted 71-73%, so lookup rounds cost 2-12% on edits and full-file rewrites and gained nothing elsewhere; the
    # greedy text was identical either way. Strata's +6-11% is on top of a 3-token MTP drafter, not DFlash2.
    class Lookup
      KEY = 3            # tokens that must match
      WINDOW = 65_536    # how far back the conversation is indexed
      MINIMUM = 3        # shortest draft worth a round

      attr_reader :rounds, :proposed, :accepted

      def initialize(history)
        @tokens = history.last(WINDOW).dup
        @index = {}
        (KEY - 1...@tokens.size - 1).each { |i| @index[key_at(i)] = i }
        @rate = 0.6      # accepted / proposed for lookup drafts
        @drafter = 1.5   # drafter tokens accepted per round
        @rounds = @proposed = @accepted = 0
      end

      # Draft for the next tokens after +anchor+ (already appended with #push), or nil.
      def draft(max)
        return nil if @tokens.size < KEY + 1
        at = @index[key_at(@tokens.size - 1)]
        return nil unless at
        run = @tokens[at + 1, max]
        return nil if run.nil? || run.size < MINIMUM
        return nil unless @rate * run.size > @drafter + 0.5
        run
      end

      def push(id)
        @index[key_at(@tokens.size - 1)] = @tokens.size - 1 if @tokens.size >= KEY
        @tokens << id
      end

      def observe_lookup(proposed, accepted)
        @rounds += 1
        @proposed += proposed
        @accepted += accepted
        @rate = 0.8 * @rate + 0.2 * (accepted.to_f / [proposed, 1].max)
      end

      def observe_drafter(accepted) = @drafter = 0.9 * @drafter + 0.1 * accepted

      private

      def key_at(i) = (@tokens[i - 2] << 36) | (@tokens[i - 1] << 18) | @tokens[i]
    end

    # Strong exact matches in the original prompt only. This class never
    # supplies a tail, a control marker, or tokens from the current reply.
    class StockCopyLookup
      attr_reader :rounds, :proposed, :accepted

      def initialize(ids, &stop)
        @source_size, @stop = ids.size, stop
        @tokens, @index, @barriers = [], {}, {}
        @rounds = @proposed = @accepted = 0
        ids.each { |id| push(id) }
      end

      def push(id)
        @tokens << id
        n = @tokens.size
        return if n < 3
        positions = (@index[key(n)] ||= [])
        positions << n
        positions.shift if positions.size > 4
      end

      def stock_draft
        n = @tokens.size
        return if n < 3
        best, shared = nil, 0
        @index[key(n)]&.reverse_each do |start|
          next if start == n
          length = 0
          length += 1 while length < 24 && length < start && @tokens[start-1-length] == @tokens[n-1-length]
          best, shared = start, length if length >= 3 && length > shared
        end
        return unless shared >= 18 && best+103 <= @source_size
        tail = @tokens[best,103]
        return if tail.any? { |id| @barriers.fetch(id) { @barriers[id] = @stop.call(id) } }
        tail.first(7)
      end

      def observe_lookup(proposed, accepted)
        @rounds += 1
        @proposed += proposed
        @accepted += accepted
      end

      private

      def key(n) = (@tokens[n-3] << 36) ^ (@tokens[n-2] << 18) ^ @tokens[n-1]
    end

    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive, history: nil, rate_switch: nil)
      rounds = emitted = proposed = accepted = 0
      # In a sampled round, even the non-adaptive confidence cutoff makes
      # block length a stopping time. Use sequential correction by default
      # and for positive cutoff / variable width, even on an explicit
      # BLOCK_VERIFY request. A truly fixed pre-draw width can still use it.
      token_only = !sampling.greedy_throughout? && (!adaptive.nil? || confidence.positive?)
      stock_copy = ENV['CITRON_STOCK_COPY'] == '1' && sampling.greedy_throughout? && width == 8 &&
                   history && history.none?(&:negative?)
      if stock_copy
        lookup = StockCopyLookup.new(history.last(65_536)) do |id|
          piece = Vocab.piece(vocab,id)
          Vocab.eog?(vocab,id) || piece.include?("\x60\x60\x60") || piece.match?(/<(?:\||\/?think>|\/?tool_call>)/n)
        end
      elsif history && ENV['CITRON_LOOKUP'] == 'on'
        lookup = Lookup.new(history)
      end
      stock_shortcuts = stock_streak = stock_burst = 0
      elapsed = Hash.new(0.0)
      # Decode speed by part of the reply (first 500 tokens, up to 2,000, the rest), so a slow start shows in the log.
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      marks = {}
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        emitted += 1
        marks[emitted] = Process.clock_gettime(Process::CLOCK_MONOTONIC) if emitted == 128 || emitted == 500 || emitted == 2000
        emitted<limit
      end
      unless ENV['CITRON_DFLASH2_SWITCH'] == '0'
        switch = rate_switch || RateSwitch.new
        switch.resume
      end
      # CITRON_ROUND_LOG=1: the verify time and accepted drafts per block width, to calibrate AdaptiveWindow's costs.
      widths = {} if ENV['CITRON_ROUND_LOG'] == '1'
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        lookup&.push(anchor)
        pos = v.position
        plain = switch&.plain?
        if stock_copy && lookup && !plain && sampling.greedy_throughout? && width==8 &&
            pos+8<=capacity && limit-emitted>=16 && stock_streak>=4 && stock_burst<3 &&
            (copy=lookup.stock_draft)
          started_copy=Process.clock_gettime(Process::CLOCK_MONOTONIC)
          handle.flush_injection
          rows=v.verify([anchor]+copy,minimum_keep:0)
          if copy.each_with_index.all? { |id,i| DFlash2.confidently_argmax?(rows[i],id,2.5) }
            batch=copy.map { |id| [id,{id=>1.0}] }
            good,next_id,sampling=DFlash2.accept(batch,rows,sampling,rng)
            v.commit(1+good,defer:true)
            handle.inject(pos,1+good,defer:true)
            seconds=Process.clock_gettime(Process::CLOCK_MONOTONIC)-started_copy
            elapsed[:lookup]+=seconds
            lookup.observe_lookup(copy.size,good)
            switch&.observe_round(1+good,seconds)
            stock_burst+=1
            stock_shortcuts+=1
            copy.first(good).each { |id| lookup.push(id); live=emit.call(id); break unless live }
            anchor=next_id
            live=emit.call(anchor) if live
            next
          end
          v.commit(0,defer:true)
          stock_streak=stock_burst=0
        end
        if !stock_copy && !plain && pos+width<=capacity && (run = lookup&.draft(width-1))
          t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          handle.flush_injection
          proposals = run.map { |id| [id, {id => 1.0}] }
          rows = v.verify([anchor]+run,minimum_keep:1)
          good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng,token_only:token_only)
          v.commit(1+good,defer:true)
          handle.inject(pos,1+good,defer:true)
          seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-t0
          elapsed[:lookup] += seconds
          lookup.observe_lookup(run.size,good)
          switch&.observe_round(1+good,seconds)
          run.first(good).each { |id| lookup.push(id); live=emit.call(id); break unless live }
          anchor = next_id
          live=emit.call(anchor) if live
          next
        end
        if pos+width>capacity || plain
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          handle.flush_injection
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1)
          seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
          if plain
            switch.observe_plain(seconds)
            elapsed[:plain] += seconds
            elapsed[:plain_tokens] += 1
          end
          live = emit.call(anchor)
          next
        end
        t = t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive)
        elapsed[:inject_and_draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor]+proposals.map(&:first)
        rows = v.verify(block,minimum_keep:1)
        good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng,token_only:token_only)
        if ENV['CITRON_DFLASH2_DEBUG']
          $stderr.puts format('dflash2 debug pos %d draft %s target %s good %d next %d',
                              pos,proposals.map(&:first).inspect,rows.map { |row| DFlash2.debug_top(row) }.inspect,good,next_id)
        end
        verify_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        elapsed[:verify] += verify_seconds
        if widths
          row = widths[block.size] ||= [0,0.0,0]
          row[0] += 1; row[1] += verify_seconds; row[2] += good
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        v.commit(1+good,defer:true)
        handle.inject(pos,1+good,defer:true)
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        round_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-(round_start || t0)
        adaptive.observe(good,round_seconds) if adaptive
        if stock_copy
          stock_streak = (proposals.size==7 && good==7) ? stock_streak+1 : 0
          stock_burst = 0
        end
        switch&.observe_round(1+good,round_seconds)
        lookup&.observe_drafter(good) unless stock_copy
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| lookup&.push(id); live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
      end
      if emitted >= 500
        now = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        bounds = [[0,started],[500,marks[500]]]
        bounds << [2000,marks[2000]] if marks[2000]
        bounds << [emitted,now] if emitted > bounds.last.first
        parts = bounds.each_cons(2).map { |(a,t0),(b,t1)| format('%d-%d %.1f', a, b, (b-a)/[t1-t0,1e-6].max) }
        first = 128.0 / [marks[128] - started, 1e-6].max
        warn format('[citron] first 128 decode tokens: %.1f tok/s', first) if ENV['CITRON_DFLASH2_FAST_START'] == '1'
        warn "[citron] decode tok/s by part of the reply: #{parts.join(', ')} (switch #{switch ? 'kept' : 'off'}, window learned over #{adaptive&.rounds_seen.to_i} rounds)"
      end
      if widths && !widths.empty?
        plain = elapsed[:plain_tokens].positive? ? format('; plain step %.2f ms', 1000*elapsed[:plain]/elapsed[:plain_tokens]) : ''
        warn '[citron] rounds by width: ' + widths.sort.map { |w,(n,sec,good)| format('%d:%dx %.2fms acc %.2f', w, n, 1000*sec/n, good.fdiv(n)) }.join(', ') + plain
      end
      warn "[citron] stock8-copy: #{stock_shortcuts} rounds" if stock_copy
      if lookup&.rounds.to_i.positive?
        elapsed[:lookup_rounds], elapsed[:lookup_proposed], elapsed[:lookup_accepted] = lookup.rounds, lookup.proposed, lookup.accepted
      end
      [rounds,emitted,proposed,accepted,elapsed]
    end

    # Fall back to the ordinary drafter if a copied token is not a clear
    # target winner, or if any candidate score is invalid.
    def self.confidently_argmax?(row,id,margin)
      values=row.unpack('L<e'*(row.bytesize/8))
      top=-Float::INFINITY
      runner=top
      best=nil
      values.each_slice(2) do |token,logit|
        return false if logit.nan? || logit == Float::INFINITY
        if logit>top
          runner=top
          top=logit
          best=token
        elsif logit>runner
          runner=logit
        end
      end
      best==id && top.finite? && top-runner>=margin
    end

    def self.debug_top(row)
      row.unpack('L<e'*(row.bytesize/8)).each_slice(2).max_by(&:last).first
    end

    # The distribution drafts are drawn from. Verification is exact for any q (a draft is accepted with
    # min(1, p/q) and a rejection draws from the residual), so its shape only decides how often drafts are accepted:
    # the nearer q is to the target's p, the more. The target samples from a nucleus (top-p 0.95 of its top-k), so
    # the share of q that lies in the drafter's own tail is mostly spent on tokens p gives no mass at all.
    #   CITRON_DRAFT_TOP_P=target  cut q at the target's top-p (or a number, e.g. 0.9); default: no cut
    #   CITRON_DRAFT_TEMP=0.9      draw q at this multiple of the sampling temperature (below 1 sharpens it)
    # Greedy decoding is unchanged. Off by default until measured on this card (E:\Citron\draft-citron.ps1).
    DRAFT_TEMP = Float(ENV.fetch('CITRON_DRAFT_TEMP','1.0'))
    DRAFT_TOP_P = ENV['CITRON_DRAFT_TOP_P']
    def self.draft_distribution(ids,logits,sampling)
      temp = sampling.temperature
      return Sampling.distribution(ids,logits,temp) if temp.zero? || (DRAFT_TEMP == 1.0 && !DRAFT_TOP_P)
      q = Sampling.distribution(ids,logits,temp*DRAFT_TEMP)
      top_p = DRAFT_TOP_P == 'target' ? sampling.top_p : (DRAFT_TOP_P ? Float(DRAFT_TOP_P) : 1.0)
      return q unless top_p < 1.0
      kept = {}
      mass = 0.0
      q.sort_by { |_,v| -v }.each do |id,v|
        kept[id] = v
        mass += v
        break if mass >= top_p
      end
      kept.transform_values { |v| v/mass }
    end

    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil)
      raw = handle.lattice(pos,anchor)
      predecessor = 0
      proposals = []
      sampled = !sampling.greedy_throughout?
      causal = adaptive && sampled
      # Optional block verification needs a width fixed before any draw.
      # Missing provenance (including an array reconstructed by a caller)
      # conservatively uses sequential correction. Keep Array API intact.
      if sampled && !adaptive && min_confidence.zero?
        proposals.instance_variable_set(:@citron_fixed_width_proposals,width-1)
      end
      adaptive.begin_round if causal
      confidences = [] if adaptive && !causal
      (width-1).times do |i|
        ids = raw.unpack('e16',offset:i*1088).map!(&:to_i)
        logits = raw.unpack('e16',offset:i*1088+64*(1+predecessor))
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        temp = sampling.temperature
        q = draft_distribution(ids,logits,sampling)
        if adaptive || min_confidence.positive?
          confidence = temp.zero? ? Sampling.distribution(ids,logits,1.0).values.max : q.values.max
          if causal
            break unless adaptive.include_next?(confidence,min_confidence)
          elsif adaptive
            confidences << confidence
          else
            break if confidence < min_confidence
          end
        end
        id = Sampling.draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
        sampling = sampling.after_token(id)
      end
      adaptive && !causal ? proposals.first(adaptive.choose(confidences,min_confidence)) : proposals
    end

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    # Advance the phase only along the accepted prefix. The next round consumes
    # the correction or bonus as its anchor, including when it closes thinking.
    #
    # Sampled rounds use block verification (Sun et al., "Block Verification Accelerates Speculative
    # Decoding", arXiv:2403.10444, Algorithm 2; SGLang's --speculative-use-block-verification): the block is
    # judged as a whole, so a token the target dislikes no longer ends the round when the tokens after it make
    # up for it. Same output distribution as token verification, never fewer tokens per round in expectation
    # (paper: 5-8 % faster). Greedy rounds keep token verification, so greedy text is unchanged.
    # CITRON_BLOCK_VERIFY=0 keeps token verification for sampled rounds too.
    def self.accept(proposals,rows,sampling,rng,token_only:false)
      # Off by default again 2026-12-16 (see CITRON_QPAIR in qwen4.rb): on only with CITRON_BLOCK_VERIFY=1 until
      # E:\Citron\copy-citron.ps1 clears it.
      if !token_only && proposals.instance_variable_get(:@citron_fixed_width_proposals) == proposals.size &&
         sampling.temperature.positive? && ENV['CITRON_BLOCK_VERIFY'] == '1'
        return accept_block(proposals,rows,sampling,rng)
      end
      proposals.each_with_index do |(id,q),i|
        p = sampling.target(rows[i])
        if rng.rand*q.fetch(id)<p.fetch(id,0.0)
          sampling = sampling.after_token(id)
          next
        end
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,Sampling.draw(residual,rng),sampling]
      end
      [proposals.size,sampling.sample(rows.last,rng),sampling]
    end

    def self.accept_block(proposals,rows,sampling,rng)
      n = proposals.size
      return [0,sampling.sample(rows.first,rng),sampling] if n.zero?
      states = [sampling]
      proposals.each { |id,_| states << states.last.after_token(id) }
      targets = (0..n).map { |i| states[i].target(rows[i]) }
      # weight[i]: p_i of Algorithm 2, the prefix weight after i draft tokens.
      weight = [1.0]
      proposals.each_with_index do |(id,q),i|
        weight << [weight[i]*targets[i].fetch(id,0.0)/q.fetch(id),1.0].min
      end
      accepted = 0
      (1..n).each do |i|
        h = if i == n
              weight[n]
            else
              mass = block_residual(weight[i],targets[i],proposals[i][1]).values.sum
              denominator = mass+1.0-weight[i]
              denominator.positive? ? mass/denominator : 1.0
            end
        accepted = i if rng.rand <= h
      end
      state = states[accepted]
      return [n,Sampling.draw(targets[n],rng),state] if accepted == n
      residual = block_residual(weight[accepted],targets[accepted],proposals[accepted][1])
      correction = residual.values.sum.positive? ? Sampling.draw(residual,rng) : Sampling.draw(targets[accepted],rng)
      [accepted,correction,state]
    end

    # max(w*p(x) - q(x), 0) over the target's support (q alone is never positive there).
    def self.block_residual(w,p,q)
      residual = {}
      p.each { |token,v| d = w*v-q.fetch(token,0.0); residual[token] = d if d.positive? }
      residual
    end
  end
end
