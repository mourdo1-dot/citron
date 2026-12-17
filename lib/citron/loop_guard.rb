require 'zlib'

module Citron
  # Loop guards ported from PolyStrata's server (serve/server_parts/base.py and server.py, including the
  # local patches of 2026-12-13/14 made on this PC). Each check names the run it was written for.
  #
  # Answer and tool-call loops end the reply ("length"):
  #   - one token repeated REPEAT_STOP_TOKENS times in a row (#606: 36,689 tokens of "!")
  #   - (a) 8+ orphan structural tags in a row (</think>, <tool_call>, </function> ... with nothing between)
  #   - (b) an exact repeating token unit (period 1-128, 3+ cycles) that carries a structural tag
  #   - (d) a tool argument passage of 80+ chars copied 6 times back to back
  #   - (e) the last 6,000 chars of a call being one short unit ("harbor-harbor-harbor-...")
  #   - (f) the last 4,000 chars of the answer being one short unit ("fail=0 fail=0 ...")
  #   - (g) the last 8,000 chars of a call compressing below 6% (a templated run with small changes)
  # Reasoning loops (12-word passages repeated, or short hesitation lines) wrap the thinking up once and let
  # the model answer; a second loop after the wrap-up ends the reply (local patch 2026-12-14).
  module LoopGuard
    REPEAT_STOP_TOKENS = 256
    ORPHAN_TAG_LIMIT = 8
    LOOP_WINDOW = 128
    LOOP_MAX_PERIOD = 128
    LOOP_MIN_CYCLES = 3
    LOOP_KEEP = LOOP_MAX_PERIOD * LOOP_MIN_CYCLES
    CALL_REPEAT_MIN = 80
    CALL_REPEAT_CYCLES = 6
    CALL_KEEP = 32_000
    SHORT_RUN = 6000
    SHORT_PERIOD = 64
    PLAIN_RUN = 4000
    TEMPLATE_SPAN = 8000
    TEMPLATE_RATIO = 0.06

    LOOP_CHECK_EVERY = 128          # reasoning tokens between two looks ("wrap" cadence)
    LOOP_COVERAGE = 0.25            # share of the last 2,000 words inside 12-word passages seen 3 (prose) / 6 (code) times
    LOOP_HESITATION = 0.65
    LOOP_HISTORY_WORDS = 30_000
    LOOP_TAIL_CHARS = 2048
    LOOP_TAIL_PERIOD = 64
    LOOP_CODE_REPEATS = 6
    LOOP_MIN_KINDS = 5              # different words a repeated passage needs to count (not a run of dots)
    LOOP_DEFER_CHARS = 3000         # tail of the thinking searched for announced-but-not-made actions
    LOOP_DEFERRALS = 10             # "let me run it now" / "executing now" this many times in that tail
    LOOP_REDRAFTS = 8               # the same 12-word passage this many times anywhere in the thinking

    REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n".freeze
    REASONING_CLOSE = "\n</think>\n\n".freeze
    ANSWER_ROOM_MIN_CAP = 1024
    ANSWER_RESERVE_MIN = 512

    ORPHAN_TAG = %r{\A(?:</?(?:think|reasoning|thought|tool_call)>|</(?:function|parameter|invoke)>|<tool_call>[ \t]*[^\s<>]{1,40}>)\z}i
    STRUCT_TAG = %r{</?(?:think|reasoning|thought|tool_call|function|parameter|invoke)\b|<function=|<parameter=}i

    module_function

    def alnum_kinds(text) = text.downcase.scan(/[[:alnum:]]/).uniq.size

    # Period of the last `span` chars when they repeat one unit of at most `max_period` chars, else nil.
    def short_period_run(text, span: SHORT_RUN, max_period: SHORT_PERIOD)
      return nil if text.size < span
      tail = text[-span..]
      (1..max_period).each do |p|
        next unless tail[p..] == tail[0, span - p]
        return alnum_kinds(tail[0, p]) >= 3 ? p : nil
      end
      nil
    end

    # [unit length, copies] when the end of `text` is one passage repeated `cycles` times back to back.
    def tool_args_repeat(text, min_unit: CALL_REPEAT_MIN, cycles: CALL_REPEAT_CYCLES)
      n = text.size
      return nil if n < min_unit * cycles
      key = text[-min_unit..]
      last = n - 1
      48.times do
        from = last - min_unit
        return nil if from.negative?
        idx = text.rindex(key, from)
        return nil unless idx
        p = n - (idx + min_unit)
        last = idx + min_unit - 1
        next if p < min_unit
        return nil if p * cycles > n
        unit = text[n - p..]
        next if alnum_kinds(unit) < 8
        # a unit made of a shorter repeated row (identical JSON or table rows) is data, not a loop
        next if (1...min_unit).any? { |q| (p % q).zero? && unit == unit[q..] + unit[0, q] }
        return [p, cycles] if (1...cycles).all? { |k| text[n - (k + 1) * p, p] == unit }
      end
      nil
    end

    # Compressed share when the last `span` chars are one passage repeated with small changes, else nil.
    def template_run(text, span: TEMPLATE_SPAN, ratio: TEMPLATE_RATIO)
      return nil if text.size < span
      tail = text[-span..]
      return nil if alnum_kinds(tail) < 12
      raw = tail.b
      share = Zlib::Deflate.deflate(raw, 6).bytesize.fdiv([1, raw.bytesize].max)
      share < ratio ? share.round(3) : nil
    end

    def trailing_orphan_tags(text, limit = ORPHAN_TAG_LIMIT)
      s = text[-512..] || text
      s = s.rstrip
      pos = s.size
      count = 0
      while pos.positive? && s[pos - 1] == '>'
        lt = s.rindex('<', pos - 1)
        break unless lt && s[lt...pos].match?(ORPHAN_TAG)
        count += 1
        return count if count >= limit
        pos = lt
        pos -= 1 while pos.positive? && s[pos - 1].match?(/\s/)
      end
      count
    end

    CODE_START = /\A\s*(?:[}\])]|\/\/|\/\*|\*|#|<\/?[a-zA-Z]|(?:const|let|var|function|return|if|else|for|while|switch|case|class|import|export|def|elif|ctx|this|self|await|async)\b)/
    CODE_ENDS = [';', '{', '}', '){', '},', '];'].freeze

    def code_line?(line)
      s = line.strip
      return false if s.empty?
      return true if s.match?(CODE_START)
      s.count(';{}()=<>[]+*/&|').fdiv(s.size) >= 0.12 || CODE_ENDS.any? { |e| s.end_with?(e) }
    end

    def prose_only(text)
      text.gsub(/```.*?(?:```|\z)/m, "\n").split("\n").reject { |ln| code_line?(ln) }.join("\n")
    end

    WORD = /[[:word:]]+|[^[:word:][:space:]]/

    # Share of the last 2,000 words covered by 12-word passages seen at least `repeats` times.
    def passage_coverage(text, repeats)
      words = text.downcase.scan(WORD)
      words = words.last(LOOP_HISTORY_WORDS)
      width, window = 12, 2000
      n = words.size
      return 0.0 if n < window
      seq, grams = word_windows(words, width)
      counts = grams.tally
      start = n - window
      covered = Array.new(n, false)
      (start...grams.size).each do |i|
        next if counts[grams[i]] < repeats
        # 2026-12-16 platformer run: thinking about ASCII level rows ("S...e........^.....E", one word per dot) and
        # counted widths ("(1) ...(3) e(1)") repeated 12-word passages of dots and digits; the guard cut 15
        # healthy replies after 1,400-6,500 tokens. A passage of fewer than LOOP_MIN_KINDS different words is
        # punctuation or a symbol run, not restated thinking.
        next if seq[i, width].uniq.size < LOOP_MIN_KINDS
        (i...i + width).each { |j| covered[j] = true }
      end
      covered[start..].count(true).fdiv(n - start)
    end

    # Exact overlapping tuples, with a local dictionary for this scan. A 30k-word
    # history fits in uint16. Keep larger configured windows collision-free too.
    def word_windows(words, width)
      ids = {}
      seq = words.map { |word| ids[word] ||= ids.size + 1 }
      stride = ids.size <= 65_535 ? 2 : 4
      packed = seq.pack(stride == 2 ? 'v*' : 'V*')
      bytes = stride * width
      grams = Array.new(seq.size - width + 1) { |i| packed.byteslice(i * stride, bytes) }
      [seq, grams]
    end

    def reasoning_coverage(text)
      tail = text[-LOOP_TAIL_CHARS..]
      if tail && tail.size == LOOP_TAIL_CHARS
        tail = tail.downcase
        return 1.0 if (1..LOOP_TAIL_PERIOD).any? { |p| tail[p..] == tail[0, LOOP_TAIL_CHARS - p] }
      end
      # 2026-12-15 a local project: one step's thinking redrafted the same CSS block 10 times (71K chars) and another
      # step's 6 times; each draft differed a little, so the 2,000-word window never filled up with repeats. A
      # passage written LOOP_REDRAFTS times anywhere in the thinking is a redraft loop.
      return 1.0 if redrafts(text) >= LOOP_REDRAFTS
      # Code drafted inside the thinking repeats passages by nature: prose counts at 3 repeats, code at 6.
      prose = prose_only(text)
      score = passage_coverage(prose, 3)
      # For identical inputs the higher repetition threshold is a subset.
      return score if score == 1.0 || (LOOP_CODE_REPEATS >= 3 && prose == text)
      [score, passage_coverage(text, LOOP_CODE_REPEATS)].max
    end

    # Most times any 12-word passage occurs in the last LOOP_HISTORY_WORDS words (overlapping windows of one
    # repeat count once per start, so a block copied n times counts n).
    def redrafts(text)
      text = text.dup.force_encoding('UTF-8').scrub unless text.valid_encoding?
      words = text.split.last(LOOP_HISTORY_WORDS)
      return 0 if words.size < 12 * LOOP_REDRAFTS
      _, grams = word_windows(words, 12)
      grams.tally.values.max
    end

    # 2026-12-16 platformer run: the thinking announced its next call over and over without making it ("Let me run
    # fix_exit.mjs now. / Executing now. / OK here we go. / Hmm, I keep saying executing now..."), 19K chars at the
    # end of a 49K step; earlier steps of the same chat did it for up to 86K chars. The lines are too long and too
    # varied for the hesitation check. Ten announcements in the last 3,000 chars wrap the thinking up so the model
    # makes the call it keeps announcing. Over this chat's 400 thinking blocks the rule fired only on such runs.
    DEFERRAL = /executing now|here goes|here we go|no more deliberat|stop deliberating|just do it|let me (?:just )?(?:run|execute|do|start|proceed|make)\b|i'?m going to (?:run|do|execute)|i'?ll run|let me actually|run it now|do it now|without further/i

    def deferrals(text)
      tail = text[-LOOP_DEFER_CHARS..] || text
      tail = tail.dup.force_encoding('UTF-8').scrub unless tail.valid_encoding?
      tail.scan(DEFERRAL).size
    end

    NON_PROSE = %r{[{}\[\]=<>|;:/\\`]|\A\d+[.)]|\A[-*]\s}

    # Short-line hesitation loops in the thinking ("Let me run. / OK. / Executing. / Let me do it.").
    def hesitation_score(text)
      lines = text.split("\n").map { |ln| ln.gsub(/\s+/, ' ').strip.downcase }.reject(&:empty?)
      win = 16
      return 0.0 if lines.size < win
      tail = lines.last(win)
      short = tail.count { |ln| ln.size <= 56 && ln.split.size <= 9 }
      return 0.0 if short < win - 1
      return 0.0 if tail.count { |ln| ln.match?(NON_PROSE) } >= 4
      clean = ->(ln) { ln.gsub(/[^a-z0-9'\s]/, '').strip }
      norm = tail.map(&clean).reject(&:empty?)
      return 0.0 if norm.size < win - 1
      hist = lines[[0, lines.size - 64].max...(lines.size - win)].map(&clean).to_h { |x| [x, true] }
      counts = norm.tally
      seen = norm.count { |ln| hist[ln] || counts[ln] >= 2 }.fdiv(norm.size)
      words = norm.join(' ').scan(/[a-z0-9_]+/)
      return 0.0 if words.size < 20
      vocab = words.uniq.size.fdiv(words.size)
      return seen if seen >= 0.75 && vocab <= 0.42
      return (1.0 - vocab).round(3) if seen >= 0.50 && vocab <= 0.35
      0.0
    end

    # Thinking tokens allowed so the answer keeps room inside max_tokens (PolyStrata 0.1.45/#984 + local patch:
    # caps up to 16K keep half for the answer).
    def thinking_budget(limit, requested)
      return requested if limit.nil? || limit < ANSWER_ROOM_MIN_CAP && requested.nil?
      reserve = limit <= 16_384 ? limit / 2 : [[ANSWER_RESERVE_MIN, limit / 4].max, limit / 2].min
      cap = [limit - reserve, 1].max
      requested ? [requested, cap].min : cap
    end

    # OpenCode's compaction asks for the summary in a <template> that starts with "## Objective"; it needs no thinking.
    def summary_request?(messages)
      last = Array(messages).reverse.find { |m| m.is_a?(Hash) && m['role'] == 'user' }
      return false unless last
      c = last['content']
      c = c.map { |part| part.is_a?(Hash) ? part['text'].to_s : '' }.join(' ') if c.is_a?(Array)
      t = c.to_s
      t.include?('<template>') && t.include?('## Objective') && t.downcase.include?('summar')
    end

    # Per-reply state for the answer and tool-call guards.
    class Reply
      def initialize(piece)
        @piece = piece           # id -> text
        @ids = []
        @run_id, @run = nil, 0
        @text = +''
        @plain = +''
        @call = +''
      end

      def token(id, state)
        if id == @run_id
          @run += 1
          return "repeated_token(#{@run} times)" if @run >= REPEAT_STOP_TOKENS
        else
          @run_id, @run = id, 1
        end
        return nil if state == :reasoning
        @ids << id
        @ids.shift(@ids.size - LOOP_KEEP) if @ids.size > LOOP_KEEP * 2
        n = @ids.size
        return nil if n < LOOP_WINDOW
        last = @ids[-1]
        max_p = [LOOP_MAX_PERIOD, n / LOOP_MIN_CYCLES].min
        (1..max_p).each do |p|
          next unless @ids[-1 - p] == last && @ids[-1 - 2 * p] == last
          span = [p * LOOP_MIN_CYCLES, LOOP_WINDOW].max
          next if n < span
          start = n - span
          next unless @ids[start + p, span - p] == @ids[start, span - p]
          unit = @ids.last(p).map { |i| @piece.call(i) }.join
          return "repeating_tag_loop(period=#{p},tokens=#{span})" if (unit + unit).match?(STRUCT_TAG)
          break
        end
        nil
      end

      def content(piece)
        before = @plain.size
        @plain << piece
        @plain = @plain[-PLAIN_RUN * 2..] if @plain.size > PLAIN_RUN * 2
        @text << piece
        @text = @text[-1024..] if @text.size > 2048
        if piece.include?('>') && LoopGuard.trailing_orphan_tags(@text) >= ORPHAN_TAG_LIMIT
          return "orphan_structural_tags(#{ORPHAN_TAG_LIMIT})"
        end
        if piece.include?("\n") || before / 64 != @plain.size / 64 || piece.size >= 64
          p = LoopGuard.short_period_run(@plain, span: PLAIN_RUN)
          return "repeating_answer(unit=#{p}chars,run=#{PLAIN_RUN}chars)" if p
        end
        nil
      end

      def call_start = @call = +''

      def call(piece)
        before = @call.size
        @call << piece
        @call = @call[-CALL_KEEP..] if @call.size > CALL_KEEP
        return nil unless piece.include?("\n") || before / 64 != @call.size / 64
        if (hit = LoopGuard.tool_args_repeat(@call))
          return "repeating_tool_arguments(unit=#{hit[0]}chars,copies=#{hit[1]})"
        end
        if (short = LoopGuard.short_period_run(@call))
          return "repeating_tool_arguments(unit=#{short}chars,run=#{SHORT_RUN}chars)"
        end
        if before / 512 != @call.size / 512 && (packed = LoopGuard.template_run(@call))
          return "templated_tool_arguments(compressed=#{packed},span=#{TEMPLATE_SPAN}chars)"
        end
        nil
      end
    end
  end
end
