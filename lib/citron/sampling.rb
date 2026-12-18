module Citron
  class Sampling
    EFFORTS = %w[off low high xhigh].freeze
    DEFAULT_EFFORT = 'high'.freeze
    HISTORY = 64
    MAX_TOP_K = 64
    attr_reader :temperature, :reasoning_temperature, :top_k, :top_p, :min_p, :presence_penalty, :repetition_penalty

    def self.for_prompt(text, raw_prompt: false, reasoning: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || text.start_with?('<|im_start|>')
      new(reasoning: reasoning, **options)
    end

    def initialize(reasoning: nil, draft: nil, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                   min_p: 0.0, presence_penalty: nil, repetition_penalty: 1.0)
      raise ArgumentError, 'unknown reasoning effort' if reasoning && !EFFORTS.include?(reasoning)
      @reasoning = reasoning
      @temperature = Float(temperature || (reasoning == 'off' ? 0.7 : 1.0))
      @reasoning_temperature = Float(reasoning_temperature) unless reasoning_temperature.nil?
      @top_k = Integer(top_k || 20)
      @top_p = Float(top_p || (reasoning == 'off' ? 0.80 : 0.95))
      @min_p = min_p
      @presence_penalty = presence_penalty || (reasoning == 'off' ? 1.5 : 0.0)
      @repetition_penalty = repetition_penalty
      raise ArgumentError, 'temperature must be finite and nonnegative' unless @temperature.finite? && @temperature >= 0
      if @reasoning_temperature && !(@reasoning_temperature.finite? && @reasoning_temperature >= 0)
        raise ArgumentError, 'reasoning_temperature must be finite and nonnegative'
      end
      raise ArgumentError, 'top-k must be between 1 and 64' unless @top_k.between?(1,64)
      raise ArgumentError, 'top-p must be greater than 0 and at most 1' unless @top_p.positive? && @top_p <= 1
      raise ArgumentError, 'min-p must be between 0 and 1' unless @min_p.between?(0,1)
      raise ArgumentError, 'presence penalty must be finite' unless @presence_penalty.finite?
      raise ArgumentError, 'repetition penalty must be finite and positive' unless @repetition_penalty.finite? && @repetition_penalty.positive?
    end

    # Formatted chat begins generation just after <think> or </think>. For raw
    # input only an explicit opening token at the end enables the override.
    def for_generation(vocab, ids)
      return self if @reasoning_temperature.nil? || @reasoning_temperature == @temperature
      return self unless ids.last == Vocab.tokens(vocab, '<think>').fetch(0)
      dup.start_thinking(self, Vocab.tokens(vocab, '</think>').fetch(0))
    end

    protected def start_thinking(answer, end_token)
      @answer, @end_token = answer, end_token
      @temperature = @reasoning_temperature
      self
    end

    def after_token(id) = id == @end_token ? @answer : self
    def greedy_throughout? = @temperature.zero? && (!@answer || @answer.temperature.zero?)

    def penalties? = !@presence_penalty.zero? || @repetition_penalty != 1.0

    def self.distribution(ids, logits, temp, top_p=1.0, min_p=0.0)
      peak = logits.max
      return {ids[logits.index(peak)]=>1.0} if temp.zero?
      values = logits.map { |v| Math.exp((v-peak)/temp) }
      limit = top_p*values.sum
      count = 0.0
      probs = {}
      ids.each_with_index do |id,i|
        break if values[i] < min_p
        probs[id] = values[i]
        count += values[i]
        break if count >= limit
      end
      probs.transform_values! { |v| v/count }
    end

    ROW_FORMATS = Array.new(MAX_TOP_K+1) { |n| ('L<e'*n).freeze }.freeze

    def target(row)
      n = row.bytesize/8
      flat = row.unpack(ROW_FORMATS[n] || 'L<e'*n)
      # Qwen returns exactly k candidates in order. Keep the original sort
      # (including its tie handling) for wider candidate buffers.
      if n > @top_k
        ids, logits = flat.each_slice(2).sort_by { |_, logit| -logit }.first(@top_k).transpose
      else
        ids = Array.new(n)
        logits = Array.new(n)
        i = 0
        while i < n
          ids[i], logits[i] = flat[2*i], flat[2*i+1]
          i += 1
        end
      end
      Sampling.distribution(ids,logits,@temperature,@top_p,@min_p)
    end

    def self.draw(dist,rng)
      r = rng.rand*dist.values.sum
      dist.each { |id,w| return id if (r-=w)<0 }
      dist.keys.last
    end

    def sample(row,rng)
      Sampling.draw(target(row),rng)
    end

    # PolyStrata's "effort at the end": the history keeps the default header, and low/xhigh add a short system turn
    # just before the reply (off closes the thinking there), so switching levels or OpenCode's thinking-off summary
    # reuses the cached conversation instead of reading it again. CITRON_EFFORT_END=0 restores the header form.
    EFFORT_TURN = {'low' => 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the ' \
                            'conclusion without unnecessary elaboration.',
                   'xhigh' => 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key ' \
                              'assumptions, consider plausible alternatives, and prioritize correctness, consistency, and ' \
                              'clarity in the final answer.'}.freeze

    def format_prompt(text)
      return text unless @reasoning
      effort_end = text.start_with?('<|im_start|>') && ENV['CITRON_EFFORT_END'] != '0'
      header = "<|im_start|>system\nReasoning effort is set to #{effort_end ? DEFAULT_EFFORT : @reasoning}."
      if text.start_with?('<|im_start|>')
        # Keep user/system turns and any tool descriptions in the effort header.
        previous = /\A<\|im_start\|>system\nReasoning effort is set to (?:off|low|high|xhigh)\.(?=\n\n|<\|im_end\|>)/
        text = text.match?(previous) ? text.sub(previous, header) : header + "<|im_end|>\n" + text
        text = text.sub(/<\|im_start\|>assistant\n(?:<think>\s*(?:<\/think>\s*)?)?\z/, '')
        raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.rstrip.end_with?('<|im_end|>')
        text = text.rstrip + "\n"
      else
        text = header + "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n"
      end
      text += "<|im_start|>system\n#{EFFORT_TURN[@reasoning]}<|im_end|>\n" if effort_end && EFFORT_TURN.key?(@reasoning)
      text + "<|im_start|>assistant\n<think>" + (@reasoning == 'off' ? '</think>' : '')
    end
  end
end
