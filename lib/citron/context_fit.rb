# frozen_string_literal: true

module Citron
  # Makes an over-long chat fit the context instead of failing it.
  #
  # 2026-12-15: OpenCode's conversation-summary request for a 182K-token chat came in at 533,249 tokens on a
  # 262,144-token server and was refused, so the chat could not be compacted at all. Every earlier turn's thinking
  # was in it (the chat template keeps reasoning_content for all assistant turns) along with full tool outputs.
  #
  # Steps, each only if the previous one was not enough:
  #   1. thinking: drop reasoning_content from assistant turns before the last user message (Qwen's own template
  #      does this; the agent loop after the last user message keeps its thinking)
  #   2. shorten (summary requests only): long messages keep their head and tail, the middle is cut
  #   3. drop (summary requests only): the oldest messages after the system prompt are left out, with a note
  module ContextFit
    module_function

    KEEP_HEAD = 2000
    KEEP_TAIL = 1500
    LONG = 6000

    def last_user_index(messages)
      messages.rindex { |m| m.is_a?(Hash) && m['role'] == 'user' } || 0
    end

    def without_old_thinking(messages)
      last = last_user_index(messages)
      messages.each_with_index.map do |m, i|
        next m unless i < last && m.is_a?(Hash) && m['role'] == 'assistant' && m.key?('reasoning_content')
        m.reject { |k, _| k == 'reasoning_content' }
      end
    end

    def text_of(content)
      return content if content.is_a?(String)
      return nil unless content.is_a?(Array) && content.all? { |p| p.is_a?(Hash) && p['type'] == 'text' }
      content.map { |p| p['text'].to_s }.join
    end

    def cut(text)
      return text if text.length <= LONG
      "#{text[0, KEEP_HEAD]}\n[... #{text.length - KEEP_HEAD - KEEP_TAIL} characters cut to fit the context ...]\n#{text[-KEEP_TAIL..]}"
    end

    # The last four messages (the summary instruction and what led to it) stay whole.
    def shortened(messages)
      keep_from = [messages.size - 4, 0].max
      messages.each_with_index.map do |m, i|
        next m if i >= keep_from || !m.is_a?(Hash) || m['role'] == 'system'
        text = text_of(m['content'])
        next m unless text && text.length > LONG
        m.merge('content' => cut(text))
      end
    end

    # Leaves out `count` messages right after the leading system messages.
    def dropped(messages, count)
      first = messages.index { |m| !(m.is_a?(Hash) && %w[system developer].include?(m['role'])) } || messages.size
      last_keep = [messages.size - 4, first].max
      count = [count, last_keep - first].min
      return messages if count <= 0
      note = { 'role' => 'user',
               'content' => "[#{count} earlier messages of this conversation were left out to fit the context window.]" }
      messages[0...first] + [note] + messages[(first + count)..]
    end

    # Yields candidate message lists (shortest last) to `size`, which returns the token count; returns the first
    # that fits `budget`, with the step names that were needed.
    def fit(messages, budget, summary:, &size)
      steps = []
      current = without_old_thinking(messages)
      steps << 'old thinking left out'
      n = size.call(current)
      return [current, steps, n] if n <= budget || !summary
      current = shortened(current)
      steps << 'long messages shortened'
      n = size.call(current)
      return [current, steps, n] if n <= budget
      base = current
      movable = base.size - 4
      dropped_total = 0
      8.times do
        break if dropped_total >= movable - 1
        share = [[(1.0 - budget.to_f / n) * 1.05, 0.02].max, 0.95].min
        dropped_total = [dropped_total + [(movable - dropped_total) * share, 1].max.ceil, movable - 1].min
        current = dropped(base, dropped_total)
        n = size.call(current)
        break if n <= budget
      end
      steps << "#{dropped_total} oldest messages left out"
      [current, steps, n]
    end
  end
end
