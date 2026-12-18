require 'minitest/autorun'
require_relative '../lib/citron/sampling'

class SamplingTest < Minitest::Test
  def test_presets_and_precedence
    %w[off low high xhigh].each do |effort|
      settings = Citron::Sampling.new(reasoning: effort)
      assert_equal effort == 'off' ? 0.8 : 0.95, settings.top_p
      assert_equal effort == 'off' ? 1.5 : 0, settings.presence_penalty
      assert_equal [20,0,1], [settings.top_k,settings.min_p,settings.repetition_penalty]
      assert_equal effort == 'off' ? 0.7 : 1.0, settings.temperature
      assert_equal settings.temperature, Citron::Sampling.new(reasoning: effort, draft: true).temperature
    end
    assert_equal 0, Citron::Sampling.new(reasoning: 'high', draft: true, temperature: 0).temperature
    settings = Citron::Sampling.new(reasoning: 'off', temperature: 0.7, top_p: 0.9, presence_penalty: 0)
    assert_equal [0.7,0.9,false], [settings.temperature, settings.top_p, settings.penalties?]
  end

  def test_effort_header_mode_updates_only_template_controls
    with_effort_placement('0') do
      base, assistant, text, high, off = effort_fixture
      formatted = base + assistant
      assert_equal effort_plain(text, assistant), high.format_prompt(text)
      assert_equal formatted.sub('high.', 'off.') + '</think>', off.format_prompt(formatted)
      assert_equal formatted, high.format_prompt(off.format_prompt(formatted))
      assert_same formatted, Citron::Sampling.new.format_prompt(formatted)

      %w[low xhigh].each do |effort|
        assert_equal formatted.sub('high.', "#{effort}."),
                     Citron::Sampling.new(reasoning: effort).format_prompt(formatted)
      end
    end
  end

  def test_default_effort_mode_keeps_cached_history_and_places_override_at_reply
    with_effort_placement(nil) do
      base, assistant, text, high, off = effort_fixture
      formatted = base + assistant
      assert_equal effort_plain(text, assistant), high.format_prompt(text)
      assert_equal formatted + '</think>', off.format_prompt(formatted)
      assert_equal formatted, high.format_prompt(off.format_prompt(formatted))
      assert_same formatted, Citron::Sampling.new.format_prompt(formatted)

      {
        'low' => 'Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.',
        'xhigh' => 'Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
      }.each do |effort, instruction|
        override = "<|im_start|>system\nReasoning effort is set to #{effort}. #{instruction}<|im_end|>\n"
        assert_equal base + override + assistant,
                     Citron::Sampling.new(reasoning: effort).format_prompt(formatted)
      end
    end
  end

  def test_plain_input_is_a_chat_turn_by_default
    text = "hello\n"
    sampling = Citron::Sampling.for_prompt(text)
    expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" \
               "<|im_start|>user\nhello\n<|im_end|>\n<|im_start|>assistant\n<think>"
    assert_equal expected, sampling.format_prompt(text)
    assert_equal [0.95, 0.0], [sampling.top_p, sampling.presence_penalty]
    off = Citron::Sampling.for_prompt(text, reasoning: 'off')
    assert_equal expected.sub('high.', 'off.') + '</think>', off.format_prompt(text)
    assert_same expected, Citron::Sampling.for_prompt(expected).format_prompt(expected)
    assert_same text, Citron::Sampling.for_prompt(text, raw_prompt: true).format_prompt(text)
    assert_raises(ArgumentError) { Citron::Sampling.for_prompt(text, reasoning: 'high', raw_prompt: true) }
  end

  def test_min_p_and_nucleus_filter_the_target_and_renormalize
    row = [12,0.0,13,Math.log(0.5),14,Math.log(0.1)].pack('L<e'*3)
    [ {min_p: 0.25}, {top_p: 0.8} ].each do |filter|
      settings = Citron::Sampling.new(temperature: 1, **filter)
      p = settings.target(row)
      assert_equal [12,13], p.keys
      assert_in_delta 2.0/3, p.fetch(12), 1e-6
      assert_in_delta 1, p.values.sum, 1e-6
    end
    assert_equal({12=>1.0}, Citron::Sampling.new(temperature: 1, min_p: 1).target(row))
  end

  def test_invalid_arguments
    [{reasoning: 'medium'}, {temperature: -1}, {reasoning_temperature: -0.1},
     {reasoning_temperature: Float::NAN}, {top_k: 65}, {top_p: 0},
     {min_p: 1.1}, {presence_penalty: Float::NAN}, {repetition_penalty: 0}].each do |args|
      assert_raises(ArgumentError) { Citron::Sampling.new(**args) }
    end
  end

  private

  def with_effort_placement(mode)
    previous = ENV['CITRON_EFFORT_END']
    ENV['CITRON_EFFORT_END'] = mode
    yield
  ensure
    ENV['CITRON_EFFORT_END'] = previous
  end

  def effort_fixture
    text = "First line\nSecond line\n"
    turn = "<|im_start|>user\n#{text}<|im_end|>\n"
    header = "<|im_start|>system\nReasoning effort is set to high."
    assistant = "<|im_start|>assistant\n<think>"
    [header + "\n\nTool definitions<|im_end|>\n" + turn, assistant, text,
     Citron::Sampling.new(reasoning: 'high'), Citron::Sampling.new(reasoning: 'off')]
  end

  def effort_plain(text, assistant)
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n" \
      "<|im_start|>user\n#{text}<|im_end|>\n" + assistant
  end
end
