require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/dflash2'

class PhaseSamplingTest < Minitest::Test
  OPEN = 90
  CLOSE = 91

  def setup
    @answer = Citron::Sampling.new(temperature: 0, reasoning_temperature: 1, top_p: 1)
    tags = {'<think>' => [OPEN], '</think>' => [CLOSE]}
    Citron::Vocab.stub(:tokens, ->(_, text) { tags.fetch(text) }) do
      assert_same @answer, @answer.for_generation(nil, [OPEN, CLOSE])
      @thinking = @answer.for_generation(nil, [OPEN])
    end
  end

  def row(ids, logits)
    ids.zip(logits).flatten.pack('L<e' * ids.size)
  end

  def test_langfix_skips_reasoning_until_the_close_is_consumed
    tags = {'<think>' => [OPEN], '</think>' => [CLOSE], '<|im_start|>' => [92], '<|im_end|>' => [93]}
    Citron::Vocab.stub(:tokens, ->(_, text) { tags.fetch(text) }) do
      phase = Citron::LangFixPhase.new(nil, [92, OPEN, 1])
      proposed = phase.dup
      assert_equal [true, false, false], [1, CLOSE, 2].map { |id| proposed.consume(id) }
      assert phase.consume(1), 'a rejected speculative close must leave the request in reasoning'
      refute phase.consume(CLOSE)
      refute phase.consume(2)
      refute Citron::LangFixPhase.new(nil, [OPEN, CLOSE]).consume(1)
      refute Citron::LangFixPhase.new(nil, [OPEN, 93, 92, 2]).consume(1)
      plain = Citron::LangFixPhase.new(nil, [1])
      refute plain.consume(2)
      assert plain.consume(OPEN)
    end
  end

  def test_drafter_switches_after_proposing_close
    ids = [CLOSE, *(1..15)]
    logits = [20.0] + [0.0] * 15
    first = (ids + logits * 16).pack('e*')
    second = ((1..16).to_a + [0.0] * 256).pack('e*')
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| first + second }
    proposals = Citron::DFlash2.propose(handle, 0, 3, 3, @thinking, Random.new(1), 0)
    assert_equal CLOSE, proposals[0][0]
    assert_equal 16, proposals[0][1].size
    assert_equal [1, {1 => 1.0}], proposals[1]
  end

  def test_verifier_switches_for_the_next_row_even_within_a_block
    rows = [row([CLOSE], [0]), row([1, 2], [1, 0]), row([2, 1], [1, 0])]
    rng = Random.new(1)
    proposals = [[CLOSE, {CLOSE => 1.0}], [1, {1 => 1.0}]]
    n, token, sampler = Citron::DFlash2.accept(proposals, rows, @thinking, rng)
    assert_equal [2, 2], [n, token]
    assert_same @answer, sampler
    assert_equal({2 => 1.0}, sampler.target(rows.last))

    # At temperature zero token 2 must be rejected in the first answer row.
    alternative = [proposals[0], [2, {2 => 1.0}]]
    fixed_draw = Object.new
    fixed_draw.define_singleton_method(:rand) { 0.01 }
    n, token, sampler = Citron::DFlash2.accept(alternative, rows, @thinking, fixed_draw)
    assert_equal [1, 1], [n, token]
    assert_same @answer, sampler

    # If the proposed close is rejected, later draft rows are discarded.
    n, token, sampler = Citron::DFlash2.accept(proposals, [row([3], [0])], @thinking, rng)
    assert_equal [0, 3], [n, token]
    assert_same @thinking, sampler.after_token(token)

    # A correction or bonus can itself end thinking before the next round.
    n, token, sampler = Citron::DFlash2.accept([], [rows.first], @thinking, rng)
    assert_equal [0, CLOSE], [n, token]
    assert_same @answer, sampler.after_token(token)
  end
end
