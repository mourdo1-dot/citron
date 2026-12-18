require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class CausalSamplingTest < Minitest::Test
  D = Citron::DFlash2
  S = Citron::Sampling

  # Binary uniform target. The second proposal is nearly certain only after
  # first drawing A. The old retrospective window chose two proposals after
  # A, zero after B, moving the first-token law from 1/2 to 3/4.
  class ConditionalLattice
    def lattice(*)
      ids = (0...16).map(&:to_f).pack('e16')
      half = [0.0,0.0,*Array.new(14,-1000.0)].pack('e16')
      high = [Math.log(0.99),Math.log(0.01),*Array.new(14,-1000.0)].pack('e16')
      ids + half*16 + ids + high + half*15
    end
  end

  def sampling
    S.new(temperature:1.0,top_k:16,top_p:1.0)
  end

  def warm(type = D::AdaptiveWindow)
    type.new.tap do |controller|
      controller.instance_variable_set(:@rounds,12)
      controller.instance_variable_set(:@unit,1.0)
      controller.instance_variable_set(:@cost,[1.0,1.65,1.8])
    end
  end

  def token_row
    [0,0.0,1,0.0].pack('L<e'*2)
  end

  def test_sampled_controller_does_not_read_a_future_row_to_include_a_token
    s = sampling
    draft = ConditionalLattice.new
    chooser = warm
    proposal_rng, target_rng = Random.new(18831), Random.new(7714)
    draws = 4000.times.count do
      proposals = D.propose(draft,0,0,3,s,proposal_rng,0.35,chooser)
      accepted, next_id, = D.accept(proposals,Array.new(proposals.size+1,token_row),s,target_rng)
      (accepted.positive? ? proposals.first.first : next_id) == 0
    end
    assert_in_delta 0.5,draws.fdiv(4000),0.03
    no_draw = Object.new
    def no_draw.rand = raise('consumed an excluded candidate draw')
    assert_empty D.propose(draft,0,0,3,s,no_draw,0.35,warm(D::CausalAdaptiveWindow))
  end

  def test_sampled_block_verification_requires_fixed_width_before_draw
    previous = ENV['CITRON_BLOCK_VERIFY']
    ENV['CITRON_BLOCK_VERIFY'] = '1'
    calls = 0
    original = D.method(:accept_block)
    D.define_singleton_method(:accept_block) { |*args| calls+=1; original.call(*args) }
    s = sampling
    fixed = D.propose(ConditionalLattice.new,0,0,3,s,Random.new(8),0.0)
    cutoff = D.propose(ConditionalLattice.new,0,0,3,s,Random.new(8),0.35)
    adaptive = D.propose(ConditionalLattice.new,0,0,3,s,Random.new(8),0.35,warm)
    check = ->(proposals) { D.accept(proposals,Array.new(proposals.size+1,token_row),s,Random.new(78)) }
    check.call(fixed)
    assert_equal 1,calls
    [cutoff,adaptive,fixed.map(&:dup),fixed.dup.tap(&:pop)].each { |p| check.call(p) }
    assert_equal 1,calls
  ensure
    D.define_singleton_method(:accept_block,original) if original
    ENV['CITRON_BLOCK_VERIFY'] = previous
  end
end
