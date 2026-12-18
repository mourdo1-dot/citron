require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class CheckpointThinPolicyTest < Minitest::Test
  Target = Struct.new(:position) do
    def state_bytes = 16
    def snapshot = position
  end

  def checkpoint_layout(opt_in)
    prev = ENV['CITRON_CACHE_THIN']
    ENV['CITRON_CACHE_THIN'] = opt_in ? '1' : nil
    cache = Citron::PromptCache.new(nil,nil,262144,ram_mib:32)
    target = Target.new(0)
    cache.instance_variable_set(:@target,target)
    pinned, branch = 32768, 65536
    explicit = [196608,204800,221184,229376,245760,253952]
    cache.instance_variable_set(:@pinned,pinned)
    cache.instance_variable_set(:@thin_request_stops,explicit)
    positions=(1..31).map { |i| i*8192 }
    positions.each do |n|
      target.position=n
      cache.send(:checkpoint,n,branch:n==branch)
    end
    checkpoints=cache.instance_variable_get(:@checkpoints)
    assert_equal checkpoints.to_h { |n,state| [n,[n,nil]] },checkpoints
    [checkpoints.keys,positions,[pinned,branch,*explicit]]
  ensure
    ENV['CITRON_CACHE_THIN'] = prev
  end

  def test_default_preserves_grid_and_opt_in_keeps_required_positions
    dense,positions,protected = checkpoint_layout(false)
    assert_equal positions,dense
    thin,_,_ = checkpoint_layout(true)
    assert_operator thin.size,:<,dense.size
    assert_empty protected-thin
    assert_operator thin.size,:<=,Citron::PromptCache::MAX_CHECKPOINTS
    assert_equal dense.last,thin.last
  end
end
