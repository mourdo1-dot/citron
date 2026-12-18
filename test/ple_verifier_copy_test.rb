require 'minitest/autorun'
require_relative '../lib/citron/server'

class PLEVerifierCopyTest < Minitest::Test
  def setup
    @compute = Citron::Compute
    @local = @compute.method(:local_copies) if @compute.respond_to?(:local_copies)
    @link = @compute.method(:link)
    @graph = Citron::Qwen4VerifierGraph.allocate
  end

  def teardown
    @compute.define_singleton_method(:local_copies,@local) if @local
    @compute.define_singleton_method(:link,@link)
  end

  def test_snapshot_uses_byte_offsets_and_count
    calls=[]
    @compute.define_singleton_method(:local_copies) { |ctx,bytes,count| calls << [ctx,bytes.unpack('Q*'),count] }
    command=Citron::Qwen4VerifierGraph::PLE_SNAPSHOT_COMMAND
    @graph.send(:record_grid,:vk,command,[2,22,4].pack('L3'),1,1)
    assert_equal [[:vk,[8,88,16],1]],calls
  ensure
    @compute.singleton_class.undef_method(:local_copies) unless @local
  end

  def test_legacy_backend_keeps_copy_direction_and_order
    @compute.singleton_class.undef_method(:local_copies) if @local
    calls=[]
    @compute.define_singleton_method(:link) { |*args| calls << args }
    @graph.send(:record_local_state_copies,:vk,[[2,22,4],[12,32,8]])
    assert_equal [[:vk,:vk,88,8,16],[:vk,:vk,128,48,32]],calls
  end
end
