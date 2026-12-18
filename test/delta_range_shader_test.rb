require 'minitest/autorun'
require_relative '../lib/citron/server'

class DeltaRangeShaderTest < Minitest::Test
  def schedule(batch,range_available)
    graph = Citron::Qwen4.allocate
    graph.instance_variable_set(:@batch,batch)
    graph.instance_variable_set(:@delta_coefficients,321)
    graph.instance_variable_set(:@position,654)
    out = []
    graph.instance_variable_set(:@prompt_dispatches,out)
    graph.define_singleton_method(:delta_range_shader_available?) { range_available }
    graph.define_singleton_method(:prompt_op) { |*| }
    graph.define_singleton_method(:prompt_kernel) { |shader| shader }
    graph.send(:schedule_delta,(0...16).to_a,256)
    out.map { |shader,args,x,y| [shader,args.unpack('L<*'),x,y] }
  end

  def test_archived_package_uses_one_whole_batch
    stages = schedule(4096,false)
    assert_equal 1, stages.length
    shader,params,x,y=stages.first
    assert_equal 'qwen4_delta_wave',shader
    assert_equal [4096,654,0,0,0],params[6,5]
    assert_equal [128,1],[x,y]
  end

  def test_versioned_range_artifact_preserves_clean_schedule
    stages=schedule(4096,true)
    assert_equal ['qwen4_delta_wave_ranges']*4,stages.map(&:first)
    assert_equal [0,1024,2048,3072],stages.map { |row| row[1][9] }
    assert_equal [1024]*4,stages.map { |row| row[1][10] }
    assert_equal 1,schedule(1024,true).size
    assert_equal 'qwen4_delta_wave',schedule(1024,true).first.first
  end
end
