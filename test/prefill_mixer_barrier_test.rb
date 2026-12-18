require 'minitest/autorun'
require_relative '../lib/citron/qwen4_prompt_graph'

class PrefillMixerBarrierTest < Minitest::Test
  WIDTH = 4096
  WORKSPACE = 1 << 30

  def setup
    @graph = Citron::Qwen4PromptGraph.allocate
    @graph.instance_variable_set(:@prompt_kernels, {
      ['qwen4_small_wmma',nil,nil] => 5, ['qwen4_projection_prompt',[40,0],nil] => 6,
      ['qwen4_small_wmma',nil,7] => 7, ['qwen4_projection_prompt',[40,0],7] => 8
    })
    @graph.instance_variable_set(:@workspace_sources, {7=>5,8=>6})
    @graph.instance_variable_set(:@workspace_masks, {7=>[0xfff8,7],8=>[0xfff8,7]})
    @params = [WORKSPACE, WORKSPACE+35_000_000, WORKSPACE+46_000_000,8192,16640,0,0,0,0,260] + [0]*6
    @bulk = [7,@params.pack('L16'),4,WIDTH/64]
    tail = @params.dup
    tail[10] = 256
    @tail = [8,tail.pack('L16'),1,WIDTH/16]
  end

  def schedule(bulk=@bulk, tail=@tail)
    @graph.send(:join_mixer_projections, WIDTH, [bulk,tail])
  end

  def test_enabled_by_default_and_explicitly_reversible
    key = 'CITRON_PREFILL_MIXER_BARRIER'
    prior = ENV.delete(key)
    assert @graph.send(:prefill_mixer_barrier_enabled?)
    ENV[key] = '0'
    refute @graph.send(:prefill_mixer_barrier_enabled?)
    ENV[key] = '1'
    assert @graph.send(:prefill_mixer_barrier_enabled?)
  ensure
    ENV[key] = prior
  end

  def test_exact_pair_changes_only_bulk_barrier
    bulk,tail = schedule
    assert_equal @bulk + [:independent], bulk
    assert_same @tail, tail
    assert_equal 4, @bulk.length
  end

  def test_rejects_aliasing_padding_geometry_and_unknown_format
    bulk = @bulk.dup
    tail = @tail.dup
    [256*10*WIDTH-1, 0].each do |offset|
      params = @params.dup
      params[2] = params[1]+offset
      bulk[1]=params.pack('L16')
      params[10]=256
      tail[1]=params.pack('L16')
      assert_nil schedule(bulk,tail).first[4]
    end
    tail = @tail.dup
    [255,260].each do |first|
      params = @params.dup
      params[10] = first
      tail[1] = params.pack('L16')
      assert_nil schedule(@bulk,tail).first[4]
    end
    assert_nil schedule([*@bulk.take(2),5,WIDTH/64], @tail).first[4]
    @graph.instance_variable_set(:@workspace_masks, {7=>[0xfff8,7],8=>[0xfff9,6]})
    assert_nil schedule.first[4]
    @graph.instance_variable_set(:@workspace_masks, {7=>[0xfff8,7],8=>[0xfff8,7]})
    kernels = @graph.instance_variable_get(:@prompt_kernels)
    kernels.delete(['qwen4_projection_prompt',[40,0],nil])
    kernels[['qwen4_projection_prompt',[41,0],nil]] = 6
    assert_nil schedule.first[4]
  end
end