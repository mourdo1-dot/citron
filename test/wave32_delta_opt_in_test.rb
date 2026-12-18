require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citron/qwen4_verifier'

class Wave32DeltaOptInTest < Minitest::Test
  KEY = 'CITRON_VERIFY_DELTA_WAVE32'
  NAMES = %w[qwen4_verify_delta qwen4_delta_commit].freeze

  def setup
    @saved = ENV.delete(KEY)
  end

  def teardown
    ENV[KEY] = @saved
  end

  def choose(exists)
    graph = Citron::Qwen4VerifierGraph.allocate
    File.stub(:file?, exists) do
      NAMES.map { |name| graph.send(:verification_delta_shader, name) }
    end
  end

  def test_off_by_default
    assert_equal NAMES, choose(->(_path) { flunk 'Opt-in disabled: no file probing' })
  end

  def test_changes_both_kernels_when_all_four_files_exist
    ENV[KEY] = '1'
    seen = []
    actual = choose(->(path) { seen << path; true })
    assert_equal NAMES.map { |name| "#{name}_wave32" }, actual
    assert_equal 4, seen.uniq.size
    assert_equal 2, seen.count { |path| path.include?('/workspace/') }
  end

  def test_uniform_address_variant_is_limited_to_width_four
    ENV[KEY] = '1'
    graph = Citron::Qwen4VerifierGraph.allocate
    File.stub(:file?, true) do
      [2,3,5,6,7,8].each do |width|
        assert_equal 'qwen4_verify_delta_wave32', graph.send(:verification_delta_shader, NAMES.first, width: width)
      end
      assert_equal 'qwen4_verify_delta_wave32_uniform4', graph.send(:verification_delta_shader, NAMES.first, width: 4)
      assert_equal 'qwen4_delta_commit_wave32', graph.send(:verification_delta_shader, NAMES.last, width: 4)
    end
  end

  def test_missing_uniform_workspace_variant_leaves_wave32_usable
    ENV[KEY] = '1'
    graph = Citron::Qwen4VerifierGraph.allocate
    File.stub(:file?, ->(path) { !path.end_with?('/workspace/qwen4_verify_delta_wave32_uniform4.spv') }) do
      assert_equal 'qwen4_verify_delta_wave32', graph.send(:verification_delta_shader, NAMES.first, width: 4)
    end
  end

  def test_missing_base_or_workspace_falls_back_to_both_stock_shaders
    ENV[KEY] = '1'
    assert_equal NAMES, choose(->(path) { !path.end_with?('/workspace/qwen4_delta_commit_wave32.spv') })
    assert_equal NAMES, choose(->(path) { !path.end_with?('/qwen4_verify_delta_wave32.spv') })
  end
end
