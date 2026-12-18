require 'minitest/autorun'
require 'tmpdir'
require_relative '../lib/citron/expert_following'

class ExpertFollowingCountersTest < Minitest::Test
  def test_unsigned_sentinels_and_persisted_counts
    following = Citron::ExpertFollowing::Following.new([], Array.new(3 * 256, 0), 4096)
    Dir.mktmpdir do |dir|
      file = File.join(dir, 'experts.txt')
      following.remember(file, {0 => {2 => 5.0}, 4 => {0 => 2.0}})
      following.note(0, [0, 0, 2, 256, 0xffff_ffff])
      following.note(2, [255, 0])
      following.note(4, [5]) # outside heat table, still learned
      heat = following.instance_variable_get(:@heat)
      assert_equal 2, heat[0]
      assert_equal 1, heat[2]
      assert_equal 1, heat[512]
      assert_equal 1, heat[767]
      assert_equal 5, heat.sum
      following.save_learned
      expected = "0 0 2.0\n0 2 6.0\n2 0 1.0\n2 255 1.0\n4 0 2.0\n4 5 1.0\n"
      assert_equal expected, File.read(file)
      following.note(0, [0, 255])
      following.save_learned
      expected = "0 0 3.0\n0 2 6.0\n0 255 1.0\n2 0 1.0\n2 255 1.0\n4 0 2.0\n4 5 1.0\n"
      assert_equal expected, File.read(file)
      following.save_learned
      assert_equal expected, File.read(file)
    end
  end
end
