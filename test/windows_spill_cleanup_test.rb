require 'minitest/autorun'
require 'json'
require 'open3'
require 'rbconfig'
require 'timeout'
require 'tmpdir'
require_relative '../lib/citron/prompt_cache'

class WindowsSpillCleanupTest < Minitest::Test
  def test_named_fallback_is_readable_and_removed_on_close
    original = File.method(:unlink)
    File.define_singleton_method(:unlink) { |path| raise Errno::EACCES, path }
    io = Citron::SpillFile.open
    assert File.file?(io.path), 'the unsupported unlink case should retain its fallback name'
    io.pwrite('temporary data', 7)
    assert_equal 'temporary data', io.pread(14, 7)
  ensure
    File.define_singleton_method(:unlink, original) if original
    io&.close
    refute File.exist?(io.path), 'fallback file should disappear on close' if io
  end

  def test_spill_is_gone_if_process_is_killed
    skip 'Windows Ruby share-delete option unavailable' unless Gem.win_platform? && defined?(File::SHARE_DELETE)
    script = <<~'RUBY'
      require 'json'
      require 'citron/prompt_cache'
      at_exit { File.write(File.join(Dir.tmpdir, 'graceful-exit'), 'unexpected') }
      io = Citron::SpillFile.open
      payload = 'retain bytes while unlinked'
      io.pwrite(payload, 11)
      raise 'bad spill bytes' unless io.pread(payload.bytesize, 11) == payload
      STDOUT.puts JSON.generate(path: io.path, visible: File.exist?(io.path))
      STDOUT.flush
      sleep 30
    RUBY
    Dir.mktmpdir('citron-kill-spill') do |dir|
      vars = {'TEMP'=>dir,'TMP'=>dir,'TMPDIR'=>dir}
      Open3.popen3(vars, RbConfig.ruby, '-I', File.expand_path('../lib', __dir__), '-e', script) do |stdin, stdout, stderr, child|
        stdin.close
        row = nil
        begin
          line = Timeout.timeout(10) { stdout.gets }
          refute_nil line, (stderr.read if line.nil?)
          row = JSON.parse(line)
          refute row.fetch('visible'), 'Windows spill name should be unlinked during use'
        ensure
          if child.alive?
            begin
              Process.kill('KILL', child.pid)
            rescue Errno::ESRCH
            end
          end
          Timeout.timeout(10) { child.value }
        end
        refute File.exist?(File.join(dir, 'graceful-exit')), 'fixture exited through Ruby at_exit'
        refute File.exist?(row.fetch('path')), 'abrupt shutdown leaked a named spill'
      end
    end
  end
end
