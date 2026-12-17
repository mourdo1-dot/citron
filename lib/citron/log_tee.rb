module Citron
  # CITRON_LOG=PATH: everything Citron writes to stderr also goes to PATH, with a time stamp per line,
  # so a session can be read back after the console window is closed. A log over 20 MB is moved to PATH.old.
  class LogTee
    def self.install(path)
      return if path.nil? || path.empty?
      require 'fileutils'
      FileUtils.mkdir_p(File.dirname(path))
      File.rename(path, "#{path}.old") if File.file?(path) && File.size(path) > 20 * 1024**2
      file = File.open(path, 'a')
      file.sync = true
      $stderr = new(STDERR, file)
      $stderr.write("---- citron started #{Time.now.strftime('%Y-%m-%d %H:%M:%S')} pid #{Process.pid}: #{ARGV.join(' ')}\n")
    end

    def initialize(console, file)
      @console, @file, @line_start, @lock = console, file, true, Mutex.new
    end

    def write(*parts)
      text = parts.join
      @lock.synchronize do
        @console.write(text)
        stamped = text.gsub(/^(?=.)/) { "[#{Time.now.strftime('%H:%M:%S')}] " }
        stamped = stamped.sub(/\A\[\d\d:\d\d:\d\d\] /, '') unless @line_start
        @file.write(stamped)
        @line_start = text.end_with?("\n")
      end
      text.bytesize
    end

    def <<(text) = (write(text.to_s); self)
    def print(*parts) = (write(*parts); nil)
    def puts(*lines) = (write(lines.empty? ? "\n" : lines.map { |l| l.to_s.end_with?("\n") ? l.to_s : "#{l}\n" }.join); nil)
    def flush = (@console.flush; self)
    def sync = true
    def sync=(_value); end
    def fileno = @console.fileno
    def tty? = false
    def isatty = false
    def respond_to_missing?(name, include_private = false) = @console.respond_to?(name, include_private)
    def method_missing(name, *args, &block) = @console.public_send(name, *args, &block)
  end
end
