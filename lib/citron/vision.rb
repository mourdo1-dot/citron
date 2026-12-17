require 'digest'
require 'tmpdir'
require 'fileutils'

module Citron
  # The image half of a Qwen4 prompt. PolyStrata's picture reader (strata-vision) reads an image with the model's
  # mmproj file and writes its rows as SVE1: int32 'SVE1', n_tokens, nx, ny, n_embd, then n_tokens x n_embd floats.
  # Those rows take the place of the image's <|image_pad|> tokens, and each cell gets its own (t, h, w) position:
  # t = p, h = p + y, w = p + x. The text after the image continues at p + max(nx, ny).
  class Vision
    MAGIC = 0x31455653 # 'SVE1'
    Image = Struct.new(:n, :nx, :ny, :embd, :data) do
      def bytes = embd * 4
      def row(index) = data.byteslice(index * bytes, bytes)
      def grid = "#{n}x#{nx}x#{ny}"
    end

    # The reader process: prints READY <n_embd> once, then OK <n> <nx> <ny> <ms> per ENC line.
    def initialize(mmproj, exe: nil, threads: nil, max_tokens: nil)
      @mmproj = File.expand_path(mmproj)
      raise ArgumentError, "mmproj file not found: #{@mmproj}" unless File.file?(@mmproj)
      @exe = exe || ENV['CITRON_VISION_EXE'] || default_exe
      raise ArgumentError, 'the picture reader (strata-vision) was not found; pass --vision-exe PATH' unless File.file?(@exe)
      @threads = threads || ENV.fetch('CITRON_VISION_THREADS', '8').to_i
      @max_tokens = max_tokens
      @images = {}
      @lock = Mutex.new
      @dir = Dir.mktmpdir('citron-vision-')
      @counter = 0
    end

    attr_reader :mmproj, :exe

    def default_exe
      here = File.expand_path('../../..', __dir__) # E:/Citron
      [File.expand_path('../Polystrata/terminal/engine-poly/strata-vision.exe', here),
       File.expand_path('../../Polystrata/terminal/engine-poly/strata-vision.exe', here),
       'strata-vision'].find { |candidate| File.file?(candidate) }
    end

    def close
      @lock.synchronize do
        @io&.close rescue nil
        @io = nil
      end
      FileUtils.remove_entry(@dir) if File.directory?(@dir)
    end

    # The image as rows and grid. The same bytes are encoded once.
    def encode(source)
      path, temp = local_path(source)
      key = Digest::SHA256.file(path).hexdigest
      @lock.synchronize { @images[key] ||= encode_file(path) }
    ensure
      FileUtils.rm_f(path) if temp
    end

    # ids: the prompt's token ids. Every image_pad id in order is replaced by its image's rows.
    # Returns [ids, positions, rows] where positions is one [t, h, w] per token and rows maps a
    # token index to its packed float row (n_embd floats).
    def self.expand(ids, images, pad_id)
      out, positions, rows = [], [], {}
      p = 0
      image = 0
      ids.each do |id|
        if id == pad_id
          raise ArgumentError, 'the prompt has more image markers than images' if image >= images.size
          img = images[image]
          image += 1
          img.n.times do |j|
            y, x = j / img.nx, j % img.nx
            positions << [p, p + y, p + x]
            rows[out.size] = img.row(j)
            out << pad_id
          end
          p += [img.nx, img.ny].max
        else
          positions << [p, p, p]
          out << id
          p += 1
        end
      end
      raise ArgumentError, 'the prompt has fewer image markers than images' unless image == images.size
      [out, positions, rows]
    end

    # The pad token id, read from the vocabulary, so a prompt built from text expands exactly.
    def self.image_pad(vocab)
      ids = Vocab.tokens(vocab, '<|image_pad|>')
      raise ArgumentError, 'the vocabulary has no <|image_pad|> token' unless ids.size == 1
      ids.first
    end

    private

    # [path, temporary]
    def local_path(source)
      raise ArgumentError, 'expected an image source' unless source.is_a?(String) && !source.empty?
      if source.start_with?('data:')
        header, data = source.split(',', 2)
        raise ArgumentError, 'expected a base64 data URL' unless data && header.include?(';base64')
        path = File.join(@dir, "image-#{@counter += 1}.png")
        File.binwrite(path, data.unpack1('m0'))
        [path, true]
      elsif source.match?(%r{\Ahttps?://})
        raise ArgumentError, 'remote image URLs are not fetched; send a data URL or a local file path'
      else
        path = File.expand_path(source)
        raise ArgumentError, "image file not found: #{source}" unless File.file?(path)
        [path, false]
      end
    end

    def start
      return @io if @io
      args = [@exe, '--mmproj', @mmproj, '--threads', @threads.to_s]
      args += ['--max-tokens', @max_tokens.to_s] if @max_tokens
      @io = IO.popen(args, 'r+')
      @io.binmode
      @io.sync = true
      line = @io.gets
      raise ArgumentError, "the picture reader did not start: #{line ? line.strip : 'no output'}" unless line.to_s.start_with?('READY ')
      @embd = line.split[1].to_i
      @io
    end

    def encode_file(path)
      out = File.join(@dir, "rows-#{@counter += 1}.sve")
      io = start
      io.puts "ENC #{path} #{out}"
      line = io.gets
      raise ArgumentError, "the picture reader failed: #{line ? line.strip : 'no output'}" unless line.to_s.start_with?('OK ')
      _, n, nx, ny = line.split
      parse(out, n.to_i, nx.to_i, ny.to_i)
    ensure
      FileUtils.rm_f(out) if out
    end

    def parse(path, n, nx, ny)
      raw = File.binread(path)
      magic, count, grid_x, grid_y, embd = raw.unpack('l<5')
      raise ArgumentError, 'invalid image embeddings' unless magic == MAGIC && count == n && grid_x == nx && grid_y == ny
      raise ArgumentError, "the picture reader wrote #{embd} columns, the model needs #{@embd}" unless embd == @embd
      raise ArgumentError, 'invalid image grid' unless nx * ny == n && n.positive?
      Image.new(n, nx, ny, embd, raw.byteslice(20, n * embd * 4))
    end
  end
end
