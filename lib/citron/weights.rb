require_relative 'gguf'
require_relative 'native'

module Citron
  module Weights
    def self.loop_adapter(path)
      require 'digest'
      require 'json'
      # This export folds the gates for passes two and three into its tensors.
      error = "Expected the Looped Qwen4 v2.2 three-pass safetensors adapter at #{path}"
      File.open(path, 'rb') do |io|
        raise ArgumentError, error unless io.stat.size == 24_515_568
        data = io.read
        raise ArgumentError, error unless Digest::SHA256.hexdigest(data) == '48a982575a45f3da3a5afb3845418cf8ba154d68e696b377ee6262486d498d66'
        header_size = data.unpack1('Q<')
        JSON.parse(data.byteslice(8,header_size)).transform_values do |tensor|
          first,last = tensor.fetch('data_offsets')
          data.byteslice(8+header_size+first,last-first)
        end
      end
    end

    def self.row_size(t)
      ggml_row_size(GGUF::TYPES.index(t.type), t.dims.first)
    end

    def self.read_exact(io, size, buffer = nil)
      data = io.read(size, buffer)
      raise EOFError unless data && data.bytesize == size
      data
    end

    def self.load(io, tensor, dest, expand, tile_words: nil)
      io.seek(tensor.offset)
      cols = tensor.dims.first
      rows = tensor.dims.drop(1).reduce(1, :*)
      stride = row_size(tensor)
      # Amortize parallel tile packing across a few MiB of input per read.
      weights_per_chunk = tile_words ? 4 * 1024**2 : 524288
      chunk = [1, weights_per_chunk / cols].max
      chunk = [4, chunk / 4 * 4].max if tile_words
      if expand && tile_words != :half_planes
        convert = decoder(tensor)
        floats = "\0" * (chunk * cols * 4)
      end
      buffer = String.new(encoding: Encoding::BINARY)
      (0...rows).step(chunk) do |start|
        count = [chunk, rows - start].min
        data = read_exact(io, count * stride, buffer)
        if tile_words == :half_planes
          bf16_planes(data, dest + start*stride, count*cols)
        elsif tile_words == :compact
          status = compact_tiles(GGUF::TYPES.index(tensor.type), data, dest + start*stride, cols, count)
          raise "invalid compact tile for #{tensor.name}" unless status.zero?
        elsif expand
          convert.call(data, floats, count * cols)
          ggml_fp32_to_fp16_row(floats, dest + start * cols * 2, count * cols)
        else
          dest[start * stride, data.bytesize] = data
        end
      end
    end

    def self.decoder(tensor)
      type = GGUF::TYPES.index(tensor.type)
      ->(input, output, count) { dequantize(type, input, output, count) }
    end

    # CITRON_PREFETCH=off turns off reading the next prompt batch's n-gram rows ahead.
    def self.prefetch_off? = ENV['CITRON_PREFETCH'] == 'off'

    class MappedRows
      def initialize(path,tensor)
        @cols,@rows = tensor.dims
        @type = GGUF::TYPES.index(tensor.type)
        @size = File.size(path)
        raise EOFError if tensor.offset + Weights.row_size(tensor)*@rows > @size
        @mapping = File.open(path,'rb') { |io| Weights.map_weights(io.fileno,@size) }
        @data = @mapping + tensor.offset
      end

      def gather(ids,copies=1,&output)
        gather_packed(ids.pack('L*'),copies,&output)
      end

      def gather_packed(ids,copies=1,prefetch:false)
        bytes = ids.bytesize*copies*@cols
        data = block_given? ? yield(bytes) : "\0" * bytes
        status = Weights.gather_rows(@data,@type,@cols,@rows,ids,ids.bytesize/4,copies,data,prefetch ? 1 : 0)
        raise RangeError, 'invalid embedding row or type' unless status.zero?
        data
      end

      # Ask the OS for these rows' pages in the background (see citron_prefetch_rows). Advisory: never raises
      # for a read that did not happen.
      def prefetch_packed(ids)
        return if ids.empty? || !@mapping || Weights.prefetch_off?
        Weights.prefetch_rows(@data,@type,@cols,@rows,ids,ids.bytesize/4)
      end

      def close
        Weights.unmap_weights(@mapping) if @mapping
        @mapping = nil
      end
    end
  end
end
