require_relative '../lib/citron/weights'
require_relative '../lib/citron/compute'

module Citron
  # The first Qwen4 block has IQ2_XXS gate/up and IQ3_S down projections.
  # Record either the routed experts alone or the full FFN with a live router.
  class Qwen4FFN
    attr_reader :x, :ids, :routing, :out, :mixture, :used, :experts, :dim

    def initialize(model, group, full:)
      @model = model
      @used = model.metadata.fetch('qwen4exp.expert_used_count')
      @words = 0
      @dispatches = []
      @weights = []
      gate, up, down = %w[gate up down].map { |s| weight("ffn_#{s}_exps", s == 'down' ? 'IQ3_S' : 'IQ2_XXS') }
      @dim, ff, @experts = gate.last.dims
      raise 'unsupported expert shapes' unless up.last.dims == gate.last.dims && down.last.dims == [ff, @dim, @experts]
      raise 'invalid expert group size' unless group.positive? && @used % group == 0
      @build = File.expand_path('../build', __dir__)
      @tables = File.binread(File.join(@build, 'iq-tables.bin'))
      @table = alloc(@tables.size / 4)
      @x, @ids, @routing, hidden, @mixture = [@dim, @used, @used, @used*ff, @dim].map { |n| alloc(n) }

      if full
        logits = projection('ffn_gate_inp', @x, 'F32')
        record(1, 1, 8, logits, @ids, @routing, @experts, @used)
      end
      (0...@used).step(group) do |first|
        [0, 1].each do |op|
          record(0, op.zero? ? group*ff : @dim, op, gate.first, up.first, down.first, @table,
                 @x, @ids, @routing, hidden, @mixture, @dim, ff, first, group)
        end
      end
      @out = @mixture
      if full
        g = projection('ffn_gate_shexp', @x, 'Q8_0')
        u = projection('ffn_up_shexp', @x, 'Q8_0')
        width = model.metadata.fetch('qwen4exp.expert_shared_feed_forward_length')
        activation = alloc(width)
        record(1, (width + 63)/64, 3, g, u, activation, width)
        shared = projection('ffn_down_shexp', activation, 'Q8_0')
        coefficient = projection('ffn_gate_inp_shexp', @x, 'F32')
        @out = alloc(@dim)
        record(1, (@dim + 63)/64, 9, @mixture, coefficient, shared, @out, @dim)
      end
    end

    def run
      Compute.open(@words * 4, File.join(@build, 'moe.spv')) do |ctx, arena|
        name = Compute.device_name(ctx).to_s
        raise "expected RX 7900 XTX, found #{name}" unless name.match?(/7900 XTX|GFX1[12]/)
        %w[decode q8_matvec f32_matvec].each do |kernel|
          shader = File.binread(File.join(@build, "#{kernel}.spv"))
          Compute.check(Compute.add_kernel(ctx, shader, shader.bytesize))
        end
        File.open(@model.path, 'rb') do |io|
          @weights.each do |offset, tensor, bytes|
            io.seek(tensor.offset)
            arena[offset * 4, bytes] = Weights.read_exact(io, bytes)
          end
        end
        arena[@table * 4, @tables.size] = @tables
        @dispatches.each { |kernel, groups, params| Compute.record(ctx, kernel, params, groups) }
        Compute.check(Compute.finish(ctx))
        yield ctx, arena, name
      end
    end

    private

    def alloc(words)
      offset = @words
      @words += words
      offset
    end

    def record(kernel, groups, *params)
      @dispatches << [kernel, groups, (params + Array.new(16 - params.size, 0)).pack('L16')]
    end

    def weight(name, type)
      t = @model.tensors.fetch("blk.0.#{name}.weight")
      raise "expected #{type} for #{name}" unless t.type == type
      bytes = Weights.row_size(t) * t.dims.drop(1).reduce(1, :*)
      offset = alloc((bytes + 3) / 4)
      @weights << [offset, t, bytes]
      [offset, t]
    end

    def projection(name, x, type)
      offset, t = weight(name, type)
      cols, rows = t.dims
      rows ||= 1
      y = alloc(rows)
      record(type == 'Q8_0' ? 2 : 3, rows, offset, x, y, cols)
      y
    end
  end
end
