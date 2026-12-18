require_relative 'qwen4'

module Citron
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    LOOP_MIXERS = [15,19,23,27].freeze

    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    # Layer groups whose arenas fit the VRAM this process can use: when they
    # do not, the K/V caches of the first attention layers move to system
    # memory, one layer at a time.
    # Contexts whose K/V caches need not all sit in the arenas (upstream PR #15). Up to RESIDENT_KV_CONTEXT tokens
    # the caches stay in the arenas: Placement keeps the part past the first 32K in system-RAM pages and
    # ContextResidency trades it onto the card as a conversation grows, which is faster than a separate host
    # buffer. Above that, upstream's VRAM check would move every layer's cache here (the weights alone do not fit
    # a 16 GB card, so the check never passes), and the arenas would trade away all experts for the cache. Instead
    # the K/V caches of the first attention layers go to host buffers, enough that the caches left in the arenas
    # hold no more than a RESIDENT_KV_CONTEXT-token context does.
    #   CITRON_HOST_KV=3,7   choose the layers by hand; CITRON_HOST_KV=none keeps every cache in the arenas
    RESIDENT_KV_CONTEXT = Integer(ENV.fetch('CITRON_RESIDENT_KV_CONTEXT', '262144'))
    def self.groups(model, layers, capacity, batch, **options)
      chosen = Graph.host_kv_setting
      recurrent = model.metadata['qwen4exp.attention.recurrent_layers']
      if !chosen && !options[:looped] && recurrent && capacity > RESIDENT_KV_CONTEXT
        attention = layers.to_a.select { |layer| recurrent.fetch(layer).zero? }
        count = (attention.size * (1 - RESIDENT_KV_CONTEXT.to_f / capacity)).ceil.clamp(0, attention.size)
        chosen = attention.first(count)
      end
      Graph.host_kv_layers = options[:looped] ? [] : (chosen || [])
      groups = build_groups(model, layers, capacity, batch, **options)
      unless Graph.host_kv_layers.empty?
        host = groups.sum { |g| g.kv_words.to_i } * 4
        stage = groups.map { |g| g.kv_words.to_i }.max * 4
        warn format('[citron] plan: the K/V cache of attention layers %s (%.2f GiB) stays in system memory for this %d-token ' \
                    'context; prompt reading uses a %.2f GiB copy on the card', Graph.host_kv_layers.join(','),
                    host / 1024.0**3, capacity, stage / 1024.0**3)
      end
      groups
    end

    def self.build_groups(model, layers, capacity, batch, taps: nil, looped: nil, **options)
      if looped && (layers.to_a != (0...40).to_a ||
          model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.hyper_connection.count','qwen4exp.expert_count') != [2048,4,256])
        raise ArgumentError, '--looped requires the 40-layer, four-stream Qwen4-35B-A3B'
      end
      options[:taps] = taps if taps
      options[:adapter] = looped if looped
      sections = looped ? [[0...12,1],[12...28,3],[28...40,1]] : [[layers,1]]
      groups = []
      # Fine tail: the last CITRON_FINE_TAIL layers (16 on Windows) go in groups of 4, so a context that
      # does not quite fit the VRAM budget moves 4 layers to system RAM instead of 8.
      last = layers.max
      tail = Integer(ENV.fetch('CITRON_FINE_TAIL', Gem.win_platform? ? '16' : '0'))
      tail = [tail, 12].min if looped # only the final 28...40 section; the looped middle keeps its mixer groups
      # With a shared workspace an extra group costs almost no VRAM, so the last 8 layers go in pairs.
      pairs = tail >= 8 && batch >= 64 && (batch >= 1024 || Compute.shared_scratch?) && ENV['CITRON_TAIL_PAIRS'] != '0'
      width = ->(layer) { pairs && layer > last - 8 ? 2 : 4 }
      fine = ->(layer) { tail.positive? && layer > last - tail }
      sections.each do |section,visits|
        slices = []
        section.each do |layer|
          if slices.empty? || slices.last.size >= (fine.(layer) ? width.(layer) : 8) || fine.(layer) != fine.(slices.last.first) ||
             (fine.(layer) && width.(layer) != width.(slices.last.first)) ||
             (looped && LOOP_MIXERS.include?(layer)) ||
             (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
            slices << []
          end
          slices.last << layer
        end
        anchor = groups.last
        slices = slices.flat_map { |slice| build_slice(model,slice,capacity,batch,options,visits) }
        slices.transpose.each_with_index do |pass,i|
          if i.positive?
            # The entry uses the prelude output. All four mixers read the previous pass's exit.
            pass.each { |g| g.reference = groups.last }
            pass.first.reference = anchor
          end
          groups.concat(pass)
        end
      end
      bytes = groups.map(&:scratch_bytes).compact.max
      groups.each { |g| g.workspace_bytes = bytes } if bytes
      # One VRAM copy, the size of the largest host K/V cache, serves the
      # prefill attention of every group whose cache is in system memory.
      stage = groups.map { |g| g.kv_words.to_i }.max
      groups.each { |g| g.kv_stage_words = stage } if stage&.positive?
      groups
    end

    def self.build_slice(model,slice,capacity,batch,options,visits)
      copies = []
      split = (slice.size+1)/2
      begin
        visits.times do |pass|
          # Later visits share weights and reserve their state after the previous visit.
          args = options
          if pass.positive?
            args = options.merge(pass:pass,owner:copies.first,start:copies.last.arena_bytes/4)
            args[:taps] = [] if options[:taps]
          end
          graph = new(model,slice,capacity,batch:batch,checkpoints:false,**args)
          break if graph.arena_bytes > Compute::MAX_ARENA_BYTES
          if graph.ple_input && graph.ple_input >> 30 == 1
            i = slice.index { |layer| model.metadata.fetch('qwen4exp.ple.layers').include?(layer) }
            if i && i.positive?
              split = i
              break
            end
          end
          copies << graph
        end
        if copies.size == visits
          copies.first.storage_bytes = copies.last.arena_bytes if visits > 1
          return [copies]
        end
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      [slice.take(split),slice.drop(split)].flat_map { |half| build_slice(model,half,capacity,batch,options,visits) }
    end

    attr_writer :reference
    attr_reader :scratch_bytes, :tail_modes

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    # From horrified-dev/citron (rx-9060-xt-16gb, 891b770 and f446f0d): the widths that read what a prompt of
    # unknown length leaves after its full batches. A batch costs a fixed amount on top of its rows (every expert
    # it routes to is read once), so a remainder is read in few wide batches instead of 32-token batches and single
    # rows. The server used to record the tails for the length of the first request after a start, so later
    # prompts read most of their remainder one token at a time (a 26-token tool result at ~80 tok/s).
    # CITRON_TAILS=old restores the previous widths.
    GENERAL_TAILS = [[2048,25],[1024,26],[512,20],[256,27],[128,28],[64,29],[32,14],[16,30]].freeze

    def self.tail_modes(batch, tokens=nil, cached:false)
      return GENERAL_TAILS.select { |width,_| width<batch } unless tokens || ENV['CITRON_TAILS'] == 'old'
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens ? tokens%batch%32 : 0
      modes = [[bulk,20],[32,14],[short,21]].select { |width,_| width>1 && width<batch }
      return modes unless batch == 4096 && tokens
      # A cached graph outlives its first prompt. Keep the largest aligned
      # remainder and progressively smaller tiles to avoid repeated 32-row runs.
      modes.concat([[batch-128,25],[1024,26],[256,27]])
      # Keep every aligned remainder on matrix kernels, without changing the
      # short schedules or recording extra commands for one-shot generation.
      modes.concat([[2048,28],[512,29],[128,30]]) if cached
      modes.uniq(&:first).sort_by { |width,_| -width }
    end

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,cached:false,adapter:nil,pass:0,**options)
      @tail_modes = self.class.tail_modes(batch,prompt_tokens,cached:cached)
      # One prompt workspace shared by all groups instead of one per group (upstream: batch 1024+).
      # CITRON_SHARED_SCRATCH=1 also uses it for batches 64-768, which saves ~0.1 GiB of VRAM per group.
      @shared_scratch = !layers.empty? && (batch >= 1024 || (batch >= 64 && Compute.shared_scratch?))
      @retain_output = adapter && (layers.last == 11 || (layers.last == 27 && pass < 2))
      if pass.positive?
        @bridge = 'workspace_entry' if layers.first == 12
        @bridge = "mixer.#{layers.first}" if LOOP_MIXERS.include?(layers.first)
      end
      super(model,layers,capacity,batch:batch,**options)
      prepare_loop_bridge(adapter,pass) if @bridge
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    # Join only the two exact Q8 mixer kernels, whose scalar stores touch
    # columns 0..255 and 256..259, respectively, in each 260-word token row.
    # The tail's existing compute barrier covers both; the launch geometry,
    # buffer descriptors, arithmetic and dispatch order are unchanged.
    def record_prompt_rows(ctx, previous, width, dispatches)
      if width >= 64 && prefill_mixer_barrier_enabled?
        dispatches = join_mixer_projections(width, dispatches)
      end
      super(ctx, previous, width, dispatches)
    end

    def prefill_mixer_barrier_enabled?
      ENV.fetch('CITRON_PREFILL_MIXER_BARRIER', '1') == '1'
    end

    def join_mixer_projections(width, dispatches)
      kernels = @prompt_kernels.invert
      variants = @workspace_sources || {}
      masks = @workspace_masks || {}
      result = nil
      dispatches.each_cons(2).with_index do |(bulk, tail), i|
        bid, tid = bulk.first, tail.first
        next unless independent_mixer_projections?(width, bulk, tail, kernels[variants.fetch(bid,bid)],
                                                  kernels[variants.fetch(tid,tid)], masks[bid], masks[tid])
        result ||= dispatches.dup
        result[i] = bulk.dup
        result[i][4] = :independent
      end
      result || dispatches
    end

    def independent_mixer_projections?(width, bulk, tail, bulk_info, tail_info, bulk_mask, tail_mask)
      tile = case bulk_info&.first
             when 'qwen4_small_wmma' then 64
             when 'qwen4_dense_wmma' then 128
             end
      return false unless tile && tail_info&.first(2) == ['qwen4_projection_prompt', [40,0]]
      return false unless width >= tile && (width % tile).zero? &&
                          bulk[2,2] == [256/tile, width/tile] && tail[2,2] == [1, width/16]
      return false if bulk[4] || tail[4] || bulk_mask != tail_mask

      a,b = [bulk[1],tail[1]].map { |buf| buf.unpack('L16') }
      return false unless a[3] == 8192 && a[9] == 260 &&
                          a[5,4] == [0,0,0,0] && a[10..].all?(&:zero?)
      return false unless b[10] == 256 && (0...16).all? { |i| i == 10 || a[i] == b[i] }

      # These are relocated word offsets. Check each whole read allocation
      # against the full output allocation, including Q8 padding and slack.
      region = ->(addr, words) { [addr >> 30, addr & 0x3fff_ffff, (addr & 0x3fff_ffff) + words] }
      dst = region.call(a[2], width*260)
      return false if dst[0] > 1 || dst[2] > (1 << 30) || (a[4] >> 30) != 0
      [[a[0], width*8192], [a[1], width*256*10], [a[4], 260*256/32*272]].all? do |addr, words|
        read = region.call(addr, words)
        read[0] <= 1 && read[2] <= (1 << 30) &&
          (dst[0] != read[0] || dst[2] <= read[1] || read[2] <= dst[1])
      end
    end

    def prepare_loop_bridge(adapter,pass)
      entry = @bridge == 'workspace_entry'
      @bridge_data = {}
      load = lambda do |name|
        data = adapter.fetch(name)
        addr = reserve(data.bytesize/4)
        @bridge_data[addr] = data
        addr
      end
      @ref_row = reserve(@batch*8192)
      temp = [reserve(@batch*(entry ? 16384 : 8192)),reserve(@batch*128),reserve(@batch*8192)]
      norm_s = load.call(entry ? 'workspace_entry.norm_s.weight' : "#{@bridge}.norm.weight")
      norm_a = entry ? load.call('workspace_entry.norm_a.weight') : 0
      matrices = entry ? %w[entry_a_t entry_b_t] : %w[mix_a_t mix_b_t]
      gates = entry ? %w[gs_tanh gm_tanh] : %w[one_plus_dkappa_tanh gamma_tanh]
      @bridge_args = [entry ? 1 : 0,@input,@ref_row,*temp,norm_s,norm_a,
                      *matrices.map { |n| load.call("#{@bridge}.#{n}") },
                      *gates.map { |n| load.call("pass.#{pass}.#{@bridge}.#{n}") }]
      @bridge_kernel = prompt_kernel('qwen4_loop')
    end

    def record_input_transform(ctx,width)
      return unless @bridge
      Compute.link(ctx,@reference.ctx,@ref_row*4,@reference.output*4,width*8192*4)
      # Normalize four streams, project 8192 (or 16384) → 128 → 8192,
      # then apply the per-stream RMS match and learned residual gates.
      [4,8,512,4].each_with_index do |groups,phase|
        args = [phase,*@bridge_args].pack('L*').ljust(64, "\0")
        Compute.record_grid(ctx,@bridge_kernel,args,groups,width,1)
      end
    end

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    def relocate_extra_schedules(resolve)
      @tails&.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @bridge_data&.each { |addr,data| arena[addr*4,data.bytesize] = data }
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
    end

    def record_extra_schedules(ctx,previous,readback)
      @tails&.each do |mode,(width,_,_,dispatches)|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    # Largest first; a temporary goes below a placed one only if their
    # lifetimes are disjoint in SPANS and in each of OTHERS (see Graph).
    def pack_temporaries(spans, base, others = [])
      locations = {}
      regions = []
      overlap = ->(x, y) { x && y && x.first <= y.last && y.first <= x.last }
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      stop = base
      spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.each do |addr,(first,last)|
        size = @temporary.fetch(addr)
        start = base
        regions.each do |offset,limit,from,to,other|
          next if (last < from || first > to) && others.none? { |o| overlap.(o[addr], o[other]) }
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,first,last,addr])
        locations[addr] = start
        stop = [stop,finish].max
      end
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # Pipelines sharing the same tensor layout share one specialization. The
    # primary decode pipeline is created before its layout is available.
    def workspace_masks
      return @workspace_masks if @workspace_masks
      kernels = @prompt_kernels.invert
      variants = @variants.invert
      primary = [decode_shader, attention_shader, 'prepare']
      masks = {}
      @workspace_sources = {}
      bind = lambda do |op, words|
        id = op.first
        shared = words.each_index.sum { |i| words[i] >> 30 == 1 ? 1 << i : 0 }
        if id.zero? || (masks.key?(id) && masks[id].last != shared)
          shader, formats = kernels[id]
          shader ||= primary[id] || 'tile_matvec'
          formats ||= variants[id]
          variant = prompt_kernel(shader, formats, storage: shared)
          @workspace_sources[variant] = id
          op[0] = id = variant
        end
        masks[id] = [0xffff ^ shared, shared]
      end
      @dispatches.each { |op| bind.call(op,op[2]) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| bind.call(op,op[1].unpack('L16')) }
      end
      @workspace_masks = masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64 && !Compute.narrow?(:sparse)
      alloc(stride,rows:slots)
    end

    def pinned_temporaries
      pins = super - [@input,@output]
      pins << @output if @retain_output
      pins << @input if @bridge
      pins
    end
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def pinned_temporaries
      @shared_scratch ? super - [@ple_input] : super
    end

    def pack_temporaries(spans,base,others = [])
      spans.fetch(@ple_input)[0] = 0 if @shared_scratch && @ple_input
      super
    end

    def build_prompt_schedule
      super
      build_tail_schedules { super }
    end
  end
end
