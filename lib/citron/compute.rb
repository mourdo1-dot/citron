require_relative 'native'

module Citron
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
    SAVE_STATE = 22
    LOAD_STATE = 23

    def self.record_state_transfers(ctx, ranges)
      [[SAVE_STATE,:output],[LOAD_STATE,:input]].each do |mode,method|
        check(begin_extra(ctx, mode-2))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    def self.read_state(arena, ranges)
      ranges.map { |offset,words| arena[offset*4,words*4] }
    end

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : "\0" * (words*4)
      end
    end

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    def self.check(status)
      raise "Vulkan returned #{status}" unless status.zero?
    end

    GIB = 1024.0**3

    # CITRON_NARROW=name,name (or all): use the narrow-batch code path for these wide prompt kernels, to find
    # or avoid one that a driver gets wrong. Names: temps conv halfplanes experttile sparse smallwmma
    # densewmma backbone iq4 panel projection mixer hc ssmout sparsegated; none clears the default.
    # Windows default: sparse. With AMD's Windows driver, a graph built for prompt batches of 64 or more
    # returned NaN logits whenever the sparse-attention matrix kernel and the batch-local scratch were both
    # on (RX 9060 XT, 2026-12-14; either one alone was correct). The narrow sparse-attention path is used instead.
    NARROW = ENV.fetch('CITRON_NARROW', Gem.win_platform? ? 'sparse' : '').downcase.split(/[,\s]+/)
                .reject { |n| n.empty? || n == 'none' }.freeze
    def self.shared_scratch? = ENV['CITRON_SHARED_SCRATCH'] == '1'

    def self.narrow?(name) = NARROW.include?('all') || NARROW.include?(name.to_s)
    OUT_OF_DEVICE_MEMORY = -2
    class OutOfVram < RuntimeError; end

    # One line per uploaded group (CITRON_VRAM_LOG=0 turns it off), and a clear message instead of
    # "Vulkan returned -2" when the card is full.
    # Decides, once the first group has a device, which trunk groups go to system RAM so that the rest
    # (and the output head, read in full for every token) fit the VRAM Windows grants. Groups are taken
    # from the last layer backwards. The GPU reads them over PCIe: decode slows by roughly the share of
    # layers moved, prompt reading more. Anything else that does not fit still falls back on its own.
    #   CITRON_VRAM_FRACTION  share of the card to plan with (default 0.85: Windows lowered the budget
    #                         from 15.06 to 13.6 GiB of 15.92 while Citron loaded)
    #   CITRON_VRAM_MARGIN_GIB  headroom kept free (default 0.4)
    #   CITRON_HOST_GROUPS    force this many trunk groups into system RAM (0: never plan any)
    # Usage counts per layer and expert ("layer expert count" lines, the format of PolyStrata's
    # expert-profile.txt for the same Qwen4-35B-A3B experts). Looked up beside the model, or at
    # CITRON_EXPERT_PROFILE.
    class ExpertProfile
      attr_reader :file

      def self.path(model_path) = ENV['CITRON_EXPERT_PROFILE'] || File.join(File.dirname(model_path), 'expert-profile.txt')

      # What Citron learned from your own conversations (ExpertFollowing writes it beside the profile).
      def self.learned_path(file) = ENV['CITRON_EXPERT_LEARNED'] || File.join(File.dirname(file), 'expert-learned.txt')

      def self.read_counts(file)
        counts = Hash.new { |h, k| h[k] = Hash.new(0) }
        File.foreach(file) do |line|
          layer, expert, n = line.split
          counts[Integer(layer)][Integer(expert)] += Float(n) if n
        end
        counts
      end

      def self.load(model_path)
        file = path(model_path)
        return nil unless File.file?(file)
        counts = read_counts(file)
        return nil if counts.empty?
        learned = nil
        learned_file = learned_path(file)
        if ENV['CITRON_EXPERT_LEARNED'] != 'off' && File.file?(learned_file)
          begin
            learned = read_counts(learned_file)
            learned = nil if learned.empty?
          rescue ArgumentError, SystemCallError => e
            warn "[citron] plan: ignoring #{learned_file}: #{e.message}"
          end
        end
        new(counts, file, learned, learned && learned_file)
      rescue ArgumentError, SystemCallError => e
        warn "[citron] plan: ignoring expert profile #{file}: #{e.message}"
        nil
      end

      # Selections per layer after which the learned counts weigh as much as the profile.
      LEARNED_WEIGHT = 20_000

      attr_reader :learned_file

      def initialize(counts, file, learned = nil, learned_file = nil)
        @counts, @file = counts, file
        @totals = counts.transform_values { |h| h.values.sum.to_f }
        @learned, @learned_file = learned, learned_file
        @learned_totals = (learned || {}).transform_values { |h| h.values.sum.to_f }
      end

      def label = @learned ? "#{File.basename(@file)} + #{File.basename(@learned_file)}" : File.basename(@file)

      # Share of this layer's expert selections that went to this expert: the profile, blended with what
      # was learned from your conversations as that grows.
      def share(layer, expert)
        base = profile_share(layer, expert)
        n = @learned_totals[layer].to_f
        return base unless n.positive?
        w = n / (n + LEARNED_WEIGHT)
        (1 - w) * base + w * (@learned[layer].fetch(expert, 0) + 0.5) / n
      end

      def learned_counts = @learned || {}

      private

      def profile_share(layer, expert)
        total = @totals[layer]
        return 1.0 / 256 unless total&.positive?
        (@counts[layer].fetch(expert, 0) + 0.5) / total
      end
    end

    # Decides, once the first group has a device, what goes to system RAM so that the rest (and the
    # output head, read in full for every token) fit the VRAM Windows grants.
    # Preferred (PolyStrata's idea): keep every layer on the card and move only the least-used experts,
    # chosen with an expert profile, to system RAM pages of the same buffer (Vulkan sparse binding).
    # With the profile of this model, the coldest 10% of experts receive under 1% of expert reads.
    # Fallback (no sparse binding or no profile): whole groups from the last layer backwards.
    #   CITRON_VRAM_FRACTION    share of the card to plan with (default 0.85: Windows lowered the budget
    #                           from 15.06 to 13.6 GiB of 15.92 while Citron loaded)
    #   CITRON_VRAM_MARGIN_GIB  headroom kept free (default 0.2)
    #   CITRON_EXPERT_SPILL=0   never split experts; move whole groups
    #   CITRON_HOST_GROUPS      force this many trunk groups into system RAM
    class Placement
      attr_reader :host, :resident

      def initialize(groups, extra_bytes: 0)
        @groups, @extra, @host, @split, @decided = groups, extra_bytes, [], {}, false
      end

      # 1: system RAM; 2: VRAM, system RAM if full; or packed [start, end) byte ranges for system RAM.
      def place_for(graph, ctx)
        decide(ctx) unless @decided
        return 1 if @host.include?(graph)
        @split.fetch(graph, 2)
      end

      private

      def decide(ctx)
        @decided = true
        trunk = @groups.reject { |g| g.logits? || g.resident_arena_bytes.zero? }.reverse
        if (forced = ENV['CITRON_HOST_GROUPS'])
          @host = trunk.first(forced.to_i)
        else
          used, budget, size, known = Compute.vram(ctx)
          return warn('[citron] plan: no VRAM budget from the driver; groups that do not fit fall back to system RAM') unless known
          limit = [budget, size * ENV.fetch('CITRON_VRAM_FRACTION', '0.85').to_f].min
          # 0.2 GiB margin: on the RX 9060 XT the driver accepted allocations up to 13.56 of a 13.58 GiB budget.
          free = limit - used - ENV.fetch('CITRON_VRAM_MARGIN_GIB', '0.2').to_f * GIB
          need = @groups.sum(&:resident_arena_bytes) + @extra
          deficit = need - free
          warn format('[citron] plan: model needs %.2f GiB, %.2f GiB usable (budget %.2f, card %.2f, %.2f in use)',
                      need / GIB, free / GIB, budget / GIB, size / GIB, used / GIB)
          return if deficit <= 0
          return if split_experts(ctx, trunk, deficit)
          trunk.each do |g|
            break if deficit <= 0
            @host << g
            deficit -= g.resident_arena_bytes
          end
        end
        return if @host.empty?
        moved = @host.sum(&:resident_arena_bytes)
        warn format('[citron] plan: %d group(s) (%s, %.2f GiB) go to system RAM; decode is slower for those layers',
                    @host.size, @host.map(&:vram_label).reverse.join(', '), moved / GIB)
      end

      def split_experts(ctx, trunk, deficit)
        return false if ENV['CITRON_EXPERT_SPILL'] == '0'
        page = Compute.sparse_page(ctx)
        unless page
          warn '[citron] plan: the driver cannot keep part of a buffer in system RAM (no sparse binding); moving whole layers'
          return false
        end
        profile = ExpertProfile.load(@groups.first.model_path)
        unless profile
          warn "[citron] plan: no expert profile at #{ExpertProfile.path(@groups.first.model_path)}; moving whole layers"
          return false
        end
        tensors = trunk.flat_map { |g| g.expert_slices.map { |layer, offset, slice, count| [g, layer, offset, slice, count] } }
        return false if tensors.empty?
        @page, @profile = page, profile
        dynamic = ENV['CITRON_EXPERT_FOLLOWING'] != 'off' || ENV['CITRON_RESIDENT_GROWTH'] != 'off'
        if dynamic
          shared = ENV['CITRON_EXCHANGE_MIB'] unless ENV['CITRON_EXCHANGE_GROUP']=='guarded'
          deficit += %w[8 16 32].include?(shared) ? (shared.to_i << 20) : ExpertFollowing::EXCHANGE_BYTES * trunk.size
        end
        # The attention cache past the first RESIDENT_CONTEXT tokens goes first: no conversation reads it until it
        # grows that long, and ContextResidency brings it to the card 16K tokens at a time when one does.
        kv_gained = 0
        @kv_host = Hash.new { |h, k| h[k] = [] }
        capacity = trunk.map { |g| g.instance_variable_get(:@capacity) }.compact.min
        @capacity = capacity
        @resident = capacity && ExpertFollowing.resident_context(capacity)
        if @resident && @resident < capacity
          trunk.each do |g|
            g.context_caches.each do |offset, stride|
              start, length = offset + @resident * stride, (capacity - @resident) * stride
              @kv_host[g] << [start, start + length]
              kv_gained += [(start + length) / page - (start + page - 1) / page, 0].max * page
            end
          end
          warn format('[citron] plan: the attention cache past the first %d of %d tokens (%.2f GiB) waits in system RAM; ' \
                      'it moves to the card as a conversation grows', @resident, capacity, kv_gained / GIB) if kv_gained.positive?
        end
        deficit -= kv_gained
        members = Hash.new { |h, k| h[k] = [] }
        tensors.each_with_index { |(g, layer, _, _, count), i| count.times { |e| members[[g, layer, e]] << i } }
        layers = tensors.map { |t| t[1] }.uniq.size
        chosen = Hash.new { |h, k| h[k] = {} }
        target = [deficit + 64 * 1024**2, 0].max
        gained, picked, reads = 0, 0, 0.0
        members.keys.sort_by { |_, layer, e| profile.share(layer, e) }.each do |key|
          break if gained >= target
          _, layer, e = key
          members[key].each do |i|
            _, _, offset, slice, count = tensors[i]
            set = chosen[i]
            set[e] = true
            first = offset + e * slice
            ((first / page)..((first + slice - 1) / page)).each do |p|
              lo, hi = p * page, (p + 1) * page
              next if lo < offset || hi > offset + count * slice # shared with another tensor: stays in VRAM
              # A page moves once every expert overlapping it has been chosen; count it when that happens.
              gained += page if (((lo - offset) / slice)..((hi - 1 - offset) / slice)).all? { |x| set[x] }
            end
          end
          picked += 1
          reads += profile.share(layer, e)
        end
        chosen.each do |i, set|
          g, _, offset, slice, = tensors[i]
          ranges = (@split[g] ||= [])
          set.keys.sort.slice_when { |a, b| b != a + 1 }.each do |run|
            ranges << offset + run.first * slice << offset + (run.last + 1) * slice
          end
        end
        @kv_host.each { |g, list| list.each { |a, b| (@split[g] ||= []) << a << b } }
        # Whole pages of each expert slice, by graph: in system RAM, and on the card least used first.
        @runs = Hash.new { |h, k| h[k] = {host: [], queue: []} }.compare_by_identity
        tensors.each_with_index do |(g, layer, offset, slice, count), i|
          count.times do |e|
            first, last = (offset + e * slice + page - 1) / page, (offset + (e + 1) * slice) / page
            next unless last > first
            (chosen[i][e] ? @runs[g][:host] : @runs[g][:queue]) << [first, last - first, layer * 256 + e]
          end
        end
        @runs.each_value { |r| r[:queue].sort_by! { |_, _, key| profile.share(key / 256, key % 256) } }
        trunk.each { |g| g.report_routing = true } if dynamic && ENV['CITRON_EXPERT_FOLLOWING'] != 'off'
        @split.transform_values! { |r| r.pack('Q<*') }
        warn format('[citron] plan: %.2f GiB of the least-used experts (%d of %d) go to system RAM, %.1f%% of expert reads ' \
                    'by %s; every layer stays on the card', gained / GIB, picked, members.size, 100 * reads / layers,
                    profile.label)
        true
      end

      public

      # [ExpertFollowing::Following, ExpertFollowing::ContextResidency] once every group has its device (nil each
      # when off or when nothing was split).
      def dynamic
        return [nil, nil] unless @runs && !@runs.empty?
        # Started before the native code was rebuilt: pages stay where the plan put them.
        return [nil, nil] unless Compute.respond_to?(:exchange_ranges)
        following = residency = nil
        if ENV['CITRON_EXPERT_FOLLOWING'] != 'off'
          prior = Array.new(@runs.values.flat_map { |r| (r[:host] + r[:queue]).map(&:last) }.max.to_i + 1) do |k|
            @profile.share(k / 256, k % 256)
          end
          entries = @runs.filter_map do |g, r|
            next unless g.report_routing && !r[:host].empty?
            ExpertFollowing::Following::Entry.new(g, r[:host], r[:queue], (r[:host] + r[:queue]).sort)
          end
          unless entries.empty?
            following = ExpertFollowing::Following.new(entries, prior, @page)
            if ENV['CITRON_EXPERT_LEARNED'] != 'off'
              following.remember(ExpertProfile.learned_path(@profile.file), @profile.learned_counts)
            end
          end
        end
        if ENV['CITRON_RESIDENT_GROWTH'] != 'off' && @resident && @resident < @capacity
          entries = @kv_host.keys.map do |g|
            ExpertFollowing::ContextResidency::Entry.new(g, g.context_caches, @runs[g][:queue], [])
          end
          residency = ExpertFollowing::ContextResidency.new(entries, @resident, @capacity, @page) unless entries.empty?
        end
        warn format('[citron] plan: experts follow the conversation%s', residency ? '; the cache grows on the card with it' : '') if following
        [following, residency]
      end
    end

    def self.vram_check(ctx, status, label, bytes, weights: nil)
      used, budget, size, known = vram(ctx)
      if status == OUT_OF_DEVICE_MEMORY
        free = known ? (budget - used) / GIB : nil
        raise OutOfVram, format('out of VRAM while loading %s (%.2f GiB)%s. Lower --context-size, keep --prefill-batch 512, ' \
                                'or close programs that use the GPU (browsers, overlays).', label, bytes / GIB,
                                free ? format('; %.2f GiB of the %.2f GiB Windows budget was still free', free, budget / GIB) : '')
      end
      check(status)
      return if ENV['CITRON_VRAM_LOG'] == '0'
      where = if local_in_host(ctx)
                'in system RAM'
              elsif (cold = host_bytes(ctx)).positive?
                format('on the card, %.2f GiB of cold experts in system RAM', cold / GIB)
              else
                'on the card'
              end
      label = "#{label} (#{format('%.2f', weights / GIB)} weights)" if weights
      if known
        warn format('[citron] %-48s %5.2f GiB %s; VRAM in use %5.2f of %5.2f GiB budget (card %5.2f GiB)',
                    label, bytes / GIB, where, used / GIB, budget / GIB, size / GIB)
      else
        warn format('[citron] %-48s %5.2f GiB %s (card %5.2f GiB, no budget extension)', label, bytes / GIB, where, size / GIB)
      end
    end

    # From upstream PR #8: AMD's Windows driver refuses host-visible allocations above 4 GiB - 256 KiB, although
    # maxStorageBufferRange is 4 GiB - 1. Layer groups split until each arena fits.
    MAX_ARENA_BYTES = Integer(ENV.fetch('CITRON_MAX_ARENA_BYTES', Gem.win_platform? ? 0xfffc_0000 : 0xffff_ffff))

    # upload: the caller copies the arena to device memory (Compute.upload),
    # so the initial mapped arena is allocated in system memory (upstream PR #15).
    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil, upload: false)
      raise RangeError, "arena size #{bytes} is outside 1..#{MAX_ARENA_BYTES} bytes" unless bytes.between?(1, MAX_ARENA_BYTES)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index, upload)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
require_relative 'expert_following'
