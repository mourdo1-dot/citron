require_relative 'compute'

module Citron
  # After horrified-dev/citron (rx-9060-xt-16gb) 4c757bb and 014c27c, adapted to Citron's Placement.
  #
  # A 16 GB card cannot hold this model with a long context: Placement keeps the least-used experts (by
  # expert-profile.txt) in system RAM pages of the same sparse buffer, and since 2026-12-15 also the attention cache
  # of the context beyond its first RESIDENT_CONTEXT tokens, which no conversation uses until it grows that long.
  # Pages then trade places while Citron runs (Compute.exchange_ranges: contents and memory swap, so results never
  # change, only where the GPU reads them from):
  #   ContextResidency  a conversation that grows past the resident part takes the pages of the least-used experts
  #                     still on the card for its cache, 16K tokens at a time, and gives them back after three
  #                     shorter prompts in a row.
  #   ExpertFollowing   counts which experts the decoded rows route to; every 256 rows the most used experts in
  #                     system RAM trade places with the least used on the card (horrified-dev: 88 -> 104 tok/s on an
  #                     RX 9060 XT with ~2,600-4,600 experts off the card).
  #   CITRON_RESIDENT_CONTEXT=all keeps the whole cache on the card; CITRON_EXPERT_FOLLOWING=off and
  #   CITRON_RESIDENT_GROWTH=off turn the trades off; CITRON_RESIDENT_LOG=1 logs each trade.
  module ExpertFollowing
    RESIDENT_CONTEXT = 32_768
    MINIMUM_RESIDENT = 8192
    EXCHANGE_BYTES = 4 << 20 # VRAM each graph's trades pass through (EXCHANGE_BYTES in src/compute.c)

    def self.resident_context(capacity)
      setting = ENV['CITRON_RESIDENT_CONTEXT']
      return capacity if setting == 'all'
      (setting ? Integer(setting) : RESIDENT_CONTEXT).clamp([MINIMUM_RESIDENT, capacity].min, capacity)
    end

    def self.log? = ENV['CITRON_RESIDENT_LOG'] == '1'

    def self.exchange(graph, trade)
      return if trade.empty?
      Compute.check(Compute.exchange_ranges(graph.ctx, trade.flatten.pack('Q<*')))
    end

    class ContextResidency
      STEP = 16_384
      PATIENCE = 3
      # caches: [byte offset, bytes per token]; queue: the graph's experts on the card, least used first, as
      # [first page, pages, key] (shared with ExpertFollowing).
      Entry = Struct.new(:graph, :caches, :queue, :trades)

      attr_reader :resident

      def initialize(entries, resident, capacity, page, &swap)
        @entries, @resident, @floor, @capacity, @page = entries, resident, resident, capacity, page
        @swap = swap || ->(graph, trade) { ExpertFollowing.exchange(graph, trade) }
        @short = 0
      end

      # Before the GPU uses the cache of the first `tokens` tokens. Memory returns to experts only where a prompt starts.
      def reach(tokens, prompt: false)
        target = [[(tokens + STEP - 1) / STEP * STEP, @floor].max, @capacity].min
        if target > @resident
          @short = 0
          grow(target)
        elsif prompt
          @short = target < @resident ? @short + 1 : 0
          shrink(target) if @short >= PATIENCE
        end
      end

      private

      def edge(offset, stride, tokens)
        tokens >= @capacity ? (offset + @capacity * stride) / @page : (offset + tokens * stride + @page - 1) / @page
      end

      def grow(target)
        started = clock
        trades = {}.compare_by_identity
        from = @resident
        while from < target
          to = [(from / STEP + 1) * STEP, target].min
          @entries.each do |entry|
            trade = entry.caches.flat_map { |offset, stride| take(entry, edge(offset, stride, from), edge(offset, stride, to)) }
            next if trade.empty?
            entry.trades << [from, trade]
            (trades[entry] ||= []).concat(trade)
          end
          from = to
        end
        trades.each { |entry, trade| @swap.call(entry.graph, trade) }
        bytes = trades.each_value.sum { |t| t.sum(&:last) }
        @resident = target
        warn format('[citron] context residency: %d tokens of cache on the card (%.0f MiB traded with experts in %.0f ms)',
                    @resident, bytes / 1048576.0, 1000 * (clock - started)) if ExpertFollowing.log? || bytes.positive?
      end

      # Pairs the cache pages with pages of the next experts in line.
      def take(entry, first, last)
        pairs = []
        while first < last && (expert = entry.queue.first)
          start, pages = expert
          n = [pages, last - first].min
          pairs << [start * @page, first * @page, n * @page]
          first += n
          n == pages ? entry.queue.shift : entry.queue[0] = [start + n, pages - n]
        end
        pairs
      end

      def shrink(target)
        @entries.each do |entry|
          undone = []
          while entry.trades.last && entry.trades.last.first >= target
            trade = entry.trades.pop.last
            entry.queue.unshift(*trade.map { |expert, _, bytes| [expert / @page, bytes / @page] })
            undone.concat(trade)
          end
          @swap.call(entry.graph, undone) unless undone.empty?
        end
        @resident = target
        @short = 0
        warn "[citron] context residency: back to #{@resident} tokens of cache on the card" if ExpertFollowing.log?
      end

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    end

    class Following
      INTERVAL = 256
      BUDGET = 512 << 20
      BUDGETS = 2
      BARGAIN = 2.0
      MINIMUM = 4
      DECAY = 0.8
      PRIOR = 128 * 8
      # host: the graph's experts in system RAM and queue those on the card, least used first: [page, pages, key];
      # index: every run of the graph sorted by first page (runs lent to the cache come back without a key).
      Entry = Struct.new(:graph, :host, :queue, :index)

      attr_reader :moved, :rearrangements

      def initialize(entries, prior, page, &exchange)
        @entries, @page = entries, page
        @exchange = exchange || ->(graph, trade) { ExpertFollowing.exchange(graph, trade) }
        size = [entries.flat_map { |e| e.index.map(&:last) }.max.to_i + 1, prior.size].max
        @heat = Array.new(size, 0.0)
        @prior = Array.new(size) { |i| prior[i].to_f * PRIOR }
        @rows = @moved = @rearrangements = 0
      end

      def note(layer, experts)
        base = layer * 256
        heat, seen = @heat, @seen
        experts.each do |expert|
          next unless expert < 256
          key = base + expert
          heat[key] += 1 if key < heat.size
          seen[key] = seen[key].to_i + 1 if seen
        end
      end

      # Keep what this server learns in FILE (the "layer expert count" format of expert-profile.txt), added
      # to the counts of earlier runs, so the next start places those experts on the card at once.
      # Written at most once a minute while generating, and when Citron exits normally.
      SAVE_EVERY = 60
      LEARNED_CAP = 4_000_000 # selections kept per layer; older counts are halved past it

      def remember(file, earlier)
        @learned_file, @earlier = file, earlier
        @seen = []
        @saved_at = clock
        at_exit { save_learned }
      end

      def save_learned
        return unless @learned_file && @seen && !@seen.empty?
        counts = Hash.new { |h, k| h[k] = Hash.new(0.0) }
        @earlier.each { |layer, h| h.each { |e, n| counts[layer][e] += n } }
        @seen.each_with_index { |n, key| counts[key / 256][key % 256] += n if n }
        counts.each_value do |h|
          h.transform_values! { |n| n / 2 } while h.values.sum > LEARNED_CAP
        end
        tmp = "#{@learned_file}.tmp"
        File.open(tmp, 'w') do |f|
          counts.keys.sort.each { |layer| counts[layer].keys.sort.each { |e| f.puts format('%d %d %.1f', layer, e, counts[layer][e]) } }
        end
        File.rename(tmp, @learned_file)
        @earlier, @seen = counts, []
        @saved_at = clock
      rescue SystemCallError => e
        warn "[citron] expert following: could not save #{@learned_file}: #{e.message}"
        @saved_at = clock
      end

      def step(rows)
        @rows += rows
        settle if @rows >= INTERVAL
      end

      def settle
        rows, @rows = @rows, 0
        save_learned if @seen && clock - @saved_at > SAVE_EVERY
        return if @entries.empty?
        unless @prepared
          @prepared = true
          ready = @entries.all? { |entry| Compute.exchange_ready(entry.graph.ctx).zero? }
          unless ready
            warn '[citron] expert following: off, the card has no memory left to trade through'
            @entries = []
            return
          end
        end
        score = @heat.each_with_index.map { |count, i| count + @prior[i] }
        budget = [BUDGET * [rows.fdiv(INTERVAL), BUDGETS].min / @page / @entries.size, 1].max.to_i
        started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        pages = @entries.sum { |entry| rearrange(entry, score, @heat, budget) }
        @heat.map! { |count| count * DECAY }
        return if pages.zero?
        @moved += pages
        @rearrangements += 1
        return unless ExpertFollowing.log?
        warn format('[citron] expert following: %.1f MiB traded places in %.0f ms', pages * @page / 1048576.0,
                    1000 * (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started))
      end

      private

      def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

      def key(entry, run)
        run[2] ||= begin
          i = entry.index.bsearch_index { |first, _, _| first > run[0] } || entry.index.size
          entry.index.fetch(i - 1).last
        end
      end

      def rearrange(entry, score, seen, budget)
        hot, rest = entry.host.partition { |run| seen[key(entry, run)] >= MINIMUM }
        return 0 if hot.empty?
        hot.sort_by! { |run| -score[run[2]] }
        cold = entry.queue.each { |run| key(entry, run) }.sort_by { |run| score[run[2]] }
        return 0 unless cold.first && score[hot.first[2]] > BARGAIN * score[cold.first[2]]
        trade, arrived, left = [], [], []
        moved = h = c = 0
        while h < hot.size && c < cold.size && moved < budget
          up, down = hot[h], cold[c]
          break unless score[up[2]] > BARGAIN * score[down[2]]
          n = [up[1], down[1], budget - moved].min
          trade << [down[0] * @page, up[0] * @page, n * @page]
          arrived << [up[0], n, up[2]]
          left << [down[0], n, down[2]]
          moved += n
          n == up[1] ? h += 1 : hot[h] = [up[0] + n, up[1] - n, up[2]]
          n == down[1] ? c += 1 : cold[c] = [down[0] + n, down[1] - n, down[2]]
        end
        return 0 if trade.empty?
        @exchange.call(entry.graph, trade)
        entry.host = joined(rest + hot.drop(h) + left)
        entry.queue.replace(joined(cold.drop(c) + arrived).sort_by { |run| score[run[2]] })
        moved
      end

      def joined(runs)
        runs.sort_by(&:first).each_with_object([]) do |run, list|
          last = list.last
          if last && last[2] == run[2] && last[0] + last[1] == run[0]
            list[-1] = [last[0], last[1] + run[1], last[2]]
          else
            list << run
          end
        end
      end
    end
  end
end
