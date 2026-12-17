module Citron
  # Card and CPU readings for the Work Plan board's hardware row, ported from PolyStrata's telemetry (serve/telemetry.py,
  # #4884): on Windows an AMD card's load, temperatures, power and VRAM come from the driver's own AMD Display Library
  # (atiadlxx.dll, ADL2 PMLog - what HWiNFO and LibreHardwareMonitor read), CPU load from GetSystemTimes. Fiddle only
  # (Ruby's standard library); every call is guarded, anything unreadable is nil, nothing here can stop the server.
  class GpuSensors
    # PMLog sensor ids (LibreHardwareMonitor's ADLPMLogSensors enum), as PolyStrata uses them
    S_EDGE, S_MEM_TEMP, S_HOTSPOT, S_GFX_TEMP, S_SOC_TEMP = 8, 9, 27, 28, 29
    S_ACTIVITY_GFX, S_ACTIVITY_MEM = 19, 20
    S_ASIC_POWER, S_GFX_POWER, S_BOARD_POWER, S_TOTAL_POWERLIMIT = 23, 30, 73, 47
    S_GFX_CLOCK, S_MEM_CLOCK, S_FAN_RPM, S_FAN_PCT = 1, 2, 14, 15
    S_TEMPS = [S_EDGE, S_GFX_TEMP, S_HOTSPOT, S_SOC_TEMP, S_MEM_TEMP].freeze
    ADAPTER_INFO = 1572      # sizeof(AdapterInfo)
    STALL_LIMIT = 60         # identical load+power readings in a row before the PMLog stream is restarted

    def initialize(name_hint = nil)
      @lock = Mutex.new
      @hint = name_hint.to_s.downcase
      @adl = nil
      @cpu_prev = nil
      @stall, @sig = 0, nil
      setup if Gem.win_platform?
    rescue StandardError, LoadError
      @adl = nil
    end

    def ok? = !@adl.nil?

    # {temp_c:, hot_c:, mem_temp_c:, power_w:, power_limit_w:, util_pct:, mem_util_pct:, gfx_mhz:, mem_mhz:, fan_rpm:,
    #  fan_pct:, vram_used_mib:, vram_total_mib:, name:} with what the card reports.
    def gpu
      @lock.synchronize { read_gpu }
    rescue StandardError
      {}
    end

    # Share of the CPU in use since the previous call, in percent (Windows), else nil.
    def cpu_load
      return nil unless Gem.win_platform?
      @lock.synchronize do
        @system_times ||= Fiddle::Function.new(Fiddle.dlopen('kernel32')['GetSystemTimes'],
                                               [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], Fiddle::TYPE_INT)
        idle, kernel, user = Array.new(3) { "\0" * 8 }
        return nil if @system_times.call(idle, kernel, user).zero?
        now = [idle, kernel, user].map { |b| b.unpack1('Q<') }
        prev, @cpu_prev = @cpu_prev, now
        return nil unless prev
        di, dk, du = now.zip(prev).map { |a, b| a - b }
        busy = dk + du
        busy.positive? ? (100.0 * (busy - di) / busy).clamp(0.0, 100.0).round(1) : nil
      end
    rescue StandardError
      nil
    end

    private

    def setup
      require 'fiddle'
      lib = Fiddle.dlopen('atiadlxx.dll')
      # atiadlxx links ucrtbase.dll: its malloc shares the heap ADL frees with
      malloc = begin
        Fiddle.dlopen('ucrtbase.dll')['malloc']
      rescue Fiddle::DLError
        Fiddle.dlopen('msvcrt.dll')['malloc']
      end
      fn = lambda do |name, args|
        Fiddle::Function.new(lib[name], args, Fiddle::TYPE_INT)
      rescue Fiddle::DLError
        nil
      end
      p, i = Fiddle::TYPE_VOIDP, Fiddle::TYPE_INT
      @f = {
        create: fn.('ADL2_Main_Control_Create', [p, i, p]),
        destroy: fn.('ADL2_Main_Control_Destroy', [p]),
        count: fn.('ADL2_Adapter_NumberOfAdapters_Get', [p, p]),
        info: fn.('ADL2_Adapter_AdapterInfo_Get', [p, p, i]),
        query: fn.('ADL2_New_QueryPMLogData_Get', [p, i, p]),
        device: fn.('ADL2_Device_PMLog_Device_Create', [p, i, p]),
        device_destroy: fn.('ADL2_Device_PMLog_Device_Destroy', [p, i, i]),
        support: fn.('ADL2_Adapter_PMLog_Support_Get', [p, i, p]),
        start: fn.('ADL2_Adapter_PMLog_Start', [p, i, p, p, i]),
        stop: fn.('ADL2_Adapter_PMLog_Stop', [p, i, i]),
        vram_used: fn.('ADL2_Adapter_DedicatedVRAMUsage_Get', [p, i, p]),
        mem_info: fn.('ADL2_Adapter_MemoryInfoX4_Get', [p, i, p])
      }
      return unless @f[:create] && @f[:count] && @f[:info] && @f[:query]
      ctx = "\0" * 8
      return unless @f[:create].call(malloc.to_i, 1, ctx).zero?
      @ctx = ctx.unpack1('Q<')
      n = "\0" * 4
      return unless @f[:count].call(@ctx, n).zero?
      count = n.unpack1('l<').clamp(1, 40)
      buf = "\0" * (ADAPTER_INFO * count)
      return unless @f[:info].call(@ctx, buf, buf.bytesize).zero?
      @adapter, @name = pick_card(buf, count)
      return unless @adapter
      @device = 0
      start_pmlog
      @adl = lib
    end

    # The first present AMD discrete card (one ADL row per display; deduped by bus position), preferring the name
    # Vulkan reported; the integrated Radeon only when there is no discrete one.
    def pick_card(buf, count)
      seen = {}
      cards = (0...count).filter_map do |k|
        row = buf.byteslice(k * ADAPTER_INFO, ADAPTER_INFO)
        index = k # the row number, as PolyStrata passes it to ADL
        udid = row.byteslice(8, 256).unpack1('Z*')
        bus, dev, func, vendor = row.byteslice(264, 16).unpack('l<4')
        name = row.byteslice(280, 256).unpack1('Z*').strip
        present, exist = row.byteslice(792, 8).unpack('l<2')
        next if name.empty? || (present.zero? && exist.zero?)
        next unless vendor == 0x1002 || vendor == 1002 || udid.upcase.include?('VEN_1002')
        key = [bus, dev, func].any?(&:positive?) ? [bus, dev, func] : name
        next if seen[key]
        seen[key] = true
        [index, name, name.include?('Graphics')]
      end
      discrete = cards.reject(&:last)
      pool = discrete.empty? ? cards : discrete
      best = pool.find { |_, name, _| !@hint.empty? && @hint.include?(name.downcase.sub(/\Aamd /, '')) } || pool.first
      best && best.first(2)
    end

    def start_pmlog
      return unless @f[:device] && @f[:support] && @f[:start] && @device.zero?
      handle = "\0" * 4
      return unless @f[:device].call(@ctx, @adapter, handle).zero?
      @device = handle.unpack1('L<')
      support = "\0" * 576
      unless @f[:support].call(@ctx, @adapter, support).zero?
        destroy_device
        return
      end
      input = support.byteslice(0, 512) + [1000].pack('L<') + "\0" * 60 # the supported sensors, 1 s samples
      output = "\0" * 8
      destroy_device unless @f[:start].call(@ctx, @adapter, input, output, @device).zero?
    end

    def destroy_device
      @f[:device_destroy]&.call(@ctx, @adapter, @device) if @device.to_i.positive?
      @device = 0
    end

    def restart_pmlog
      @f[:stop]&.call(@ctx, @adapter, @device) if @device.to_i.positive?
      destroy_device
      start_pmlog
    end

    def read_gpu
      return {} unless @adl
      data = "\0" * (4 + 256 * 8)
      unless @f[:query].call(@ctx, @adapter, data).zero?
        start_pmlog
        return {} unless @f[:query].call(@ctx, @adapter, data).zero?
      end
      pairs = data.byteslice(4, 256 * 8).unpack('l<*').each_slice(2).to_a
      val = ->(sid) { pairs[sid][0].zero? ? nil : pairs[sid][1] }
      out = {name: @name}
      out[:temp_c] = S_TEMPS.lazy.map(&val).find { |v| v }&.to_f
      out[:hot_c] = val.(S_HOTSPOT)&.to_f
      out[:mem_temp_c] = val.(S_MEM_TEMP)&.to_f
      out[:util_pct] = val.(S_ACTIVITY_GFX)
      out[:mem_util_pct] = val.(S_ACTIVITY_MEM)
      # RDNA3+ report power as BOARD_POWER; older cards ASIC_POWER or GFX_POWER (watts)
      power = val.(S_BOARD_POWER) || val.(S_ASIC_POWER) || val.(S_GFX_POWER)
      out[:power_w] = power&.positive? ? power.to_f : nil
      limit = val.(S_TOTAL_POWERLIMIT)
      out[:power_limit_w] = limit&.positive? ? limit.to_f : nil
      out[:gfx_mhz] = val.(S_GFX_CLOCK)
      out[:mem_mhz] = val.(S_MEM_CLOCK)
      out[:fan_rpm] = val.(S_FAN_RPM)
      out[:fan_pct] = val.(S_FAN_PCT)
      used = "\0" * 4
      if @f[:vram_used]&.call(@ctx, @adapter, used)&.zero? && (mib = used.unpack1('l<')).positive?
        out[:vram_used_mib] = mib
      end
      info = "\0" * 320
      if @f[:mem_info]&.call(@ctx, @adapter, info)&.zero? && (total = info.unpack1('q<')).positive?
        out[:vram_total_mib] = total / 1024**2
      end
      watch_stall(out)
      out.compact
    end

    # In deep idle the driver can stop sampling while QueryPMLogData_Get keeps returning the frozen buffer.
    def watch_stall(out)
      sig = [out[:util_pct], out[:power_w]]
      @stall = sig == @sig && sig != [nil, nil] ? @stall + 1 : 1
      @sig = sig
      return if @stall < STALL_LIMIT
      restart_pmlog
      @stall = 0
    end
  end
end
