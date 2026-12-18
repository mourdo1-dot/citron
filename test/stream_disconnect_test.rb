require 'minitest/autorun'
require 'stringio'
require_relative '../lib/citron/server'

class StreamDisconnectTest < Minitest::Test
  Cancelled=Citron::PromptCache::Cancelled
  Response=Struct.new(:chunked,:body) do
    def []=(*); end
  end
  class Target
    attr_reader :tokens
    attr_writer :langfix_phase
    def initialize; @tokens=[]; end
    def position = @tokens.size
    def state_bytes = 16
    def snapshot = @tokens.dup
    def rewind(pos,state)
      raise 'bad checkpoint' if pos>0 && @tokens.first(pos)!=state
      @tokens=@tokens.first(pos)
    end
    def prefill(ids,**)
      ids.each_slice(4) do |rows|
        n=position
        @tokens.concat(rows)
        yield(n,rows.size)
      end
    end
    def step(id)
      @tokens << id
      [5,0.0].pack('L<e')
    end
  end
  class Draft
    attr_reader :position,:flushes
    attr_accessor :fail_flush
    def initialize; @position=0; @flushes=0; end
    def state_bytes = 8
    def inject(pos,n,source_row:0,defer:false)
      raise 'wrong injected position' unless @position==pos || @position.nil? || pos>@position
      @position=pos+n
      @pending=defer
    end
    def rewind(pos); @pending=false; @position=pos; end
    def flush_injection
      raise IOError,'GPU injection failed' if @pending && @fail_flush
      @pending=false
      @flushes+=1
    end
    def snapshot
      flush_injection
      @position
    end
  end
  def cache(draft: true)
    @target=Target.new
    @draft=Draft.new if draft
    @cache=Citron::PromptCache.new(nil,nil,26_000,sessions:1,ram_mib:8192,storage: :ram)
    @cache.instance_variable_set(:@target,@target)
    @cache.instance_variable_set(:@drafter,@draft) if draft
    @cache.define_singleton_method(:bind) { |*| }
    @cache
  end
  def gen(ids,limit,**options,&emit)
    @cache.generate(ids,limit,sampling:Citron::Sampling.new(temperature:0),seed:1,reuse:true,**options,&emit)
  end
  def def_timings(*n)
    Object.new.tap do |x|
      x.define_singleton_method(:start_prompt) { |*| }
      x.define_singleton_method(:advance_prompt) { |*| raise Cancelled if n.include?(:advance) }
      x.define_singleton_method(:finish_prompt) { raise Cancelled if n.include?(:finish) }
    end
  end
  def stream(generate)
    r=Response.new
    Citron::Server.allocate.send(:stream_response,r,{},false,false,nil,generate)
    r.body
  end
  def test_socket_write_broken_pipe_and_windows_aborted_connection
    [Errno::EPIPE,Errno::ECONNRESET,Errno::ECONNABORTED,IOError].each do |klass|
      caught=false
      run=stream(->(&emit) { emit.call(:content,'x') })
      s=Object.new
      s.define_singleton_method(:write) { |_| caught=true; raise klass }
      run.call(s)
      assert caught
    end
  end
  def test_inference_io_error_is_not_socket_cancellation
    body=StringIO.new
    _,stderr=capture_io { stream(-> { raise IOError,'spill failed' }).call(body) }
    assert_includes stderr,'spill failed'
    assert_includes body.string,'Inference failed'
    assert_includes body.string,'[DONE]'
  end
  def test_cancellation_between_target_and_draft_uses_last_valid_checkpoint
    cache
    gen([1,2,3],0)
    assert_equal 2,@draft.position
    assert_raises(Cancelled) do
      gen([1,2,*([7]*4096)],0,progress:->(pos,cached) { raise Cancelled if pos>cached })
    end
    assert_same @target,@cache.instance_variable_get(:@target)
    assert_equal [1,2],@target.tokens
    assert_equal 2,@draft.position
    gen([1,2,8,9],0)
    assert_equal([1,2,8],@target.tokens)
    assert_equal 3,@draft.position
  end
  def test_timing_callback_disconnect_rewinds_first_incomplete_batch
    cache
    assert_raises(Cancelled) { gen([1,2,3],0,timings:def_timings(:advance)) }
    assert_same @target,@cache.instance_variable_get(:@target)
    assert_equal 0,@target.position
    assert_nil @draft.position
  end
  def test_last_prompt_callback_runs_after_draft_injection
    cache
    assert_raises(Cancelled) { gen([1,2,3],2,timings:def_timings(:finish)) }
    assert_equal 3,@target.position
    assert_equal 3,@draft.position
    assert_same @draft,@cache.instance_variable_get(:@drafter)
  end
  def test_recovery_failure_releases_graph_and_reports_failure
    cache
    @draft.fail_flush=true
    e=assert_raises(IOError) { gen([1,2,3],2,timings:def_timings(:finish)) }
    assert_equal 'GPU injection failed',e.message
    assert_nil @cache.instance_variable_get(:@target)
  end
  def test_non_stream_spill_error_releases_graph
    cache
    assert_raises(IOError) { gen([1,2,3],0,progress:->(*) { raise IOError,'spill failure' }) }
    assert_nil @cache.instance_variable_get(:@target)
  end
  def test_undrafted_prefill_retains_coherent_target
    cache(draft:false)
    assert_raises(Cancelled) { gen([1,2,3],0,progress:->(p,c) { raise Cancelled if p>c }) }
    assert_equal [1,2],@target.tokens
    assert_same @target,@cache.instance_variable_get(:@target)
  end
  def teardown
    @cache&.close
  end
end
