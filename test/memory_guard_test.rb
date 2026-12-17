require 'minitest/autorun'
require 'json'
require 'stringio'
require_relative '../lib/citron/server'

class MemoryGuardTest < Minitest::Test
  Response = Struct.new(:status,:body) do
    def []=(k,v); (@headers ||= {})[k]=v; end
    def [](k); (@headers ||= {})[k]; end
  end
  Request = Struct.new(:path,:request_method,:body) do
    def [](k); k=='content-type' ? 'application/json' : nil; end
  end
  def setup
    @server=Citron::Server.allocate
    @lock=Mutex.new
    @cache=Citron::Server::ServingCache.allocate
    @parked=[Citron::PromptCache::Parked.new('keep',[],nil,nil,nil,{},1024),Citron::PromptCache::Parked.new('old',[],nil,nil,nil,{},2048)]
    @active=Object.new
    @checkpoints={1024=>Object.new}
    @cache.instance_variable_set(:@parked,@parked)
    @cache.instance_variable_set(:@target,@active)
    @cache.instance_variable_set(:@checkpoints,@checkpoints)
    @cache.instance_variable_set(:@store,'untouched.sessions')
    @server.instance_variable_set(:@cache,@cache)
    @server.instance_variable_set(:@slot,@lock)
    @server.instance_variable_set(:@memory_floor,2048<<20)
  end
  def memory(*items)
    values=items.dup
    @server.define_singleton_method(:available_host_memory){ values.length>1 ? values.shift : values.first }
  end
  def test_normal_headroom_leaves_everything
    memory(4<<30)
    assert @server.send(:memory_preflight,'keep')
    assert_equal %w[keep old],@parked.map(&:key)
  end
  def test_reclaims_oldest_unprotected_only
    memory(1<<30,1<<30,3<<30)
    assert @server.send(:memory_preflight,'keep')
    assert_equal ['keep'],@parked.map(&:key)
    assert_same @active,@cache.instance_variable_get(:@target)
    assert_same @checkpoints,@cache.instance_variable_get(:@checkpoints)
    assert_equal 'untouched.sessions',@cache.instance_variable_get(:@store)
  end
  def test_locked_slot_is_not_touched
    memory(1<<30)
    @lock.synchronize { refute @server.send(:memory_preflight,'keep') }
    assert_equal 2,@parked.length
  end
  def test_stream_and_nonstream_produce_real_503_before_tokenization
    memory(1<<30)
    [true,false].each do |stream|
      req=Request.new('/v1/chat/completions','POST',JSON.generate({stream:stream,prompt_cache_key:'keep',messages:[{role:'user',content:'Fixture'}]}))
      res=Response.new(200,nil)
      @server.handle(req,res)
      assert_equal 503,res.status
      assert_equal 'application/json',res['Content-Type']
      assert_equal '2',res['Retry-After']
      assert_equal 'memory_guard',JSON.parse(res.body).dig('error','code')
    end
    assert_equal ['keep'],@parked.map(&:key)
  end
  def test_pressure_after_headers_has_sse_error_without_token_output
    res=Response.new(200,nil)
    res.define_singleton_method(:chunked=){ |_| }
    generate=->{raise Citron::Server::MemoryPressure,'RAM low'}
    @server.send(:stream_response,res,{},false,false,nil,generate)
    io=StringIO.new
    res.body.call(io)
    assert_includes io.string,'"code":"memory_guard"'
    assert_includes io.string,'[DONE]'
  end
  def test_unknown_probe_does_not_evict
    memory(nil)
    assert @server.send(:memory_preflight,'keep')
    assert_equal 2,@parked.length
  end
end

