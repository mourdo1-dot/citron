# Check whether a later verification row changes row 0 (a cross-row leak).
require_relative '../lib/citron/qwen4_verifier'
model_path, prompt_path = ARGV
model = Citron::GGUF.new(model_path)
vocab = Citron::Vocab.open(model_path)
begin
  ids = Citron::Vocab.tokens(vocab, File.binread(prompt_path))
  suffix = Citron::Vocab.tokens(vocab, 'The next sentence continues the story with more words about water and light. ' * 3)
ensure
  Citron::Vocab.close(vocab)
end
capacity = 4096
batch = Citron::Qwen4.prefill_batch(ids.size+64, model:model, capacity:capacity, verifier:true)
pairs = ->(row) { row.unpack('L<e'*(row.bytesize/8)).each_slice(2).to_a }
t0, t1, t2 = suffix[0], suffix[1], suffix[2]
results = {}
Citron::Qwen4Verifier.open(model, capacity, batch:batch) do |v|
  v.prefill(ids)
  results[:step] = pairs.(v.step(t0))
  [[:pair, [t0,t1]], [:same, [t0,t0]], [:triple, [t0,t1,t2]]].each do |name,tokens|
    rows = v.verify(tokens)
    results[name] = pairs.(rows[0])
    v.commit(0)
  end
end
base = results[:step].to_h
results.each do |name,row|
  diff = row.map { |id,l| (l-base[id]).abs if base.key?(id) }.compact
  puts format('%-7s top2 %s  max |dstep| %.6f  exact %s', name, row.first(2).map(&:first).inspect, diff.max || 0, row==results[:step])
end
