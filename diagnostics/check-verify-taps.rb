# Find the first tapped target layer where a width-2 verification row differs from the scalar decode row.
require_relative '../lib/citron/qwen4_verifier'
require_relative '../lib/citron/draft_graph'
model_path, prompt_path, draft_path = ARGV
model = Citron::GGUF.new(model_path)
taps = (ENV['TAPS'] ? ENV['TAPS'].split(',').map(&:to_i) : Citron::DraftGraph.new(draft_path, 8, target:model).taps)
puts "taps #{taps.inspect}"
vocab = Citron::Vocab.open(model_path)
begin
  ids = Citron::Vocab.tokens(vocab, File.binread(prompt_path))
  suffix = Citron::Vocab.tokens(vocab, 'The next sentence continues the story with more words about water and light. ' * 3)
ensure
  Citron::Vocab.close(vocab)
end
capacity = 4096
batch = Citron::Qwen4.prefill_batch(ids.size+64, model:model, capacity:capacity, verifier:true)
Report = Struct.new(:bytes)
Citron::Qwen4Verifier.open(model, capacity, batch:batch, taps:taps) do |v|
  v.prefill(ids)
  rows = v.verify(suffix.first(2))
  rows[0] # keep the row for the comparison below
  batch_features = v.features(1)
  v.commit(0)
  v.step(suffix[0])
  step_features = v.features(1)
  taps.each_with_index do |layer,i|
    a = batch_features.byteslice(i*8192, 8192)
    b = step_features.byteslice(i*8192, 8192)
    pa = a.unpack('e*')
    pb = b.unpack('e*')
    diff = pa.zip(pb).map { |x,y| (x-y).abs }
    puts format('tap layer %2d: max %.6f mean %.8f%s', layer, diff.max, diff.sum/diff.size, a==b ? ' (equal)' : '')
  end
end
