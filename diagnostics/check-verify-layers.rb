# Compare every layer's block input between a width-2 verification row and the scalar row.
ENV['CITRON_TAP_ALL'] = '1'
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
batch_layers = nil
step_layers = nil
Citron::Qwen4Verifier.open(model, capacity, batch:batch) do |v|
  v.prefill(ids)
  v.verify(suffix.first(2))
  batch_layers = v.layer_dump
  v.commit(0)
  v.step(suffix[0])
  step_layers = v.layer_dump
end
abort 'no layers dumped' if batch_layers.empty? || step_layers.empty?
puts "#{batch_layers.size} layers, #{batch_layers.values.uniq.size} distinct buffers"
first = nil
batch_layers.keys.sort.each do |layer|
  a = batch_layers[layer].unpack('e*')
  b = step_layers[layer].unpack('e*')
  diff = a.zip(b).map { |x,y| (x-y).abs }
  max = diff.max
  puts format('layer %2d max %.8f mean %.10f', layer, max, diff.sum/diff.size)
  first ||= layer if max > 0
end
puts "first differing layer #{first}"
