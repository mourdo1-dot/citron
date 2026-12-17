# Compare the first row of each verification width with the scalar decode row in one process.
require_relative '../lib/citron/qwen4_verifier'
path, prompt = ARGV
model = Citron::GGUF.new(path)
vocab = Citron::Vocab.open(path)
begin
  ids = Citron::Vocab.tokens(vocab, File.binread(prompt))
  suffix = Citron::Vocab.tokens(vocab, 'The next sentence continues the story with more words about water and light. ' * 3)
ensure
  Citron::Vocab.close(vocab)
end
capacity = 4096
batch = Citron::Qwen4.prefill_batch(ids.size+64, model:model, capacity:capacity, verifier:true)
pairs = ->(row) { row.unpack('L<e'*(row.bytesize/8)).each_slice(2).to_a }
rows = {}
Citron::Qwen4Verifier.open(model, capacity, batch:batch, device_features: true) do |v|
  v.prefill(ids)
  (2..8).each do |width|
    result = v.verify(suffix.first(width))
    rows[width] = pairs.(result[0])
    v.commit(0)
  end
  rows[1] = pairs.(v.step(suffix[0]))
end
rows.sort.each do |width,row|
  puts format('width %d top3 ids %s  logits %s', width,
              row.first(3).map(&:first).inspect,
              row.first(3).map { |_,l| format('%.4f',l) }.join(' '))
end
base = rows[1].to_h
rows.sort.each do |width,row|
  next if width == 1
  common = row.map(&:first) & base.keys
  diff = common.map { |id| (row.to_h[id]-base[id]).abs }
  puts format('width %d vs step: common %d, max %.6f, mean %.6f', width, common.size, diff.max, diff.sum/diff.size)
end
