require 'minitest/autorun'
require_relative '../lib/citron/dflash2'

class StockCopyLookupTest < Minitest::Test
  def test_strong_copy_uses_stock_seven_proposals
    source = (100..250).to_a
    look = Citron::DFlash2::StockCopyLookup.new(source + [999] + source.first(18)) { false }
    assert_equal source[18,7], look.stock_draft
  end

  def test_short_match_and_unprotected_tail_never_shortcut
    source = (100..250).to_a
    look = Citron::DFlash2::StockCopyLookup.new(source + [999] + source.first(17)) { false }
    assert_nil look.stock_draft
    near_end = Citron::DFlash2::StockCopyLookup.new(source + [999] + source.last(50).first(18)) { false }
    assert_nil near_end.stock_draft
  end

  def test_control_token_and_uncertain_logits_are_rejected
    source = (100..250).to_a
    look = Citron::DFlash2::StockCopyLookup.new(source + [999] + source.first(18)) { |id| id == 120 }
    assert_nil look.stock_draft
    assert Citron::DFlash2.confidently_argmax?([10,8.0,12,4.0].pack('L<eL<e'),10,2.5)
    refute Citron::DFlash2.confidently_argmax?([10,8.0,12,7.99].pack('L<eL<e'),10,2.5)
    refute Citron::DFlash2.confidently_argmax?([10,8.0,12,Float::NAN].pack('L<eL<e'),10,2.5)
  end
end
