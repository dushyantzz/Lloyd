"""Tests for outlier-channel splitting (Section 4.3)."""

import numpy as np
import pytest

from turboquant import (
    OutlierSplitQuantizer,
    TurboQuantMSE,
    TurboQuantProd,
    make_split_quantizer,
    select_outlier_channels,
)


def _make_paper_example_split():
    # The paper's own example: 128 channels, 32 outliers at 3-bit +
    # 96 regular at 2-bit -> effective (32*3 + 96*2)/128 = 2.5.
    return OutlierSplitQuantizer(
        outlier_channels=np.arange(32),
        outlier_quantizer=TurboQuantMSE(32, 3, seed=0),
        regular_quantizer=TurboQuantMSE(96, 2, seed=0),
    )


def test_paper_example_effective_bit_width():
    # The spec/paper quotes a "2.5-bit" 128-channel example.  NOTE: the
    # combination as literally stated in the spec, 32 channels at 3-bit +
    # 96 channels at 2-bit, arithmetically yields
    #   (32*3 + 96*2)/128 = 288/128 = 2.25,
    # *not* 2.5 (the spec's own rendering of the paper example contains an
    # arithmetic slip).  A true 2.5-bit configuration over 128 channels is
    # e.g. 64 channels at 3-bit + 64 at 2-bit (or 32 at 4-bit + 96 at
    # 2-bit).  We test the arithmetic for exactly what it is, in both forms.
    literal = OutlierSplitQuantizer(
        outlier_channels=np.arange(32),
        outlier_quantizer=TurboQuantMSE(32, 3, seed=0),
        regular_quantizer=TurboQuantMSE(96, 2, seed=0),
    )
    assert literal.dim == 128
    assert literal.effective_bit_width == pytest.approx(2.25)  # 288/128

    true_two_half = OutlierSplitQuantizer(
        outlier_channels=np.arange(64),
        outlier_quantizer=TurboQuantMSE(64, 3, seed=0),
        regular_quantizer=TurboQuantMSE(64, 2, seed=0),
    )
    assert true_two_half.effective_bit_width == pytest.approx(2.5)  # 320/128
    assert len(literal.regular_channels) == 96
    assert not np.intersect1d(
        literal.outlier_channels, literal.regular_channels
    ).size


def test_generalized_effective_bit_width():
    # (16*4 + 112*2)/128 = 2.25 with configurable channel counts/bits.
    sq = OutlierSplitQuantizer(
        outlier_channels=np.arange(16),
        outlier_quantizer=TurboQuantMSE(16, 4, seed=0),
        regular_quantizer=TurboQuantMSE(112, 2, seed=0),
    )
    assert sq.effective_bit_width == pytest.approx(2.25)


def test_select_outlier_channels_finds_planted_magnitude_outliers():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((500, 64))
    planted = [3, 17, 50]
    data[:, planted] *= 100.0
    assert set(select_outlier_channels(data, 3)) == set(planted)
    assert set(select_outlier_channels(data, 3, method="variance")) == set(planted)


def test_select_outlier_channels_is_sorted_and_validated():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((100, 8))
    sel = select_outlier_channels(data, 3)
    assert np.all(np.diff(sel) > 0)
    with pytest.raises(ValueError):
        select_outlier_channels(data, 9)
    with pytest.raises(ValueError):
        select_outlier_channels(data, 2, method="bogus")


def test_split_roundtrip_shapes_single_and_batch():
    sq = _make_paper_example_split()
    rng = np.random.default_rng(2)
    x = rng.standard_normal(128)
    xhat = sq.dequantize(sq.quantize(x))
    assert xhat.shape == (128,)
    X = rng.standard_normal((40, 128))
    Xhat = sq.dequantize(sq.quantize(X))
    assert Xhat.shape == (40, 128)
    assert np.all(np.isfinite(Xhat))


def test_split_beats_uniform_low_bit_on_outlier_data():
    # On data with planted high-magnitude channels, spending the extra bit
    # on exactly those channels must beat quantizing everything uniformly
    # at the low bit-width.
    d, n = 128, 500
    rng = np.random.default_rng(3)
    X = rng.standard_normal((n, d))
    X[:, :32] *= 100.0
    split = _make_paper_example_split()
    plain = TurboQuantMSE(d, 2, seed=7)
    err_split = np.mean(np.sum((X - split.dequantize(split.quantize(X))) ** 2, axis=1))
    err_plain = np.mean(np.sum((X - plain.dequantize(plain.quantize(X))) ** 2, axis=1))
    assert err_split < err_plain


def test_factory_with_prod_quantizers():
    rng = np.random.default_rng(4)
    data = rng.standard_normal((200, 64))
    data[:, [5, 40]] *= 50.0
    sq = make_split_quantizer(
        data,
        outlier_bit_width=3,
        regular_bit_width=1,
        num_outliers=2,
        quantizer_cls=TurboQuantProd,
    )
    assert isinstance(sq._out_q, TurboQuantProd)
    assert isinstance(sq._reg_q, TurboQuantProd)
    assert set(sq.outlier_channels) == {5, 40}
    assert sq.effective_bit_width == pytest.approx((2 * 3 + 62 * 1) / 64)
    Xhat = sq.dequantize(sq.quantize(data))
    assert Xhat.shape == data.shape


def test_factory_requires_channels_or_count():
    with pytest.raises(ValueError):
        make_split_quantizer(np.zeros((4, 8)), 3, 2)


def test_constructor_validates_dims():
    with pytest.raises(ValueError):
        OutlierSplitQuantizer(
            outlier_channels=np.arange(4),
            outlier_quantizer=TurboQuantMSE(5, 3, seed=0),  # != 4 channels
            regular_quantizer=TurboQuantMSE(4, 2, seed=0),
        )
    with pytest.raises(ValueError):
        OutlierSplitQuantizer(
            outlier_channels=np.array([0, 0, 1]),  # duplicates
            outlier_quantizer=TurboQuantMSE(3, 3, seed=0),
            regular_quantizer=TurboQuantMSE(1, 2, seed=0),
        )
