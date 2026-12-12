"""Expected PE along chords from a lookup table (response.optics), float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.response import optics as O

HALF = (9.64, 25.42)                       # table scintillator half thickness, half width [mm]
STRIP = (9.9, 25.67, 1500.0)               # strip half thickness, width, length: one coating (0.26, 0.25) more
KW = dict(dedx=lambda p: np.full(np.shape(p), 0.2), coating=(0.26, 0.25), pe_per_arrival=0.5)
DTYPES = [np.float32, np.float64]
FULL = 10.0 * 0.2 * 19.8 * 0.5 * 0.02     # PE per end of the reference chord (test_expected_pe_uniform_table)


def _rt(dtype):
    return 1e-5 if dtype == np.float32 else 1e-12


def _table(dstat=None, half_length=1500.0, fold_x=True, fold_y=False):
    ex = np.linspace(0.0 if fold_x else -HALF[0], HALF[0], 3)
    ey = np.linspace(0.0 if fold_y else -HALF[1], HALF[1], 5)
    ez = np.linspace(-half_length, half_length, 7)
    prob = np.full((len(ex) - 1, len(ey) - 1, len(ez) - 1), 0.01)
    return O.TableModel("t", prob, ex, ey, ez, (HALF[0], HALF[1], half_length), 4000.0, 0, fold_x, fold_y,
                        dstat=dstat)


def _chord(n=3):
    a = np.tile([-STRIP[0], 0.0, 0.0], (n, 1))
    b = np.tile([STRIP[0], 0.0, 0.0], (n, 1))
    return a, b, np.tile(STRIP, (n, 1)), np.full(n, 1000.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_pe_uniform_table(dtype):
    a, b, hl, p = _chord()
    pe = O.expected_pe(a, b, hl, p, _table(), 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype, **KW)
    # 10 photons/MeV x 0.2 MeV/mm x 19.8 mm, capture factor 1 (same fibre, core perimeter = table perimeter),
    # x 0.5 PE per arrival x (2 fibres x 0.01) averaged over the chord's points
    assert pe.dtype == dtype and pe.shape == (3, 2)
    np.testing.assert_allclose(pe, FULL, rtol=_rt(dtype))
    one = O.expected_pe(a, b, hl, p, _table(), 10.0, 1.4, 1.4, (0,), O.OpticsConfig(), dtype, **KW)
    assert (one[:, 1] == 0).all() and np.array_equal(one[:, 0], pe[:, 0])          # unread side: 0
    cfg = O.OpticsConfig(alpha_d=2.0, photon_yield_scale=0.5, pe_scale=3.0, aging=0.8)
    np.testing.assert_allclose(O.expected_pe(a, b, hl, p, _table(), 10.0, 2.8, 1.4, (0, 1), cfg, dtype, **KW),
                               pe * 4.0 * 0.5 * 3.0 * 0.8, rtol=_rt(dtype))
    empty = O.expected_pe(a[:0], b[:0], hl[:0], p[:0], _table(), 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype,
                          times="mean", **KW)
    assert all(x.shape == (0, 2) for x in empty)


def test_bins_and_attenuation_beyond_the_table():
    t = _table(half_length=1000.0)
    x, y, d = np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([500.0, 2700.0])
    flat, ok, extra = t.bins(x, y, d)
    zlast = 0.5 * (t.ez[-2] + t.ez[-1])
    assert ok.all() and extra[0] == 0.0 and extra[1] == pytest.approx(2700.0 - 1000.0 - zlast)
    np.testing.assert_allclose(t.prob_at(x, y, d), [0.01, 0.01 * np.exp(-extra[1] / 4000.0)])
    assert t.bins(x, y, d) is t.bins(x, y, d)                                       # cached for the same arrays
    assert not t.bins(np.array([20.0]), y[:1], d[:1])[1][0]                         # outside the grid
    np.testing.assert_allclose(t.delay_at(x, y, d), d * t.inv_v)                    # no dstat: propagation only


def test_delay_stats():
    delays = np.array([[0, 2, 2, 0], [0, 0, 0, 0], [1, 0, 0, 1]], float)
    s = O.delay_stats(delays, chunk=2)
    np.testing.assert_allclose(s["mean"], [1.5, 0.0, 1.5])
    np.testing.assert_allclose(s["m2"], [2.5, 0.0, 4.5])
    np.testing.assert_allclose(s["q10"], [1.2, 0.0, 0.2])
    np.testing.assert_allclose(s["q50"], [2.0, 0.0, 1.0])
    emis = np.array([[0, 1], [1, 0], [0, 2]], float)                                # one emission in bin 0
    s2 = O.delay_stats(delays, emis, tau=2.0)
    assert s2["mean"][0] == pytest.approx(3.5) and s2["q10"][0] == pytest.approx(3.2)
    assert s2["m2"][0] == pytest.approx(0.25 + 4.0 + 3.5 ** 2)                       # variance + E[n] tau^2 + mean^2
    with pytest.raises(ValueError):
        O.delay_stats(delays, None, tau=2.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_arrival_moments_constant_delay(dtype):
    mu, sig2 = 7.0, 4.0
    shape = (2, 4, 6)
    dstat = {"mean": np.full(shape, mu), "m2": np.full(shape, mu * mu + sig2), "q10": np.full(shape, mu - 1.0),
             "q50": np.full(shape, mu)}
    a, b, hl, p = _chord()
    pe, t, v = O.expected_pe(a, b, hl, p, _table(dstat), 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype,
                             times="mean", **KW)
    tof = 19.8 * (np.arange(O.N_SAMPLES) + 0.5) / O.N_SAMPLES / O.C_MM_NS
    np.testing.assert_allclose(t, mu + tof.mean(), rtol=_rt(dtype))
    np.testing.assert_allclose(v, sig2 + tof.var(), rtol=1e-5)
    _, t10, v10 = O.expected_pe(a, b, hl, p, _table(dstat), 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype,
                                times="q10", **KW)
    np.testing.assert_allclose(t10, mu - 1.0 + tof.mean(), rtol=_rt(dtype))
    np.testing.assert_allclose(v10, v, rtol=1e-5)                                  # spread about the mixture mean


@pytest.mark.parametrize("dtype", DTYPES)
def test_native_rectangle_and_triangle(dtype):
    a, b, hl, p = _chord()
    kw = dict(dedx=KW["dedx"], pe_per_arrival=0.5, d_table=1.4)
    pe = O.expected_pe_native(a, b, hl, p, _table(), 10.0, 1.4, (0, 1), np.zeros(3, int), O.OpticsConfig(), dtype,
                              **kw)
    np.testing.assert_allclose(pe, FULL, rtol=_rt(dtype))
    cfg = O.OpticsConfig(alpha_d=2.0, native_model_scale=0.5)
    np.testing.assert_allclose(O.expected_pe_native(a, b, hl, p, _table(), 10.0, 2.8, (0, 1), np.zeros(3, int),
                                                    cfg, dtype, **kw), pe * 0.25 * 0.5, rtol=_rt(dtype))
    tri = _table(fold_x=False, fold_y=True)
    up = O.expected_pe_native(a, b, hl, p, tri, 10.0, 1.4, (0, 1), np.ones(3, int), O.OpticsConfig(), dtype, **kw)
    assert up.dtype == dtype and (up > 0).all() and (up < pe).all()                # one fibre, part of the chord
    prof = O.light_yield_profile_native(STRIP, tri, 10.0, 1.4, (0, 1), True, O.OpticsConfig(), npos=5, dtype=dtype,
                                        **kw)
    assert prof.shape == (5,) and (prof > 0).all()


def test_check_native_table_and_capture_factor():
    assert O.check_native_table(_table(), np.array(STRIP), False) == pytest.approx(0.26)
    with pytest.raises(ValueError):
        O.check_native_table(_table(), np.array([12.0, 25.67, 1500.0]), False)     # not the strip's cross-section
    with pytest.raises(ValueError):
        O.check_native_table(_table(), np.array(STRIP), True)                      # rectangular table, triangle
    with pytest.raises(ValueError):
        O.capture_factor(0.4, 51.34, 1.4, 1.4, _table(), O.OpticsConfig(), (0.26, 0.25))
    with pytest.raises(ValueError):
        O.OpticsConfig(table_mode="other")


@pytest.mark.parametrize("dtype", DTYPES)
def test_light_yield_profile(dtype):
    prof = O.light_yield_profile(STRIP, _table(), 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), npos=7, dtype=dtype,
                                 **KW)
    assert prof.shape == (7,) and prof.dtype == dtype
    np.testing.assert_allclose(prof, FULL, rtol=_rt(dtype))      # the better end is always inside the table's length


@pytest.mark.parametrize("dtype", DTYPES)
def test_scaled_cross_section(dtype):
    # strip core 24 x 60 mm (one coating more: 24.52 x 60.50) read from the 19.28 x 50.84 mm table: y maps by 25.42 / 30,
    # x by 9.64 / 12; a y-dependent table tells the two axes apart (the chord at y = 10 reads bins 2 and 1)
    t = _table()
    t.prob[:] = np.array([0.01, 0.02, 0.05, 0.01])[None, :, None]
    hl = np.tile([12.26, 30.25, 1500.0], (2, 1))
    a = np.tile([-12.26, 10.0, 0.0], (2, 1))
    b = np.tile([12.26, 10.0, 0.0], (2, 1))
    p = np.full(2, 1000.0)
    cap = 4.0 * (HALF[0] + HALF[1]) / (4.0 * (12.0 + 30.0))           # P_table / P_core
    for ag in (1.0, 2.0):
        pe = O.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(alpha_g=ag), dtype, **KW)
        np.testing.assert_allclose(pe, 10.0 * 0.2 * 24.52 * 0.5 * (0.05 + 0.02) * cap ** ag, rtol=_rt(dtype))
    np.testing.assert_allclose(O.capture_factor(24.52, 60.5, 1.4, 1.4, t, O.OpticsConfig(), KW["coating"]), cap)


def test_delay_beyond_the_table():
    shape = (2, 4, 6)
    dstat = {"mean": np.full(shape, 7.0), "m2": np.full(shape, 53.0), "q10": np.full(shape, 6.0),
             "q50": np.full(shape, 7.0)}
    t = _table(dstat, half_length=1000.0)
    x, y, d = np.zeros(2), np.ones(2), np.array([500.0, 2700.0])
    s = t.bins(x, y, d)[2] * t.inv_v                                   # extra propagation [ns]
    assert s[0] == 0.0 and s[1] > 0.0
    np.testing.assert_allclose(t.delay_at(x, y, d, "mean"), 7.0 + s)
    np.testing.assert_allclose(t.delay_at(x, y, d, "q10"), 6.0 + s)
    np.testing.assert_allclose(t.delay_at(x, y, d, "m2"), 53.0 + 2 * 7.0 * s + s * s)


def test_native_coating_gives_no_light():
    a, b, hl, p = _chord()
    a[:, 1] = b[:, 1] = 25.5                                           # in the 0.25 mm coating along the width
    pe = O.expected_pe_native(a, b, hl, p, _table(), 10.0, 1.4, (0, 1), np.zeros(3, int), O.OpticsConfig(),
                              np.float64, dedx=KW["dedx"], pe_per_arrival=0.5, d_table=1.4)
    assert (pe == 0).all()
