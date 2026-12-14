"""JAX optics twin (response.optics_jax) against the NumPy reference (response.optics), float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from scintfibrefastsim.response import optics as O                       # noqa: E402
from scintfibrefastsim.response import optics_jax as OJ                  # noqa: E402

HALF = (9.64, 25.42)
COAT = (0.26, 0.25)
KW = dict(dedx=lambda p: 0.18 + 0.02 * np.log(np.asarray(p, float) / 100.0), coating=COAT, pe_per_arrival=0.5)
NKW = dict(dedx=KW["dedx"], pe_per_arrival=0.5, d_table=1.4)
DTYPES = [np.float32, np.float64]


def _tol(dtype):
    # rounding: a fused multiply-add on the device can move a value by an ulp (rarely a point across a bin edge)
    return dict(rtol=2e-5, atol=1e-6) if dtype == np.float32 else dict(rtol=1e-11, atol=1e-12)


def _table(rng, half_length=1500.0, nz=9, fold_x=True, fold_y=False, half=HALF, dstat=True, name="t"):
    ex = np.linspace(0.0 if fold_x else -half[0], half[0], 4)
    ey = np.linspace(0.0 if fold_y else -half[1], half[1], 6)
    ez = np.linspace(-half_length, half_length, nz)
    shape = (len(ex) - 1, len(ey) - 1, len(ez) - 1)
    prob = rng.uniform(0.002, 0.02, shape)
    ds = None
    if dstat:
        mean = rng.uniform(5.0, 12.0, shape)
        ds = {"mean": mean, "m2": mean ** 2 + rng.uniform(1.0, 9.0, shape), "q10": mean - rng.uniform(1.0, 3.0, shape),
              "q50": mean - rng.uniform(0.0, 1.0, shape)}
    return O.TableModel(name, prob, ex, ey, ez, (half[0], half[1], half_length), 4000.0, 0, fold_x, fold_y,
                        inv_v=1.0 / 160.0, dstat=ds)


def _chords(rng, n, strip):
    """Chords through (and partly outside) a strip of half lengths ``strip``: in and out points on its faces."""
    hl = np.tile(strip, (n, 1))
    a = rng.uniform(-1.05, 1.05, (n, 3)) * hl
    b = rng.uniform(-1.05, 1.05, (n, 3)) * hl
    a[:, 0], b[:, 0] = -strip[0], strip[0]
    return a, b, hl, rng.uniform(200.0, 5000.0, n)


def _close(got, want, dtype):
    if isinstance(want, tuple):
        assert len(got) == len(want)
        for g, w in zip(got, want):
            _close(g, w, dtype)
        return
    assert got.shape == want.shape and got.dtype == want.dtype
    np.testing.assert_allclose(got, want, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("times", [None, "mean", "q10"])
def test_scaled_matches_reference(dtype, times):
    rng = np.random.default_rng(1)
    strip = (12.26, 30.25, 2000.0)                     # longer than the table: attenuation beyond it
    t = _table(rng)
    a, b, hl, p = _chords(rng, 300, strip)
    for sides in ((0, 1), (0,), (1,)):
        for cfg in (O.OpticsConfig(), O.OpticsConfig(alpha_d=2.0, alpha_g=1.5, photon_yield_scale=0.8, aging=0.9)):
            for n in (8, 1, 3):
                want = O.expected_pe(a, b, hl, p, t, 10.0, 1.8, 1.4, sides, cfg, dtype, times=times, n_samples=n,
                                     **KW)
                got = OJ.expected_pe(a, b, hl, p, t, 10.0, 1.8, 1.4, sides, cfg, dtype, times=times, n_samples=n,
                                     **KW)
                _close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("times", [None, "mean", "q50"])
def test_native_matches_reference(dtype, times):
    rng = np.random.default_rng(2)
    strip = (HALF[0] + 0.26, HALF[1] + 0.26, 1200.0)
    rect = _table(rng, half_length=1200.0)
    a, b, hl, p = _chords(rng, 300, strip)
    cfg = O.OpticsConfig(alpha_d=1.7, native_model_scale=0.86)
    want = O.expected_pe_native(a, b, hl, p, rect, 10.0, 1.8, (0, 1), np.zeros(300, int), cfg, dtype, times=times,
                                **NKW)
    _close(OJ.expected_pe_native(a, b, hl, p, rect, 10.0, 1.8, (0, 1), np.zeros(300, int), cfg, dtype, times=times,
                                 **NKW), want, dtype)
    th = (10.0, 20.0)                                  # triangular prism table: thickness 20, base 40 (half 10 x 20)
    tri = _table(rng, half_length=1200.0, fold_x=False, fold_y=True, half=th)
    tri.ex = np.linspace(-20.0 / 3, 2 * 20.0 / 3 - 0.26, 4)       # x from the centroid towards the apex
    strip_t = (th[0] + 0.26, th[1] + 0.26, 1200.0)
    a, b, hl, p = _chords(rng, 300, strip_t)
    for o in (1, -1):
        orient = np.full(300, o)
        want = O.expected_pe_native(a, b, hl, p, tri, 10.0, 1.8, (0, 1), orient, cfg, dtype, times=times, **NKW)
        _close(OJ.expected_pe_native(a, b, hl, p, tri, 10.0, 1.8, (0, 1), orient, cfg, dtype, times=times, **NKW),
               want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_one_call_over_several_tables_and_modes(dtype):
    """concat_rows of different tables (different z grids, one without delay statistics), modes and strips in one
    light call give each part's own reference values, in order."""
    rng = np.random.default_rng(3)
    t1 = _table(rng, half_length=1000.0, nz=5, name="short")
    t2 = _table(rng, half_length=3000.0, nz=13, name="long", dstat=False)
    t3 = _table(rng, half_length=1200.0, name="native")
    dt = OJ.DeviceTables([t1, t2, t3])
    s1, s3 = (12.26, 30.25, 1100.0), (HALF[0] + 0.26, HALF[1] + 0.26, 1200.0)
    c1, c2, c3 = _chords(rng, 120, s1), _chords(rng, 0, s1), _chords(rng, 90, s1)
    c4 = _chords(rng, 70, s3)
    parts, want = [], []
    for c, t, sides in ((c1, t1, (0, 1)), (c2, t1, (0,)), (c3, t2, (1,))):
        parts.append(OJ.scaled_rows(dt, *c[:4], t, 10.0, 1.4, 1.4, sides, O.OpticsConfig(), dtype, **KW))
        want.append(O.expected_pe(*c[:4], t, 10.0, 1.4, 1.4, sides, O.OpticsConfig(), dtype, times="mean", **KW))
    parts.append(OJ.native_rows(dt, *c4[:4], t3, 10.0, 1.4, (0, 1), np.zeros(70, int), O.OpticsConfig(), dtype,
                                **NKW))
    want.append(O.expected_pe_native(*c4[:4], t3, 10.0, 1.4, (0, 1), np.zeros(70, int), O.OpticsConfig(), dtype,
                                     times="mean", **NKW))
    got = OJ.light(dt, OJ.concat_rows(parts), times="mean", dtype=dtype)
    want = tuple(np.concatenate([w[i] for w in want]).astype(dtype) for i in range(3))
    _close(got, want, dtype)
    with pytest.raises(ValueError):
        dt.index(_table(rng))                         # a table that is not stacked


@pytest.mark.parametrize("dtype", DTYPES)
def test_given_photon_numbers_per_deposit(dtype):
    """nphot rows (a per-deposit caller: photons from the deposited energy, one point per row) are the reference
    with the same photon number: the reference's photon number scales linearly."""
    rng = np.random.default_rng(4)
    t = _table(rng)
    strip = (12.26, 30.25, 1500.0)
    a, b, hl, p = _chords(rng, 200, strip)
    ref_n = (10.0 * KW["dedx"](p) * np.linalg.norm(np.asarray(b, dtype) - np.asarray(a, dtype), axis=1)
             ).astype(dtype)
    dt = OJ.DeviceTables([t])
    rows = OJ.scaled_rows(dt, a, b, hl, None, t, 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype, nphot=ref_n, **KW)
    for n in (1, 8):
        want = O.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), O.OpticsConfig(), dtype, times="q10",
                             n_samples=n, **KW)
        _close(OJ.light(dt, rows, n, "q10", dtype), want, dtype)
    with pytest.raises(ValueError):
        OJ.concat_rows([rows, OJ.scaled_rows(dt, a, b, hl, p, t, 10.0, 1.4, 1.4, (0,), O.OpticsConfig(), dtype,
                                             **KW)])


def test_empty_rows_and_checks():
    rng = np.random.default_rng(5)
    t = _table(rng)
    a, b, hl, p = _chords(rng, 0, (12.26, 30.25, 1500.0))
    assert OJ.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), dtype=np.float32, **KW).shape == (0, 2)
    pe, tm, tv = OJ.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), times="mean", **KW)
    assert pe.shape == tm.shape == tv.shape == (0, 2)
    dt = OJ.DeviceTables([t])
    a, b, hl, p = _chords(rng, 4, (12.26, 30.25, 1500.0))
    rows = OJ.scaled_rows(dt, a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), dtype=np.float64, **KW)
    with pytest.raises(ValueError):
        OJ.light(dt, rows, dtype=np.float32)             # rows made for another float
    with pytest.raises(ValueError):
        OJ.light(dt, rows, times="other")
    with pytest.raises(ValueError):
        OJ.DeviceTables([])


@pytest.mark.parametrize("n", [3, 8, 13, 40, 300])
def test_rowsum_order_is_numpy(n):
    """_np_rowsum adds in ndarray.sum(-1)'s order: float32 sums bit-equal."""
    import jax.numpy as jnp
    rng = np.random.default_rng(n)
    x = (rng.standard_normal((500, n)) * rng.choice([1.0, 1e3, 1e-3], (500, n))).astype(np.float32)
    assert np.array_equal(np.asarray(OJ._np_rowsum(jnp.asarray(x))), x.sum(-1))
