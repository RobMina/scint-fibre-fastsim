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


def _table(rng, half_length=1500.0, nz=9, fold_x=True, fold_y=False, half=HALF, dstat=True, name="t", nx=4, ny=6):
    ex = np.linspace(0.0 if fold_x else -half[0], half[0], nx)
    ey = np.linspace(0.0 if fold_y else -half[1], half[1], ny)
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
    for dtype in DTYPES:                                  # as the reference: PE in dtype, times float64
        got = OJ.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), dtype=dtype, times="mean", **KW)
        want = O.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), dtype=dtype, times="mean", **KW)
        assert [x.shape for x in got] == [(0, 2)] * 3 and [x.dtype for x in got] == [x.dtype for x in want]
    with pytest.raises(ValueError):
        OJ.concat_rows([])
    bad = _table(rng)
    bad.dstat = {"mean": bad.dstat["mean"]}               # missing statistics
    with pytest.raises(ValueError):
        OJ.DeviceTables([bad])
    bad = _table(rng)
    bad.ez = bad.ez[:-1]                                  # edges do not match the grid
    with pytest.raises(ValueError):
        OJ.DeviceTables([bad])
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


@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_grids_profiles_and_statistics(dtype):
    """One call over tables of different x, y and z grids, a triangular (one-fibre) and two rectangular
    (two-fibre) profiles, a table without delay statistics; each times statistic, 12 points per chord, given
    photon numbers on native rows: each part equals its reference."""
    rng = np.random.default_rng(7)
    rect = _table(rng, half_length=900.0, nz=6, nx=3, ny=9, name="rect")
    nod = _table(rng, half_length=2500.0, nz=15, nx=6, ny=4, dstat=False, name="nodelay")
    th = (10.0, 20.0)
    tri = _table(rng, half_length=1200.0, fold_x=False, fold_y=True, half=th, nx=5, ny=3, name="tri")
    tri.ex = np.linspace(-20.0 / 3, 2 * 20.0 / 3 - 0.26, 5)
    dt = OJ.DeviceTables([rect, nod, tri])
    s_rect, s_tri = (12.26, 30.25, 1000.0), (th[0] + 0.26, th[1] + 0.26, 1200.0)
    c1, c2, c3 = _chords(rng, 150, s_rect), _chords(rng, 140, s_rect), _chords(rng, 160, s_tri)
    orient = np.where(rng.random(160) < 0.5, 1, -1)
    orient[0] = 1                                         # the profile is set by the first row's orientation
    cfg = O.OpticsConfig(alpha_d=1.5)
    np3 = rng.uniform(10.0, 300.0, 160).astype(dtype)
    for times in ("mean", "m2", "q10", "q50"):
        rows = OJ.concat_rows([
            OJ.scaled_rows(dt, *c1[:4], rect, 10.0, 1.8, 1.4, (0, 1), cfg, dtype, **KW),
            OJ.scaled_rows(dt, *c2[:4], nod, 10.0, 1.8, 1.4, (0, 1), cfg, dtype, **KW)])
        want = [O.expected_pe(*c1[:4], rect, 10.0, 1.8, 1.4, (0, 1), cfg, dtype, times=times, n_samples=12, **KW),
                O.expected_pe(*c2[:4], nod, 10.0, 1.8, 1.4, (0, 1), cfg, dtype, times=times, n_samples=12, **KW)]
        got = OJ.light(dt, rows, 12, times, dtype)
        _close(got, tuple(np.concatenate([w[i] for w in want]) for i in range(3)), dtype)
    # triangles and rectangles in one call, the triangles with given photon numbers: the reference's photons scale
    ref = O.expected_pe_native(*c3[:4], tri, 10.0, 1.8, (0, 1), orient, cfg, dtype, times="q10", **NKW)
    n_ref = (O.native_yield(10.0, 1.8, cfg, 1.4) * cfg.photon_yield_scale * NKW["dedx"](c3[3])
             * np.linalg.norm(np.asarray(c3[1], dtype) - np.asarray(c3[0], dtype), axis=1))
    rows = OJ.concat_rows([
        OJ.native_rows(dt, *c3[:4], tri, 10.0, 1.8, (0, 1), orient, cfg, dtype, nphot=np3, **NKW),
        OJ.scaled_rows(dt, *c1[:4], rect, 10.0, 1.8, 1.4, (0, 1), cfg, dtype, nphot=np.ones(150, dtype), **KW)])
    pe, tm, tv = OJ.light(dt, rows, times="q10", dtype=dtype)
    k = n_ref > 0
    np.testing.assert_allclose(pe[:160][k], (ref[0] * (np3 / n_ref.astype(dtype))[:, None])[k], rtol=5e-5 if
                               dtype == np.float32 else 1e-10, atol=1e-6)
    _close(tm[:160], ref[1], dtype)
    _close(tv[:160], ref[2], dtype)
    assert (pe[:160] > 0).any() and (pe[160:] > 0).any()


def test_one_table_cache_sees_new_arrays():
    rng = np.random.default_rng(8)
    t = _table(rng)
    a, b, hl, p = _chords(rng, 50, (12.26, 30.25, 1500.0))
    one = OJ.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), **KW)
    t.prob = t.prob * 2.0                                 # a new array: the cached device copy is replaced
    np.testing.assert_allclose(OJ.expected_pe(a, b, hl, p, t, 10.0, 1.4, 1.4, (0, 1), **KW), 2 * one, rtol=1e-12)
