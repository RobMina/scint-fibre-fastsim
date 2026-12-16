"""draws_jax (opt-in): stable_binomial (also kernel A's binomial="stable") and stable_poisson give draws that do not
depend on the array (buffer) size, with the right law, in float32 and float64; the defaults ("jax") are unchanged."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.response import arrivals as A

jax = pytest.importorskip("jax")
from scintfibrefastsim.response import arrivals_jax as AJ  # noqa: E402

DTYPES = ("float32", "float64")


def _lanes(rng, size):
    """Inversion lanes (n min(p, 1 - p) <= 10) and BTRS lanes (above), with p on both sides of 1/2."""
    return rng.integers(0, 400, size).astype(np.float64), rng.uniform(0.0, 1.0, size)


@pytest.mark.parametrize("dtype", DTYPES)
def test_stable_binomial_does_not_depend_on_the_array_size(dtype):
    rng = np.random.default_rng(0)
    n, p = _lanes(rng, 4096)
    assert (n * np.minimum(p, 1 - p) > 10).sum() > 1000 and (n * np.minimum(p, 1 - p) <= 10).sum() > 100
    key = jax.random.key(11)
    full = np.asarray(AJ.stable_binomial(key, n, p, dtype))
    assert full.dtype == np.dtype(dtype) and np.all(full == np.round(full)) and np.all((full >= 0) & (full <= n))
    for m in (1, 7, 300, 2048):
        assert np.array_equal(np.asarray(AJ.stable_binomial(key, n[:m], p[:m], dtype)), full[:m]), m
    pad = np.asarray(AJ.stable_binomial(key, np.r_[n[:300], np.zeros(5000)], np.r_[p[:300], np.zeros(5000)], dtype))
    assert np.array_equal(pad[:300], full[:300]) and not pad[300:].any()      # zero-count padding: zeros, no effect
    rows = np.asarray(AJ.stable_binomial(key, n[:300].reshape(100, 3), p[:300].reshape(100, 3), dtype))
    assert np.array_equal(rows.ravel(), full[:300])                           # [SB, 3]: the row-major flat position


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_binomial_depends_on_the_array_size(dtype):
    """Why the option exists: jax.random.binomial's BTRS loop runs until every element is accepted and keeps each
    element's last acceptance, so the same elements drawn in a larger array come out different (jax 0.11.2, the
    version mu2e-fastsim pins, and 0.12.1). Skipped on a JAX version whose sampler is size-stable."""
    n, p = np.full(20000, 300.0), np.full(20000, 0.4)
    key = jax.random.key(3)
    full = np.asarray(jax.random.binomial(key, n, p, dtype=dtype))
    small = np.asarray(jax.random.binomial(key, n[:10], p[:10], dtype=dtype))
    if np.array_equal(small, full[:10]):       # the behaviour of a JAX version, not of this package
        pytest.skip(f"jax {jax.__version__}: jax.random.binomial is size-stable here")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n, p", [(5, 0.3), (40, 0.02), (300, 0.4), (60, 0.9)])
def test_stable_binomial_has_the_binomial_law(dtype, n, p):
    N = 200000
    x = np.asarray(AJ.stable_binomial(jax.random.key(1), np.full(N, float(n)), np.full(N, p), dtype), np.float64)
    y = np.asarray(jax.random.binomial(jax.random.key(2), np.full(N, float(n)), np.full(N, p), dtype=dtype), np.float64)
    mu, var = n * p, n * p * (1 - p)
    for v in (x, y):
        assert np.all(v == np.round(v)) and v.min() >= 0 and v.max() <= n
        assert abs(v.mean() - mu) < 5 * np.sqrt(var / N)
        assert abs(v.var() / var - 1) < 6 * np.sqrt(3 / N)
    assert abs(x.mean() - y.mean()) < 5 * np.sqrt(2 * var / N)
    p0 = (1 - p) ** n                                                          # the lower tail, where it is resolved
    if p0 > 1e-3:
        assert abs((x == 0).mean() - p0) < 5 * np.sqrt(p0 * (1 - p0) / N)


def test_stable_binomial_empty_and_refusals():
    assert AJ.stable_binomial(jax.random.key(0), np.zeros((0, 3)), np.zeros((0, 3))).shape == (0, 3)
    with pytest.raises(ValueError):
        AJ.stable_binomial(jax.random.key(0), np.ones(3), np.full(3, 0.5), "float16")


def _table(rng):
    """A table with large arrival probabilities: with tens to hundreds of photons per substep, kernel A's binomials
    run BTRS (n min(p, 1 - p) > 10)."""
    edges = {"x": np.linspace(0, 10, 5), "y": np.linspace(-26, 26, 9), "z": np.linspace(-1000, 1000, 11),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}

    def tab(n, D=20, E=3):
        d = rng.integers(0, 40, (n, D)).astype(np.uint8)
        e = rng.integers(0, 40, (n, E)).astype(np.uint8)
        return A.SourceTable(rng.uniform(0.05, 0.6, n).astype(np.float32), d, d.sum(1, dtype=np.int32), e,
                             e.sum(1, dtype=np.int32))

    T = {"scint": tab(320), "ckscint": tab(960), "ckfiber": tab(1080)}
    return A.PhotonTable(9.64, 25.42, 1000.0, 26.0, 2.0, 1.0, 0.7, 1.75, edges, T)


def _rows(rng, R):
    a = np.c_[rng.uniform(-9, 9, R), rng.uniform(-25, 25, R), rng.uniform(-900, 900, R)]
    d = np.c_[rng.normal(0, 5, R), rng.normal(0, 5, R), rng.normal(0, 30, R)]
    t0 = rng.uniform(0, 1e3, R)
    return {"s": a, "d": d, "t0": t0, "t1": t0 + 0.1,
            "nsub": np.maximum((np.linalg.norm(d, axis=1) / 1.0).astype(np.int64), 1),
            "beta": rng.uniform(0.6, 1, R), "theta": rng.uniform(0, np.pi, R), "dev": np.ones(R),
            "step": np.arange(R), "chan": np.arange(R) * 4, "n_scint": rng.integers(20, 400, R),
            "n_ck_s": rng.integers(0, 3, R), "n_ck_f": rng.integers(0, 2, R)}


@pytest.mark.parametrize("dtype", DTYPES)
def test_kernel_a_stable_binomial_does_not_depend_on_the_substep_buffer(dtype):
    rng = np.random.default_rng(5)
    dt = AJ.DeviceTable(_table(rng), dtype)
    rows = _rows(rng, 64)
    S = int(rows["nsub"].sum())
    chunk = AJ.pad_rows(rows, 0, 64, 64, dt.dtype)
    key = jax.random.key(9)

    def run(SB, **kw):
        return [np.asarray(x) for x in AJ.kernel_a(chunk, key, dt.edges, dt.prob, SB, dt.nb, dt.const, dt.offsets,
                                                   dt.order, dtype=dt.dtype, **kw)]
    tight, wide = run(S, binomial="stable"), run(S + 3000, binomial="stable")
    assert (tight[0] > 10).sum() > 100                                         # BTRS lanes present
    for a, b, name in zip(tight, wide, ("narr", "gbin", "t", "ri")):
        assert np.array_equal(a, b[:S]), name
    assert not wide[0][S:].any()                                               # the padded substeps hold no arrivals
    default = run(S + 3000)
    assert all(np.array_equal(a, b) for a, b in zip(default, run(S + 3000, binomial="jax")))   # default unchanged
    assert abs(default[0][:S].sum() / tight[0].sum() - 1) < 5 / np.sqrt(tight[0].sum())       # the same law
    with pytest.raises(ValueError, match="binomial"):
        run(S, binomial="numpy")


@pytest.mark.parametrize("dtype", DTYPES)
def test_photon_drivers_take_the_binomial_switch(dtype):
    """device_photons (fused and split) forward binomial="stable" to kernel A: fused and split give the same photons,
    other draws than the default, the same law."""
    rng = np.random.default_rng(6)
    dt = AJ.DeviceTable(_table(rng), dtype)
    rows = _rows(rng, 64)
    key = jax.random.key(4)
    fused = AJ.device_photons(dt, rows, key, binomial="stable")
    split = AJ.device_photons(dt, rows, key, split=True, binomial="stable")
    default = AJ.device_photons(dt, rows, key)
    assert not any(bool(x["overflow"]) for x in (fused, split, default))
    for k in ("step", "chan", "valid"):
        assert np.array_equal(np.asarray(fused[k]), np.asarray(split[k])), k
    nf, nd = int(np.asarray(fused["valid"]).sum()), int(np.asarray(default["valid"]).sum())
    assert not (nf == nd and np.array_equal(np.asarray(fused["chan"]), np.asarray(default["chan"])))
    assert abs(nf / nd - 1) < 5 * np.sqrt(2 / nd)
    _, _, ts = AJ.substep_photons(dt, rows, key, binomial="stable")
    _, _, tj = AJ.substep_photons(dt, rows, key)
    assert not (len(ts) == len(tj) and np.array_equal(ts, tj))          # substep_photons forwards the switch too
    assert abs(len(ts) / nd - 1) < 5 * np.sqrt(2 / nd)

# stable_poisson (draws_jax): the same properties for Poisson counts.

from scintfibrefastsim import draws_jax as DJ  # noqa: E402


@pytest.mark.parametrize("dtype", DTYPES)
def test_stable_poisson_does_not_depend_on_the_array_size(dtype):
    # dtype is the input cast only: jax.random.poisson computes in float32 (stable_poisson docstring)
    rng = np.random.default_rng(1)
    lam = np.r_[rng.uniform(0, 10, 2048), rng.uniform(10, 400, 2048)][rng.permutation(4096)]   # Knuth and rejection
    key = jax.random.key(13)
    full = np.asarray(DJ.stable_poisson(key, lam, dtype))
    assert full.dtype == np.int64 and full.min() >= 0
    for m in (1, 7, 300, 2048):
        assert np.array_equal(np.asarray(DJ.stable_poisson(key, lam[:m], dtype)), full[:m]), m
    pad = np.asarray(DJ.stable_poisson(key, np.r_[lam[:300], np.zeros(5000)], dtype))
    assert np.array_equal(pad[:300], full[:300]) and not pad[300:].any()
    grid = np.asarray(DJ.stable_poisson(key, lam[:300].reshape(100, 3), dtype))
    assert np.array_equal(grid.ravel(), full[:300])


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_poisson_depends_on_the_array_size(dtype):
    """Why stable_poisson exists: jax.random.poisson's rejection loop (lam >= 10) keeps each element's last
    acceptance and runs until every element is accepted (jax 0.11.2, the version mu2e-fastsim pins; jax 0.12.1
    draws these the same at both sizes). Skipped on a JAX version whose sampler is size-stable."""
    lam = np.full(20000, 50.0, dtype)
    key = jax.random.key(3)
    full = np.asarray(jax.random.poisson(key, lam))
    small = np.asarray(jax.random.poisson(key, lam[:10]))
    if np.array_equal(small, full[:10]):       # e.g. jax 0.12.1: the behaviour of a JAX version, not of this package
        pytest.skip(f"jax {jax.__version__}: jax.random.poisson is size-stable here")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lam", [0.3, 4.0, 10.0, 250.0])
def test_stable_poisson_has_the_poisson_law(dtype, lam):
    N = 200000
    x = np.asarray(DJ.stable_poisson(jax.random.key(1), np.full(N, lam), dtype), np.float64)
    y = np.asarray(jax.random.poisson(jax.random.key(2), np.full(N, lam, dtype)), np.float64)
    for v in (x, y):
        assert v.min() >= 0 and abs(v.mean() - lam) < 5 * np.sqrt(lam / N)
        assert abs(v.var() / lam - 1) < 6 * np.sqrt((2 + 1 / lam) / N)
    assert abs(x.mean() - y.mean()) < 5 * np.sqrt(2 * lam / N)
    p0 = np.exp(-lam)
    if p0 > 1e-3:
        assert abs((x == 0).mean() - p0) < 5 * np.sqrt(p0 * (1 - p0) / N)


def test_stable_draws_empty_and_refusals():
    assert DJ.stable_poisson(jax.random.key(0), np.zeros((0, 2))).shape == (0, 2)
    assert DJ.stable_binomial is AJ.stable_binomial
    with pytest.raises(ValueError):
        DJ.stable_poisson(jax.random.key(0), np.ones(3), "float16")
