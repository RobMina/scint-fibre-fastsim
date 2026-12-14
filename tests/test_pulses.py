"""Pulse finding (backends.pulses) and its JAX twin (backends.pulses_jax), float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.backends import pulses as P

PERIOD = 12.5


def _waves(rng, W=400, L=24):
    t = np.arange(L) * PERIOD
    y = np.zeros((W, L))
    for w in range(W):
        for _ in range(rng.integers(0, 3)):
            y[w] += P.gumbel(t, rng.uniform(20, 2500), rng.uniform(0, L * PERIOD), rng.uniform(8, 25))
    y = np.round(y + rng.normal(0, 3, y.shape))
    y[::17, 6:9] = y[::17, 6:9].max(1, keepdims=True) + 50.0                     # plateaus
    n = rng.integers(L // 2, L + 1, W)
    start = rng.integers(0, 4, W)
    active = rng.random(W) > 0.1
    return y, n, start, active


def test_find_next_peak_by_hand():
    y = np.array([[0, 10, 60, 60, 30, 5, 0, 0], [0, 10, 30, 20, 0, 0, 0, 0], [0, 50, 100, 80, 60, 40, 20, 0]], float)
    n = np.array([8, 8, 8])
    found, ps, pe, fs, fe = P.find_next_peak(y, n, np.zeros(3, np.int64), np.ones(3, bool), 40.0, 4, 3)
    assert found.tolist() == [True, False, True]
    assert (ps[0], pe[0]) == (2, 3) and (ps[2], pe[2]) == (2, 2)
    # window: up to 4 rising samples before (one dropped when more than one was added), 3 falling after (likewise)
    assert (fs[0], fe[0]) == (1, 5) and (fs[2], fe[2]) == (1, 4)
    assert not P.find_next_peak(y, n, np.full(3, 3), np.ones(3, bool), 40.0, 4, 3)[0][0]   # start after the edge


def test_round_and_near_threshold():
    x = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.49])
    assert P.round_half_away(x).tolist() == [-3, -2, -1, 1, 2, 3, 0]
    y = np.array([[0, 39.5, 0, 0], [0, 45, 0, 0], [0, 40, 40, 0]], float)
    near = P.near_threshold_peak(y, np.ones_like(y, bool), 40.0, 1.0)
    assert near.tolist() == [True, False, True]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_jax_twin_matches(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import pulses_jax as PJ
    y, n, start, active = _waves(np.random.default_rng(3))
    yd = jnp.asarray(y, dtype)
    found, ps, pe, fs, fe = P.find_next_peak(y, n, start, active, 40.0, 4, 3)
    jf, jps, jpe = jax.jit(PJ.find_peak)(yd, jnp.asarray(n), jnp.asarray(start), jnp.asarray(active),
                                       jnp.asarray(40.0, dtype))
    jb = jax.jit(PJ.find_peak)(yd, jnp.asarray(n), jnp.asarray(start), jnp.asarray(active), jnp.asarray(40.0, dtype),
                               bound=jnp.max(jnp.asarray(n)))
    jfs, jfe = jax.jit(PJ.fit_window, static_argnums=(5, 6))(yd, jnp.asarray(n), jps, jpe, jf, 4, 3)
    assert found.any() and np.array_equal(np.asarray(jf), found)
    for a, b in ((jps, ps), (jpe, pe), (jfs, fs), (jfe, fe), (jb[1], ps), (jb[2], pe)):
        assert np.array_equal(np.asarray(a)[found], b[found])
    valid = np.arange(y.shape[1])[None, :] < n[:, None]
    assert np.array_equal(np.asarray(PJ.near_peak(yd, jnp.asarray(valid), 40.0, 1.0)),
                          P.near_threshold_peak(y, valid, 40.0, 1.0))
    x = np.array([-2.5, -0.5, 0.5, 2.5, 3.49, 1e3 + 0.5])
    r = PJ.round_half_away(jnp.asarray(x, dtype))
    assert r.dtype == dtype and np.array_equal(np.asarray(r), P.round_half_away(x.astype(dtype)))
    t = np.arange(24) * PERIOD
    g = PJ.gumbel(jnp.asarray(t, dtype), 1000.0, 100.0, 12.0)
    assert g.dtype == dtype
    np.testing.assert_allclose(np.asarray(g), P.gumbel(t, 1000.0, 100.0, 12.0), rtol=1e-5 if dtype == "float32" else 1e-14,
                               atol=1e-3 if dtype == "float32" else 1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_gumbel_with_echo(dtype):
    t = np.arange(40) * PERIOD
    ref = P.gumbel(t, 900.0, 100.0, 15.0) + P.gumbel(t, 900.0 * 0.07, 151.0, 15.0 * 0.75)
    assert np.array_equal(P.gumbel_with_echo(t, 900.0, 100.0, 15.0, 0.07, 51.0, 0.75), ref)
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import pulses_jax as PJ
    got = PJ.gumbel_with_echo(jnp.asarray(t, dtype), jnp.asarray(900.0, dtype), jnp.asarray(100.0, dtype),
                              jnp.asarray(15.0, dtype), 0.07, 51.0, 0.75)
    assert np.asarray(got).dtype == np.dtype(dtype)
    assert np.allclose(np.asarray(got), ref, rtol=1e-5 if dtype == "float32" else 1e-12, atol=1e-3)
