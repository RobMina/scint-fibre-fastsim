"""live_poisson_jax.live_poisson and nova_apd.sample_live (opt-in): the dense draws bit for bit, in float32 and float64, with
the photoelectron counts drawn for the nonzero rates only; overflow beyond the capacity is reported; JAX versions where
the dense draw of an element depends on the others are refused."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim import live_poisson_jax as DJ  # noqa: E402
from scintfibrefastsim.backends import nova_apd  # noqa: E402

DTYPES = ("float32", "float64")
SUPPORTED = DJ.live_poisson_supported()
needs = pytest.mark.skipif(not SUPPORTED, reason=f"live_poisson not exact in jax {jax.__version__}")


def _version(v):
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def test_live_poisson_is_supported_where_it_should_be():
    """On jax 0.12.1 or later (or where CI asks for it) the equality tests must run, not skip: a JAX change that breaks
    the entry point or the self-check fails here."""
    if os.environ.get("SFF_REQUIRE_LIVE_POISSON") or _version(jax.__version__) >= (0, 12, 1):
        assert SUPPORTED, f"live_poisson_supported() is False in jax {jax.__version__}"


def rates(seed, shape, lit=0.08):
    """Mostly zero rates; the lit ones span Knuth (< 10) and the rejection loop (>= 10)."""
    rng = np.random.default_rng(seed)
    lam = rng.choice([0.2, 1.5, 6.0, 9.99, 10.0, 25.0, 400.0], shape) * rng.uniform(0.5, 1.5, shape)
    return np.where(rng.uniform(size=shape) < lit, lam, 0.0)


@needs
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(997,), (40, 25)])
def test_live_poisson_is_the_dense_draw(dtype, shape):
    lam = jnp.asarray(rates(1, shape), dtype)
    n_lit = int((np.asarray(lam) != 0).sum())
    assert n_lit > 20
    for seed in (0, 7):
        key = jax.random.key(seed)
        ref = jax.random.poisson(key, lam)
        for cap in (n_lit, n_lit + 64):
            got, over = DJ.live_poisson(key, lam, cap)
            assert got.dtype == ref.dtype and got.shape == ref.shape and int(over) == 0
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@needs
@pytest.mark.parametrize("dtype", DTYPES)
def test_live_poisson_under_vmap_and_jit_is_the_dense_draw(dtype):
    lam = jnp.asarray(np.stack([rates(s, (30, 20)) for s in range(3)]), dtype)
    keys = jax.random.split(jax.random.key(4), 3)
    ref = jax.jit(jax.vmap(jax.random.poisson))(keys, lam)
    got, over = jax.jit(jax.vmap(lambda k, m: DJ.live_poisson(k, m, 128)))(keys, lam)
    assert np.asarray(over).tolist() == [0, 0, 0]
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    raw = jax.random.PRNGKey(9)                                                  # a raw uint32 key, as PRNGKey makes
    np.testing.assert_array_equal(np.asarray(DJ.live_poisson(raw, lam[0], 128)[0]),
                                  np.asarray(jax.random.poisson(raw, lam[0])))


@needs
def test_live_poisson_odd_rates_are_the_dense_draw():
    """NaN, inf and negative rates are live (the dense draw gives them -1); -0.0 is 0 in both."""
    lam = jnp.asarray([np.nan, 0.0, np.inf, -0.0, -3.0, 4.0, 15.0], jnp.float32)
    key = jax.random.key(8)
    got, over = DJ.live_poisson(key, lam, 8)
    assert int(over) == 0
    np.testing.assert_array_equal(np.asarray(got), np.asarray(jax.random.poisson(key, lam)))


@needs
def test_live_poisson_reports_the_rates_beyond_the_capacity():
    lam = jnp.asarray(rates(2, (500,)), jnp.float64)
    lit = np.flatnonzero(np.asarray(lam))
    key = jax.random.key(1)
    ref = np.asarray(jax.random.poisson(key, lam))
    got, over = DJ.live_poisson(key, lam, 10)
    got = np.asarray(got)
    assert int(over) == len(lit) - 10
    np.testing.assert_array_equal(got[lit[:10]], ref[lit[:10]])                  # the first ones, in flat order
    assert not got[lit[10:]].any() and not got[np.asarray(lam) == 0].any()


def test_live_poisson_refusals():
    lam = jnp.asarray(rates(3, (50,)))
    for bad in (0, True, 2.5, -1):
        with pytest.raises(ValueError, match="capacity"):
            DJ.live_poisson(jax.random.key(0), lam, bad)
    with pytest.raises(ValueError, match="threefry2x32"):
        DJ.live_poisson(jax.random.key(0, impl="rbg"), lam, 64)
    with pytest.raises(ValueError, match="one key"):
        DJ.live_poisson(jax.random.split(jax.random.key(0), 2), lam, 64)
    if not SUPPORTED:
        with pytest.raises(RuntimeError, match="does not reproduce"):
            DJ.live_poisson(jax.random.key(0), lam, 64)


def channels(dtype, seed=0, events=()):
    """``[planes, cells]`` expected photoelectrons (mostly unlit) and times."""
    shape = (*events, 24, 32)
    rng = np.random.default_rng(seed)
    pe = rates(seed, shape, lit=0.1) * 4.0
    time = np.where(pe > 0, rng.uniform(20.0, 400.0, shape), 0.0)
    return jnp.asarray(pe, dtype), jnp.asarray(time, dtype)


@needs
@pytest.mark.parametrize("dtype", DTYPES)
def test_sample_live_is_sample(dtype):
    """Gain, per-sample noise, time jitter and ceiling stay dense: an unlit channel gets its noise and can fire on it
    (a low threshold here), exactly as in sample; with groups (crosstalk) and a spread ceiling as well."""
    pe, time = channels(dtype)
    groups = jnp.asarray(np.arange(pe.size).reshape(pe.shape) // 8)
    for p in (nova_apd.NOVA_APD._replace(threshold_pe=4.0),
              nova_apd.NOVA_APD._replace(adc_max=300.0, adc_max_sigma=20.0, sat_recovery=0.3, crosstalk=0.01)):
        for g in (None, groups):
            key = jax.random.key(12)
            ref = nova_apd.sample(key, pe, time, p, groups=g)
            *got, over = nova_apd.sample_live(key, pe, time, p, groups=g, capacity=256)
            assert int(over) == 0
            for a, b in zip(got, ref):
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            if p.threshold_pe == 4.0:
                assert np.asarray(ref[3])[np.asarray(pe) == 0].any()           # a noise hit on an unlit channel


@needs
@pytest.mark.parametrize("dtype", DTYPES)
def test_sample_live_under_vmap_and_jit(dtype):
    pe, time = channels(dtype, seed=3, events=(4,))
    keys = jax.random.split(jax.random.key(2), 4)
    ref = jax.jit(jax.vmap(lambda k, a, t: nova_apd.sample(k, a, t)))(keys, pe, time)
    out = jax.jit(jax.vmap(lambda k, a, t: nova_apd.sample_live(k, a, t, capacity=200)))(keys, pe, time)
    assert np.asarray(out[4]).tolist() == [0, 0, 0, 0]
    for a, b in zip(out[:4], ref):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@needs
def test_sample_live_reports_an_overflow():
    pe, time = channels("float64")
    lit = int((np.asarray(pe) != 0).sum())
    *_, over = nova_apd.sample_live(jax.random.key(0), pe, time, capacity=lit - 5)
    assert int(over) == 5


X64_OFF = textwrap.dedent("""
    import jax, jax.numpy as jnp, numpy as np
    jax.config.update("jax_enable_x64", False)
    from scintfibrefastsim.backends import nova_apd
    rng = np.random.default_rng(4)
    pe = jnp.asarray(np.where(rng.random((24, 32)) < 0.1, rng.gamma(2.0, 30.0, (24, 32)), 0.0), jnp.float32)
    t = jnp.asarray(rng.uniform(0.0, 400.0, (24, 32)), jnp.float32)
    key = jax.random.PRNGKey(9)
    ref = jax.jit(lambda k: nova_apd.sample(k, pe, t))(key)
    got = jax.jit(lambda k: nova_apd.sample_live(k, pe, t, capacity=128))(key)
    assert not jax.config.jax_enable_x64, "sample_live turned x64 on"
    assert int(got[-1]) == 0
    for a, b in zip(got[:4], ref):
        assert a.dtype == b.dtype and np.array_equal(np.asarray(a), np.asarray(b))
    from scintfibrefastsim import draws_jax, live_poisson_jax
    assert draws_jax.live_poisson is live_poisson_jax.live_poisson
    print("ok")
""")


@needs
def test_sample_live_keeps_x64_off_and_matches_there():
    """A float32 program traced with x64 off: importing and running the live draw must not turn x64 on (it would
    change the program and miss the jit cache), and it must still give the dense hits."""
    out = subprocess.run([sys.executable, "-c", X64_OFF], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
