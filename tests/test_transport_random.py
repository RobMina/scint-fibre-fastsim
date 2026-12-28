"""Transport random numbers: uniforms stay in the open interval (0, 1) in both dtypes, and an exponential free path
is never NaN.

A float32 uniform of exactly 1.0 made t = -log(1) * inf = NaN for a process that is off in the lane's region; the
step then skipped every process and ran to the next boundary (on the fibre-core helix shortcut, to the fibre end).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim.core import transport as T  # noqa: E402

DTYPES = ["float32", "float64"]


def _f(dtype):
    return jnp.float64 if dtype == "float64" else jnp.float32          # as transport.Tables picks it


@pytest.mark.parametrize("dtype", DTYPES)
def test_uniforms_extremes_are_inside_the_open_interval(dtype, monkeypatch):
    f = _f(dtype)
    raw = jnp.array([[0, 0xFF, 0x80000000, 0xFFFFFF00, 0xFFFFFFFF]], jnp.uint32)
    monkeypatch.setattr(T, "squares32", lambda ctr, key: raw)
    u = np.asarray(T.uniforms(jnp.zeros(1, jnp.uint64), range(5), 1, f))[0]
    assert u.dtype == np.dtype(dtype)
    assert np.all(u > 0) and np.all(u < 1)
    if dtype == "float32":
        assert u[0] == u[1] == np.float32(2.0 ** -25)          # the bottom 8 bits are dropped
        assert u[3] == u[4] == np.float32(T.F32_BELOW_ONE)     # the top 24-bit value, clamped below 1
        assert u[2] == np.float32(0.5)                         # 2**23 + 1/2 rounds to even
    else:
        assert u[0] == 2.0 ** -33 and u[4] == 1 - 2.0 ** -33
        assert u[2] == 0.5 + 2.0 ** -33


@pytest.mark.parametrize("dtype", DTYPES)
def test_uniforms_unchanged_below_the_top_value(dtype):
    """The clamp touches only the top float32 value: a sample of real draws equals the unclamped formula."""
    f = _f(dtype)
    base = jnp.arange(4096, dtype=jnp.uint64) << jnp.uint64(T.STEP_BITS + T.DRAW_BITS)
    key = T._key(7, 0)
    u = np.asarray(T.uniforms(base, range(8), key, f))
    w = np.asarray(T.squares32(base[:, None] + jnp.arange(8, dtype=jnp.uint64)[None, :], key))
    if dtype == "float32":
        ref = ((w >> 8).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)
    else:
        ref = (w.astype(np.float64) + 0.5) * (1.0 / 4294967296.0)
    assert np.all(ref < 1)
    np.testing.assert_array_equal(u, ref)


@pytest.mark.parametrize("dtype", DTYPES)
def test_recorded_draw_that_hit_one_in_float32(dtype):
    """The draw behind the one K4 record with an impossible fibre-core path (EX counter, simtype 1, seed 123): the
    process uniform of photon 4404707739 at step 8 is the top float32 value."""
    f = _f(dtype)
    pid, nstep = 4404707739, 8
    base = jnp.array([(pid << (T.STEP_BITS + T.DRAW_BITS)) | (nstep << T.DRAW_BITS)], jnp.uint64)
    key = T._key(123, 1)
    w = int(np.asarray(T.squares32(base[:, None], key))[0, 0])
    assert w >> 8 == (1 << 24) - 1
    u = np.asarray(T.uniforms(base, range(T.R_WLS), key, f))[0]
    assert np.all(u > 0) and np.all(u < 1)
    lam = jnp.array([jnp.inf, jnp.inf, 1.1257712], f)          # in the fibre core: PS+PPO and POPOP off, Y11 on
    t = np.asarray(T.free_path(jnp.asarray(u[:3]), lam))
    assert np.isinf(t[0]) and np.isinf(t[1])
    assert np.isfinite(t[2]) and np.min(t) == t[2]
    np.testing.assert_allclose(t[2], 2.653, rtol=1e-3)


@pytest.mark.parametrize("dtype", DTYPES)
def test_free_path_is_never_nan(dtype):
    f = _f(dtype)
    u = jnp.array([1.0, 1.0, T.F32_BELOW_ONE, 0.5, 2.0 ** -25], f)
    lam = jnp.array([jnp.inf, 2.0, jnp.inf, 2.0, 3.0], f)
    t = np.asarray(T.free_path(u, lam))
    assert t.dtype == np.dtype(dtype)
    assert not np.isnan(t).any()
    assert np.isinf(t[0]) and np.isinf(t[2])
    assert t[1] == 0
    np.testing.assert_allclose(t[3], 2.0 * np.log(2.0), rtol=1e-6)
    np.testing.assert_allclose(t[4], 3.0 * 25 * np.log(2.0), rtol=1e-6)
