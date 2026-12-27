"""``live_poisson``: ``jax.random.poisson`` bit for bit (not another stream), drawn for the nonzero rates only (JAX).

With mostly zero rates the dense exact Poisson's loops run over many elements whose count is 0 anyway. This relies on
the jax 0.12.1 Poisson (per-element draws, explicit counters), checks itself against the dense draw, and refuses where
it does not reproduce it. It works with ``jax_enable_x64`` on or off and never changes it (so it can be imported while
a float32 program is traced); :mod:`scintfibrefastsim.draws_jax` re-exports it.
"""

from __future__ import annotations

import functools
import importlib
import inspect

import jax
import jax.numpy as jnp
import numpy as np

_LIVE_POISSON_OK = {}          # self-check result per jax_threefry_partitionable setting


@functools.cache
def _jax_poisson_one_key():
    """JAX's exact per-key Poisson with explicit threefry counters (the function its sharded Poisson calls with each
    shard's slice of the flat-index counters), or None where this JAX has no such entry point."""
    for mod in ("jax._src.random.core", "jax._src.random"):
        try:
            f = getattr(importlib.import_module(mod), "_poisson_one_key")
        except (ImportError, AttributeError):
            continue
        if "counts" in inspect.signature(f).parameters:
            return f
    return None


def _live_poisson_draw(key, lam, capacity):
    """The draw of :func:`live_poisson` without the checks (``key`` a typed threefry2x32 key)."""
    flat = jnp.asarray(lam).astype(jnp.float32).reshape(-1)             # jax.random.poisson casts lam to float32
    dtype = jax.eval_shape(lambda k, m: jax.random.poisson(k, m), key, flat).dtype   # its count dtype, at trace time
    live = flat != 0                                                     # NaN is live, as the dense draw sees it
    idx = jnp.nonzero(live, size=capacity, fill_value=flat.size)[0]
    count = jnp.sum(live, dtype=jnp.int64 if jax.config.jax_enable_x64 else jnp.int32)
    overflow = jnp.maximum(count - capacity, 0).astype(jnp.int32)
    sub = jnp.where(idx < flat.size, flat[jnp.minimum(idx, flat.size - 1)], 0.0).astype(jnp.float32)
    lo = idx.astype(jnp.uint32)                                          # the dense draw's counters (hi, lo words of
    hi = (idx >> 32).astype(jnp.uint32) if idx.dtype.itemsize == 8 else jnp.zeros_like(lo)   # the flat index)
    n = _jax_poisson_one_key()(key, sub, (capacity,), np.dtype(dtype), counts=(hi, lo))
    out = jnp.zeros(flat.shape, dtype).at[idx].set(n, mode="drop")
    return out.reshape(jnp.shape(lam)), overflow


def _partitionable() -> bool:
    return bool(getattr(jax.config, "jax_threefry_partitionable", False))


def live_poisson_supported() -> bool:
    """Whether :func:`live_poisson` reproduces ``jax.random.poisson`` here. It needs:

    - JAX's per-key Poisson with explicit counters (jax 0.12.1);
    - partitionable threefry (``jax_threefry_partitionable``, the JAX default), so that each element's bits come from
      its flat index alone;
    - a rejection loop that keeps an element's first acceptance (jax 0.12.1; earlier versions redraw accepted elements
      while others run, so an element's draw depends on the others).

    Checked once per ``jax_threefry_partitionable`` setting against the dense draw: zero, small (Knuth) and large
    (rejection) rates, NaN, inf, negative and -0.0, in two sizes. The check runs on whatever backend is in use, so the
    two programs' float math is compared where they run."""
    part = _partitionable()
    if part not in _LIVE_POISSON_OK:
        ok = part and _jax_poisson_one_key() is not None
        if ok:
            try:
                rng = np.random.default_rng(5)
                lam = rng.choice([0.0, 0.0, 0.0, 0.3, 2.5, 9.9, 10.0, 37.0, 800.0], 257) * rng.uniform(0.5, 1.5, 257)
                lam[:4] = [np.nan, np.inf, -3.0, -0.0]
                with jax.ensure_compile_time_eval():
                    key = jax.random.key(3, impl="threefry2x32")
                    lam32 = jnp.asarray(lam, jnp.float32)
                    ref = np.asarray(jax.random.poisson(key, lam32))
                    for cap in (int((lam32 != 0).sum()), 300):
                        got, over = _live_poisson_draw(key, lam32, cap)
                        ok = ok and int(over) == 0 and np.array_equal(np.asarray(got), ref)
            except Exception:                                            # an entry point that changed: not supported
                ok = False
        _LIVE_POISSON_OK[part] = bool(ok)
    return _LIVE_POISSON_OK[part]


def live_poisson(key, lam, capacity):
    """Exactly ``jax.random.poisson(key, lam)`` (same dtype, every element bit for bit), computed for the elements with
    ``lam != 0`` only: the others are 0 in the dense draw too (it returns 0 where lam is 0). Returns ``(counts,
    overflow)``: at most ``capacity`` (static) nonzero rates are drawn, in flat order; ``overflow`` (int32) counts
    the ones beyond it, which come out 0 and must be checked (fail closed). Each element gets the random bits of its own
    flat position (the dense draw's threefry counters), so its draw does not depend on the others.

    The dense exact Poisson loops over the whole array until its slowest element finishes; with mostly zero rates
    (unlit channels) this draws only the lit ones. ``key`` is one key (use ``jax.vmap`` for a batch: it then matches the
    vmapped dense draw per key). Needs a threefry2x32 key and :func:`live_poisson_supported` (raises otherwise)."""
    if not isinstance(capacity, (int, np.integer)) or isinstance(capacity, bool) or capacity < 1:
        raise ValueError(f"live_poisson capacity must be an integer >= 1, got {capacity!r}")
    if not jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        key = jax.random.wrap_key_data(key, impl=str(jax.config.jax_default_prng_impl))
    if key.ndim != 0:
        raise ValueError(f"live_poisson takes one key (shape ()), got shape {key.shape}; vmap over a batch of keys")
    if "threefry2x32" not in str(jax.random.key_impl(key)):
        raise ValueError(f"live_poisson needs a threefry2x32 key (as the exact jax.random.poisson), got "
                         f"{jax.random.key_impl(key)}")
    if not live_poisson_supported():
        raise RuntimeError(f"live_poisson does not reproduce jax.random.poisson in jax {jax.__version__} with "
                           f"jax_threefry_partitionable={_partitionable()} (needs jax >= 0.12.1 and partitionable "
                           "threefry); use the dense draw")
    if jnp.size(lam) == 0:
        return jnp.asarray(jax.random.poisson(key, jnp.asarray(lam, jnp.float32))), jnp.zeros((), jnp.int32)
    return _live_poisson_draw(key, lam, int(capacity))
