"""Opt-in samplers whose draws do not depend on the array's size (JAX).

``jax.random.binomial`` and ``jax.random.poisson`` called on a whole array run a rejection loop (BTRS for the binomial
where n min(p, 1 - p) > 10; transformed rejection for the Poisson where lam >= 10) until every element of the array is
accepted, and keep each element's *last* acceptance: an element accepted early is redrawn while other elements still
run. The lanes below those thresholds (inversion, Knuth) also feed placeholder entries into the rejection loop. So the
draw of an element changes whenever the array's size or any other element changes, padding included. The binomial
does this in jax 0.11.2 (the version mu2e-fastsim pins) and 0.12.1; the Poisson up to jax 0.12.0 (jax 0.12.1 keeps
the first acceptance in its Poisson rejection loop).

``stable_binomial`` and ``stable_poisson`` draw each element from its own key (``jax.random.split(key, size)``,
prefix-stable with ``jax_threefry_partitionable``, the JAX default) with the JAX sampler under ``vmap``: a vmapped
rejection loop stops updating an element once it is accepted, so every element keeps its first acceptance, and its draw
depends only on the key, its flat (row-major) position and its parameters. Same laws as the JAX samplers; a different
random stream, so these are opt-in and nothing uses them by default.

``live_poisson`` is ``jax.random.poisson`` bit for bit (not another stream), drawn for the nonzero rates only: with
mostly zero rates the dense exact Poisson's loops run over many elements whose count is 0 anyway. It relies on the jax
0.12.1 Poisson (per-element draws, explicit counters), checks itself against the dense draw, and refuses where it
does not reproduce it.

Precision: ``dtype`` (float32 or float64) is the float of the parameters (and of the binomial result). x64 is enabled
at import (int64 counts, 64-bit keys and indices).
"""
from __future__ import annotations

import functools
import importlib
import inspect

import jax
import jax.numpy as jnp
import numpy as np

from ._device import as_float, check_dtype

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")


def _keys(key, size):
    if not getattr(jax.config, "jax_threefry_partitionable", True):
        raise RuntimeError("stable draws need jax_threefry_partitionable (prefix-stable key splits)")
    return jax.random.split(key, size)


def stable_binomial(key, n, p, dtype=F64):
    """Binomial(n, p) of ``n`` and ``p`` broadcast together, in ``dtype``; an element's draw depends only on the key,
    its flat position and its (n, p) (module docstring). Same law as ``jax.random.binomial``, another stream."""
    dtype = check_dtype(dtype)
    n, p = jnp.broadcast_arrays(as_float(jnp.asarray(n), dtype), as_float(jnp.asarray(p), dtype))
    if n.size == 0:
        return jnp.zeros(n.shape, dtype)
    draw = jax.vmap(lambda k, a, b: jax.random.binomial(k, a, b, dtype=dtype))
    return draw(_keys(key, n.size), n.ravel(), p.ravel()).reshape(n.shape)


def stable_poisson(key, lam, dtype=F64):
    """Poisson(lam) counts (int64); an element's draw depends only on the key, its flat position and its lam (module
    docstring). Same law as ``jax.random.poisson``, another stream. ``jax.random.poisson`` (exact) computes in
    float32 whatever the input float (it casts lam), so ``dtype`` only sets the input cast: float32 and float64 give the
    same draws, and lam above 2**24 loses resolution."""
    dtype = check_dtype(dtype)
    lam = as_float(jnp.asarray(lam), dtype)
    if lam.size == 0:
        return jnp.zeros(lam.shape, jnp.int64)
    draw = jax.vmap(lambda k, m: jax.random.poisson(k, m, dtype=jnp.int64))
    return draw(_keys(key, lam.size), lam.ravel()).reshape(lam.shape)


# ----------------------------------------------------------------------------------------------------- live_poisson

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
    overflow = jnp.maximum(jnp.sum(live, dtype=jnp.int64) - capacity, 0).astype(jnp.int32)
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
