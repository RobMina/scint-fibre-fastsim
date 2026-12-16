"""Opt-in samplers whose draws do not depend on the array's size (JAX).

``jax.random.binomial`` and ``jax.random.poisson`` called on a whole array run a rejection loop (BTRS for the binomial
where n p > 10; transformed rejection for the Poisson where lam >= 10) until every element of the array is accepted,
and keep each element's *last* acceptance: an element accepted early is redrawn while other elements still run. The
lanes below those thresholds (inversion, Knuth) also feed placeholder entries into the rejection loop. So the draw of
an element depends on the array's size and on the other elements, padding included: a larger (padded) buffer changes
the draws of the same elements. (Seen with jax 0.11.2, the version mu2e-fastsim pins, for both samplers; with jax
0.12.1 the binomial still depends on the size and the Poisson tested here does not.)

``stable_binomial`` and ``stable_poisson`` draw each element from its own key (``jax.random.split(key, size)``,
prefix-stable with ``jax_threefry_partitionable``, the JAX default) with the JAX sampler under ``vmap``: a vmapped
rejection loop stops updating an element once it is accepted, so every element keeps its first acceptance, and its draw
depends only on the key, its flat (row-major) position and its parameters. Same laws as the JAX samplers; a different
random stream, so these are opt-in and nothing uses them by default.

Precision: ``dtype`` (float32 or float64) is the float of the parameters (and of the binomial result). x64 is enabled
at import (int64 counts, 64-bit keys and indices).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ._device import as_float, check_dtype

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")


def _keys(key, size):
    if not jax.config.jax_threefry_partitionable:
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
    """Poisson(lam) counts (int64) of ``lam`` taken in ``dtype``; an element's draw depends only on the key, its flat
    position and its lam (module docstring). Same law as ``jax.random.poisson``, another stream."""
    dtype = check_dtype(dtype)
    lam = as_float(jnp.asarray(lam), dtype)
    if lam.size == 0:
        return jnp.zeros(lam.shape, jnp.int64)
    draw = jax.vmap(lambda k, m: jax.random.poisson(k, m, dtype=jnp.int64))
    return draw(_keys(key, lam.size), lam.ravel()).reshape(lam.shape)
