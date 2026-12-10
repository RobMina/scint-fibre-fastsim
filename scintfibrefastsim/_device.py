"""Device-float helpers shared by the JAX twins of the stochastic response (photons, SiPM, waveform).

The twins take an explicit ``dtype`` (float32 or float64). x64 stays enabled in both cases, so integers, keys, indices
and sentinels are 64-bit; only floating arrays follow ``dtype``. Every floating creator and sampler in the twins names
the dtype, and every floating argument is cast to it at the kernel entry, so a kernel computes the same in a process
that sets a precision policy of its own (for example ``hepsimkernels.precision``) as standalone. Host code is float64:
``host`` widens float32 results.
"""
from __future__ import annotations

import numpy as np

DTYPES = (np.dtype("float32"), np.dtype("float64"))


def check_dtype(dtype):
    """The device float as a NumPy dtype; float32 or float64 only."""
    d = np.dtype(dtype)
    if d not in DTYPES:
        raise ValueError(f"device float must be float32 or float64, not {d}")
    return d


def as_float(x, dtype):
    """``x`` in ``dtype`` when it is floating (or a Python float); integers, booleans and ``None`` unchanged. Works on
    NumPy and JAX values, inside and outside a trace."""
    if x is None or isinstance(x, (bool, int, np.integer, np.bool_)):
        return x
    if isinstance(x, float):
        import jax.numpy as jnp
        return jnp.asarray(x, dtype)
    kind = getattr(getattr(x, "dtype", None), "kind", None)
    if kind == "f" and x.dtype != dtype:
        return x.astype(dtype)
    return x


def to_device(a, dtype):
    """A host array on the device; floating arrays cast to ``dtype`` on the host first (integers unchanged)."""
    import jax.numpy as jnp
    a = np.asarray(a)
    if a.dtype.kind == "f":
        a = a.astype(dtype, copy=False)
    return jnp.asarray(a)


def host(x):
    """A device array as NumPy; float32 widened to float64 (host code is float64)."""
    a = np.asarray(x)
    return a.astype(np.float64) if a.dtype == np.float32 else a
