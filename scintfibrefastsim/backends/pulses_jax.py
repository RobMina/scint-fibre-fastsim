"""JAX twin of ``pulses``: the peak search, fit window, near-threshold test, Gumbel shape and std::round as traceable
functions over fixed shapes, for use inside a caller's jit.

The floating dtype follows the waveform ``y`` (float32 or float64): no function creates a float of its own dtype. The
peak search, fit window, near-threshold test and rounding equal ``pulses`` exactly on the same values; ``gumbel``
agrees to a few ulps (XLA's exp against libm's). The peak search is a ``lax.scan``
over samples (or a ``lax.fori_loop`` up to a traced bound) carrying (found, rising, peak start, peak end) per
waveform; the fit window replaces the stepwise monotonic walk with masked gathers. x64 is enabled at import (64-bit
sample indices).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

__all__ = ["near_peak", "gumbel", "gumbel_with_echo", "find_peak", "fit_window", "round_half_away"]


def near_peak(y, valid, thr, edge):
    """``pulses.near_threshold_peak``: per row, a local maximum within ``edge`` of ``thr``."""
    yv = jnp.where(valid, y, -1e9)
    pad = jnp.full((y.shape[0], 1), -1e9, yv.dtype)
    left = jnp.concatenate([pad, yv[:, :-1]], 1)
    right = jnp.concatenate([yv[:, 1:], pad], 1)
    return (valid & (yv >= left) & (yv > right) & (jnp.abs(yv - thr) <= edge)).any(1)


def gumbel(t, A, mu, b):
    """Gumbel pulse A exp(-z - exp(-z)), z = (t - mu) / b."""
    z = (t - mu) / b
    return A * jnp.exp(-z - jnp.exp(-z))


def gumbel_with_echo(t, A, mu, b, height_scale, time_shift, beta_scale):
    """A Gumbel pulse plus a delayed copy of it (an echo, e.g. the ringing of a shaping filter) whose parameters follow
    from the primary's: gumbel(A, mu, b) + gumbel(A * height_scale, mu + time_shift, b * beta_scale), summed before
    any rounding. Subtracting round(gumbel_with_echo(...)) removes the pulse and its echo."""
    return gumbel(t, A, mu, b) + gumbel(t, A * height_scale, mu + time_shift, b * beta_scale)


def find_peak(y, n, start, active, min_adc, bound=None):
    """One FindNextPeak for all rows: y [W,L], n/start [W] int, active [W] bool. Returns found, peak start, peak end.

    bound: None scans all L samples; a traced count scans only the first min(bound, L) (steps past every row's n change
    nothing, so bound = max(n) gives the same result)."""
    W, L = y.shape

    def step(c, b):
        found, rising, ps, pe, done = c
        live = (~done) & (b > start) & (b < n) & (b >= 1)
        prev = y[:, jnp.maximum(b - 1, 0)]
        cur = y[:, b]
        up = live & (prev < cur)
        rising = rising | up
        ps = jnp.where(up, b, ps)
        pe = jnp.where(up, b, pe)
        flat = live & (prev == cur) & rising
        pe = jnp.where(flat, b, pe)
        down = live & (prev > cur) & rising
        ype = jnp.take_along_axis(y, pe[:, None], 1)[:, 0]
        hit = down & (ype > min_adc)
        found = found | hit
        done = done | hit
        rising = rising & ~(down & ~hit)
        return (found, rising, ps, pe, done), None

    z = jnp.zeros(W, bool)
    zi = jnp.zeros(W, jnp.int64)
    if bound is None:
        (found, _, ps, pe, _), _ = lax.scan(step, (z, z, zi, zi, ~active), jnp.arange(L))
    else:
        found, _, ps, pe, _ = lax.fori_loop(jnp.int64(0), jnp.minimum(bound, L).astype(jnp.int64),
                                            lambda b, c: step(c, b)[0], (z, z, zi, zi, ~active))
    return found, ps, pe


def fit_window(y, n, ps, pe, found, sb, sa):
    """Fit window [fs, fe] of FindNextPeak, vectorised: monotonic run lengths before/after the peak (at most sb / sa,
    static), then trimming."""
    W, L = y.shape
    # before: i = ps-1 down to ps-sb while y[i] <= y[i+1]; also stops after i == 0
    k_b = jnp.arange(1, sb + 1)[None, :]
    ib = ps[:, None] - k_b
    okb = (ib >= 0) & (jnp.take_along_axis(y, jnp.clip(ib, 0, L - 1), 1) <=
                       jnp.take_along_axis(y, jnp.clip(ib + 1, 0, L - 1), 1))
    runb = jnp.cumprod(okb, axis=1).sum(1)
    fs = jnp.where(runb > 0, ps - runb, ps - 1)
    k_a = jnp.arange(1, sa + 1)[None, :]
    ia = pe[:, None] + k_a
    oka = (ia < n[:, None]) & (jnp.take_along_axis(y, jnp.clip(ia - 1, 0, L - 1), 1) >=
                               jnp.take_along_axis(y, jnp.clip(ia, 0, L - 1), 1))
    runa = jnp.cumprod(oka, axis=1).sum(1)
    fe = jnp.where(runa > 0, pe + runa, pe + 1)
    fs = jnp.where(found & (ps - fs > 1), fs + 1, fs)
    fe = jnp.where(found & (fe - pe > 1), fe - 1, fe)
    return fs, fe


def round_half_away(x):
    """std::round (jnp.round rounds half to even)."""
    return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)
