"""JAX twin of ``strip``: the single-ended strip expected response on the device, jitted and differentiable in the
inputs and in every ``StripParams`` field (a pytree).

Same model, formulas and quadrature grid as the NumPy reference (``strip`` module docstring). The branches of
``strip.delay_survival`` on the decay times are ``where`` selections here, so the parameters may be traced.

Precision: ``dtype`` (float32 or float64, static) for inputs, parameters and the quadrature; x64 is enabled at import.
In float32 the two decay times count as equal below a relative difference ``EQUAL_TAU_F32`` (the hypoexponential
difference would lose precision there); float64 uses ``EQUAL_TAU`` as the reference does.
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from .._device import check_dtype
from .strip import (C_MM_NS, EQUAL_TAU, EQUAL_TAU_F32, N_GRID, TAIL, StripParams, StripResponse,
                    first_path_count, unit_grid)

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")


def _cast(p: StripParams, dtype):
    return StripParams(*(jnp.asarray(v, dtype) for v in p))


@partial(jax.jit, static_argnames=("dtype",))
def expected(edep, dedx, d, length, p: StripParams, dtype=F64) -> StripResponse:
    """``strip.expected`` on the device in ``dtype``."""
    edep, dedx, d, length = (jnp.asarray(x, dtype) for x in (edep, dedx, d, length))
    p = _cast(p, dtype)
    n0 = p.light_yield * (edep / (1.0 + p.birks_kb * dedx))
    ls, ll = p.path_factor * d, p.path_factor * (2.0 * length - d)
    pe_s = n0 * p.frac_short * jnp.exp(-ls / p.atten_length)
    pe_l = n0 * (1.0 - p.frac_short) * p.far_reflectivity * jnp.exp(-ll / p.atten_length)
    v = C_MM_NS / p.refractive_index
    return StripResponse(pe_s, pe_l, ls / v, ll / v)


def _safe_div(a, b):
    ok = b != 0
    return jnp.where(ok, a / jnp.where(ok, b, 1.0), 0.0)


def delay_survival(x, p: StripParams):
    """``strip.delay_survival`` (inputs already in the device dtype)."""
    a, b = p.tau_scint, p.tau_wls
    hi, lo = jnp.maximum(a, b), jnp.minimum(a, b)
    xc = jnp.maximum(x, 0.0)
    tau = 0.5 * (a + b)
    erlang = (1.0 + _safe_div(xc, tau)) * jnp.exp(-_safe_div(xc, tau))
    e_hi = jnp.exp(-_safe_div(xc, hi))
    e_lo = jnp.where(lo > 0, jnp.exp(-_safe_div(xc, lo)), 0.0)
    hypo = _safe_div(hi * e_hi - lo * e_lo, hi - lo)
    eq = EQUAL_TAU_F32 if jnp.result_type(x) == jnp.float32 else EQUAL_TAU
    s = jnp.where(hi - lo <= eq * hi, erlang, hypo)
    s = jnp.where(hi <= 0, 0.0, s)
    return jnp.where(x > 0, s, 1.0)


def log_delay_survival(x, p: StripParams):
    """``strip.log_delay_survival`` (inputs already in the device dtype; branch inputs kept finite for gradients)."""
    a, b = p.tau_scint, p.tau_wls
    hi, lo = jnp.maximum(a, b), jnp.minimum(a, b)
    xc = jnp.maximum(x, 0.0)
    tau = 0.5 * (a + b)
    erlang = jnp.log1p(_safe_div(xc, tau)) - _safe_div(xc, tau)
    lo_ok = lo > 0
    lo_s = jnp.where(lo_ok, lo, hi)
    gap = jnp.where(lo_ok, hi - lo, 1.0)
    k = _safe_div(1.0, lo_s) - _safe_div(1.0, hi)
    hypo = -_safe_div(xc, hi) + jnp.log1p(_safe_div(-lo_s * jnp.expm1(-xc * k), gap))
    eq = EQUAL_TAU_F32 if jnp.result_type(x) == jnp.float32 else EQUAL_TAU
    s = jnp.where(hi - lo <= eq * hi, erlang, jnp.where(lo_ok, hypo, -_safe_div(xc, hi)))
    s = jnp.where(hi <= 0, -jnp.inf, s)
    return jnp.where(x > 0, s, 0.0)


def quadrature(p: StripParams, n_grid: int, dtype):
    """``strip.quadrature`` in ``dtype`` (the parameters may be traced)."""
    x, w = unit_grid(n_grid)
    u_max = TAIL * (p.tau_scint + p.tau_wls)
    return u_max * jnp.asarray(x, dtype), u_max * jnp.asarray(w, dtype)


@partial(jax.jit, static_argnames=("n_grid", "dtype"))
def first_photon_time(n_short, n_long, t_short, t_long, p: StripParams, n_grid: int = N_GRID, dtype=F64):
    """``strip.first_photon_time`` on the device in ``dtype`` (same range ``u_max`` per entry); NaN where
    ``n_short + n_long <= 0`` or a count is negative."""
    x, w = unit_grid(n_grid)
    n_short, n_long, t_short, t_long = (jnp.asarray(v, dtype) for v in (n_short, n_long, t_short, t_long))
    p = _cast(p, dtype)
    has_s, has_l = n_short > 0, n_long > 0
    valid = (has_s | has_l) & (n_short >= 0) & (n_long >= 0)
    t0 = jnp.where(has_s & has_l, jnp.minimum(t_short, t_long), jnp.where(has_s, t_short, t_long))
    n_first = first_path_count(n_short, n_long, t_short, t_long, jnp)
    tiny = jnp.finfo(dtype).tiny
    u_max = TAIL * (p.tau_scint + p.tau_wls) / jnp.clip(n_first, tiny, 1.0)
    t = t0[..., None] + u_max[..., None] * jnp.asarray(x, dtype)
    ns, nl = n_short[..., None], n_long[..., None]
    sv = jnp.exp(jnp.where(ns > 0, ns * log_delay_survival(t - t_short[..., None], p), 0.0) +
                 jnp.where(nl > 0, nl * log_delay_survival(t - t_long[..., None], p), 0.0))
    out = jnp.where(p.tau_scint + p.tau_wls > 0, t0 + u_max * (sv * jnp.asarray(w, dtype)).sum(-1), t0)
    return jnp.where(valid, out, jnp.nan)
