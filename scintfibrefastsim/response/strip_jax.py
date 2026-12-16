"""JAX twin of ``strip``: the single-ended strip expected response on the device, jitted and differentiable in the
inputs and in every ``StripParams`` field (a pytree).

Same model, formulas and quadrature grid as the NumPy reference (``strip`` module docstring). The branches of
``strip.delay_survival`` on the decay times are ``where`` selections here, so the parameters may be traced.

Precision: ``dtype`` (float32 or float64, static) for inputs, parameters and the quadrature; x64 is enabled at import.
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from .._device import check_dtype
from .strip import C_MM_NS, EQUAL_TAU, GRID_POWER, N_GRID, TAIL, StripParams, StripResponse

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
    s = jnp.where(hi - lo <= EQUAL_TAU * hi, erlang, hypo)
    s = jnp.where(hi <= 0, 0.0, s)
    return jnp.where(x > 0, s, 1.0)


def quadrature(p: StripParams, n_grid: int, dtype):
    """``strip.quadrature`` in ``dtype`` (the parameters may be traced)."""
    u_max = TAIL * (p.tau_scint + p.tau_wls)
    s = jnp.linspace(0.0, 1.0, n_grid, dtype=dtype)
    h = 1.0 / (n_grid - 1)
    simpson = np.ones(n_grid)
    simpson[1:-1:2], simpson[2:-1:2] = 4.0, 2.0
    w = jnp.asarray(simpson * h / 3.0, dtype) * u_max * GRID_POWER * s ** (GRID_POWER - 1)
    return u_max * s ** GRID_POWER, w


@partial(jax.jit, static_argnames=("n_grid", "dtype"))
def first_photon_time(n_short, n_long, t_short, t_long, p: StripParams, n_grid: int = N_GRID, dtype=F64):
    """``strip.first_photon_time`` on the device in ``dtype``; NaN where ``n_short + n_long <= 0``."""
    if n_grid < 3 or n_grid % 2 == 0:
        raise ValueError("n_grid must be odd and >= 3")
    n_short, n_long, t_short, t_long = (jnp.asarray(x, dtype) for x in (n_short, n_long, t_short, t_long))
    p = _cast(p, dtype)
    has_s, has_l = n_short > 0, n_long > 0
    t0 = jnp.where(has_s & has_l, jnp.minimum(t_short, t_long), jnp.where(has_s, t_short, t_long))
    u, w = quadrature(p, n_grid, dtype)
    t = t0[..., None] + u
    sv = delay_survival(t - t_short[..., None], p) ** n_short[..., None] * \
        delay_survival(t - t_long[..., None], p) ** n_long[..., None]
    out = jnp.where(p.tau_scint + p.tau_wls > 0, t0 + (sv * w).sum(-1), t0)
    return jnp.where(has_s | has_l, out, jnp.nan)
