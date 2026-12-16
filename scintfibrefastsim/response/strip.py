"""Expected response of a single-ended strip (``strip_single_end``, NumPy reference): energy deposit -> expected
photoelectrons at the one readout end, their propagation times and the expected first-photon time.

Model (one fibre read out at one end; distances along the strip from the readout end, ``0 <= d <= length``):

* visible energy after Birks: ``edep / (1 + birks_kb * dedx)``; expected photoelectrons at zero distance
  ``N0 = light_yield * visible`` (``light_yield`` in PE per visible MeV, any coupling folded in);
* a fraction ``frac_short`` travels the **short path** straight to the readout, fibre path ``path_factor * d``;
  the rest travels the **long path** to the far end and back, fibre path ``path_factor * (2 length - d)``, and
  is reflected there with probability ``far_reflectivity`` (0: a black far end);
* single-exponential attenuation with ``atten_length`` on each fibre path:
  ``pe_short = N0 frac_short exp(-path_factor d / atten_length)``,
  ``pe_long = N0 (1 - frac_short) far_reflectivity exp(-path_factor (2 length - d) / atten_length)``;
* propagation time of a path: fibre path / (c / ``refractive_index``);
* each photon's arrival time is its path's propagation time plus a scintillation delay ~ Exp(``tau_scint``) and a
  fibre re-emission delay ~ Exp(``tau_wls``). For ``n_short`` and ``n_long`` photons the first arrival ``T`` has
  survival ``P(T > t) = S(t - t_short)^n_short S(t - t_long)^n_long`` with ``S`` the survival of the sum of the two
  delays (:func:`delay_survival`), and :func:`first_photon_time` is ``E[T]`` (fixed-grid quadrature). The counts are
  photon numbers; non-integer values interpolate the law (e.g. a capped or expected count). This is not the law of a
  Poisson number of photons with mean ``n`` given at least one photon, which differs at small ``n``.

Limits: one photon on one path gives ``t_path + tau_scint + tau_wls``; with ``tau_wls = 0``, ``N`` photons give
``t_path + tau_scint / N``.

Every value is a parameter (``StripParams``): no experiment defaults; an experiment layer holds its values. Units:
mm, ns, MeV. The JAX twin is ``strip_jax``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

C_MM_NS = 299.792458                  # speed of light, mm / ns
N_GRID = 4097                         # quadrature points of first_photon_time (odd: Simpson)
GRID_POWER = 3                        # u = u_max s^3: points cluster at the earliest arrivals
TAIL = 40.0                           # u_max = TAIL (tau_scint + tau_wls) / min(1, n_first): tail < ~exp(-TAIL)
EQUAL_TAU = 1e-6                      # relative difference below which the two decay times are treated as equal
EQUAL_TAU_F32 = 1e-3                  # the same switch for float32 device code (strip_jax)


class StripParams(NamedTuple):
    """Single-ended strip constants (a pytree under JAX); all required (module docstring)."""

    light_yield: float        # PE per visible MeV at zero fibre distance
    birks_kb: float           # mm / MeV
    atten_length: float       # mm
    path_factor: float        # fibre path / distance along the strip
    frac_short: float         # fraction of the light on the short path
    far_reflectivity: float   # long-path light reflected at the far end
    tau_scint: float          # ns
    tau_wls: float            # ns
    refractive_index: float   # signal speed c / n along the fibre path


class StripResponse(NamedTuple):
    """Expected photoelectrons and propagation times [ns] of the short and long paths."""

    pe_short: object
    pe_long: object
    t_short: object
    t_long: object


def visible(edep, dedx, p: StripParams):
    """Visible energy after Birks quenching."""
    return edep / (1.0 + p.birks_kb * dedx)


def path_lengths(d, length, p: StripParams):
    """Fibre path lengths (short, long) [mm] for emission at ``d`` from the readout end of a strip of ``length``."""
    return p.path_factor * d, p.path_factor * (2.0 * length - d)


def expected(edep, dedx, d, length, p: StripParams) -> StripResponse:
    """Expected photoelectrons and propagation times of each path (module docstring)."""
    n0 = p.light_yield * visible(edep, dedx, p)
    ls, ll = path_lengths(d, length, p)
    pe_s = n0 * p.frac_short * np.exp(-ls / p.atten_length)
    pe_l = n0 * (1.0 - p.frac_short) * p.far_reflectivity * np.exp(-ll / p.atten_length)
    v = C_MM_NS / p.refractive_index
    return StripResponse(pe_s, pe_l, ls / v, ll / v)


def delay_survival(x, p: StripParams):
    """P(X > x) for X = Exp(tau_scint) + Exp(tau_wls) (1 for x <= 0); equal decay times give the Erlang-2 form."""
    a, b = p.tau_scint, p.tau_wls
    xc = np.maximum(x, 0.0)
    hi, lo = max(a, b), min(a, b)
    if hi <= 0.0:
        return np.where(x > 0, 0.0, 1.0)
    if hi - lo <= EQUAL_TAU * hi:
        tau = 0.5 * (a + b)
        return np.where(x > 0, (1.0 + xc / tau) * np.exp(-xc / tau), 1.0)
    e_hi = np.exp(-xc / hi)
    e_lo = np.exp(-xc / lo) if lo > 0 else 0.0
    return np.where(x > 0, (hi * e_hi - lo * e_lo) / (hi - lo), 1.0)


def log_delay_survival(x, p: StripParams):
    """``log P(X > x)`` (0 for x <= 0), without underflow at large ``x``: for ``hi > lo > 0``,
    ``-x / hi + log1p(-lo expm1(-x (1/lo - 1/hi)) / (hi - lo))``; Erlang-2 ``log1p(x / tau) - x / tau``."""
    a, b = p.tau_scint, p.tau_wls
    xc = np.maximum(x, 0.0)
    hi, lo = max(a, b), min(a, b)
    if hi <= 0.0:
        return np.where(x > 0, -np.inf, 0.0)
    if hi - lo <= EQUAL_TAU * hi:
        tau = 0.5 * (a + b)
        return np.where(x > 0, np.log1p(xc / tau) - xc / tau, 0.0)
    if lo <= 0.0:
        return np.where(x > 0, -xc / hi, 0.0)
    k = 1.0 / lo - 1.0 / hi
    return np.where(x > 0, -xc / hi + np.log1p(-lo * np.expm1(-xc * k) / (hi - lo)), 0.0)


def first_photon_survival(t, n_short, n_long, t_short, t_long, p: StripParams):
    """P(first arrival > t) for ``n_short`` / ``n_long`` photons starting at ``t_short`` / ``t_long``, as
    ``exp(n_short log S + n_long log S)`` (no ``0 ** n`` cut-off where ``S`` underflows)."""
    ls = np.where(n_short > 0, n_short * log_delay_survival(t - t_short, p), 0.0)
    ll = np.where(n_long > 0, n_long * log_delay_survival(t - t_long, p), 0.0)
    return np.exp(ls + ll)


def unit_grid(n_grid: int = N_GRID):
    """Nodes ``s^GRID_POWER [n]`` and Simpson weights ``[n]`` of ``int_0^1 f(u) du`` with ``u = s^GRID_POWER``."""
    if n_grid < 3 or n_grid % 2 == 0:
        raise ValueError("n_grid must be odd and >= 3")
    s = np.linspace(0.0, 1.0, n_grid)
    h = 1.0 / (n_grid - 1)
    simpson = np.ones(n_grid)
    simpson[1:-1:2], simpson[2:-1:2] = 4.0, 2.0
    return s ** GRID_POWER, simpson * h / 3.0 * GRID_POWER * s ** (GRID_POWER - 1)


def quadrature(p: StripParams, n_grid: int = N_GRID):
    """Offsets ``u [n]`` (ns, from 0 to ``TAIL (tau_scint + tau_wls)``) and Simpson weights ``w [n]`` of the
    first-photon integral for at least one photon on the earlier path (``u = u_max s^GRID_POWER``, ``s`` uniform on
    [0, 1]); :func:`first_photon_time` stretches the range by ``1 / n_first`` below one photon."""
    x, w = unit_grid(n_grid)
    u_max = TAIL * (p.tau_scint + p.tau_wls)
    return u_max * x, u_max * w


def first_path_count(n_short, n_long, t_short, t_long, xp=np):
    """Photons on the path(s) that start first (both when they start together): they bound the tail of ``T``."""
    has_s, has_l = n_short > 0, n_long > 0
    first_s = has_s & (~has_l | (t_short <= t_long))
    first_l = has_l & (~has_s | (t_long <= t_short))
    return xp.where(first_s, n_short, 0.0) + xp.where(first_l, n_long, 0.0)


def first_photon_time(n_short, n_long, t_short, t_long, p: StripParams, n_grid: int = N_GRID):
    """Expected first-photon time ``E[T]`` [ns] (module docstring); NaN where ``n_short + n_long <= 0`` or a count is
    negative.

    ``E[T] = t0 + int_0^u_max P(T > t0 + u) du`` with ``t0`` the earlier start of a path that has photons and
    ``u_max = TAIL (tau_scint + tau_wls) / min(1, n_first)`` (``n_first``: :func:`first_path_count`), so the neglected
    tail stays below about ``exp(-TAIL)`` for fewer than one photon too. Memory: an ``[N, n_grid]`` array; chunk
    very large inputs."""
    n_short, n_long = np.asarray(n_short, float), np.asarray(n_long, float)
    t_short, t_long = np.asarray(t_short, float), np.asarray(t_long, float)
    has_s, has_l = n_short > 0, n_long > 0
    valid = (has_s | has_l) & (n_short >= 0) & (n_long >= 0)
    t0 = np.where(has_s & has_l, np.minimum(t_short, t_long), np.where(has_s, t_short, t_long))
    if p.tau_scint + p.tau_wls <= 0:
        return np.where(valid, t0, np.nan)
    x, w = unit_grid(n_grid)
    n_first = first_path_count(n_short, n_long, t_short, t_long)
    u_max = TAIL * (p.tau_scint + p.tau_wls) / np.clip(n_first, 1e-300, 1.0)
    sv = first_photon_survival(t0[..., None] + u_max[..., None] * x, n_short[..., None], n_long[..., None],
                               t_short[..., None], t_long[..., None], p)
    return np.where(valid, t0 + u_max * (sv * w).sum(-1), np.nan)
