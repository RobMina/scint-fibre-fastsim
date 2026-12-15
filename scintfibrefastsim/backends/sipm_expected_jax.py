"""Expected charge of the SiPM pixel model (``sipm_pixel``): a deterministic mean-field version, differentiable in the
expected photon arrivals and in the SiPM parameters (overvoltage, recovery time constant, firing curve p1/p2 and the
cross-talk probability).

The pixel model (``sipm_pixel`` module docstring): each photon lands on a pixel drawn from the photon map (photons on
dead pixels are lost) and fires it with probability ``p1 (1 - exp(-v / p2))``, where ``v = Vov (1 - exp(-dt / tau))``
has recovered since the pixel's last discharge ``dt`` ago (``v = Vov`` if it never fired); a discharge gives ``v / Vov``
PE and sends a cross-talk candidate to each existing, alive 4-neighbour with probability ``q`` (``q_crosstalk``),
which fires like a photon at the same time; cascades continue.

Mean field. For an expected arrival histogram ``h_g`` (photons per time bin ``g`` of width ``dt``) a pixel ``i``
receives Poisson photon triggers with mean ``A_ig = h_g m_i`` per bin (``m_i`` the probability that a photon lands on
it) and cross-talk triggers with mean ``q sum_{j in N(i)} F_jg``, ``F_jg`` the probability that neighbour ``j`` fires in
bin ``g``. The state of a pixel is the number of bins since its last discharge (``1 .. lags``; beyond ``lags`` bins, or
never fired, it counts as fully recovered). In a bin, a pixel in state ``l`` with total trigger mean ``T`` fires with
probability ``1 - exp(-T p(v_l))`` (one discharge per bin: a second trigger in the same bin meets ``v`` ~ 0), giving
``v_l / Vov`` PE. The cross-talk coupling ``F <-> T`` within a bin is solved by ``generations`` fixed-point steps
(the sampled device kernel keeps three candidate generations; a fourth changes the charge by ~(4 q p)^4 ~ 1e-6).

Pixel classes. Pixels are grouped by photon probability into ``n_classes`` classes (equal photon share) plus one class
of alive pixels that get no photons (they fire only by cross-talk); the neighbour structure becomes the class
coupling ``C_kl`` = mean number of alive neighbours in class ``l`` of a pixel in class ``k``, so the cross-talk into a
class is ``q C F``. One pixel per class (``n_classes=None``) is the per-pixel mean field.

Approximations (measured against the sampled model by the tests and the validation): Poisson triggers per pixel;
mean-field (uncorrelated) pixels; the class average over photon probabilities; bin-width time resolution of the
recovery; photons outside the grid respond linearly (``linear_charge_per_photon``); thermal noise and trap afterpulses
are not modelled (both off in the production configurations this mirrors).

Precision: ``dtype`` float32 or float64 (the scan runs in it). Host functions (``pixel_classes``) are NumPy float64.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from .._device import as_float, check_dtype
from .sipm_pixel import check_map, npix_of, q_crosstalk

jax.config.update("jax_enable_x64", True)

DEFAULT_LAGS = 64          # 64 ns at dt = 1 ns: v = 0.992 Vov for tau = 13.3 ns
DEFAULT_GENERATIONS = 4


class PixelClasses(NamedTuple):
    """Pixel classes of a photon map (NumPy, float64): ``n`` [K] pixels per class, ``m`` [K] mean photon probability
    per pixel, ``C`` [K, K] mean number of alive neighbours in class l of a pixel in class k, ``lost`` the photon
    fraction on dead pixels, ``pixel_class`` [npix * npix] class per pixel (-1: dead or never hit)."""
    n: np.ndarray
    m: np.ndarray
    C: np.ndarray
    lost: float
    pixel_class: np.ndarray


def pixel_probabilities(pmap, cfg):
    """(m [npix, npix] probability that a photon lands on each pixel (dead pixels included), alive [npix, npix]).

    ``sipm_pixel.draw_pixels``: a map bin by content, then pixel (bx, by) ("truncate") or (bx + hx, by + hy) with
    independent fair hx, hy ("lrint")."""
    check_map(pmap, cfg)
    p = np.asarray(pmap, np.float64)
    p = p / p.sum()
    npix = npix_of(cfg)
    m = np.zeros((npix, npix))
    if cfg.pixel_id == "truncate":
        m[:p.shape[0], :p.shape[1]] = p
    else:
        for a in (0, 1):
            for b in (0, 1):
                m[a:a + p.shape[0], b:b + p.shape[1]] += 0.25 * p
    alive = np.ones((npix, npix), bool)
    for x, y in cfg.inactive:
        alive[x, y] = False
    return m, alive


def _neighbour_lists(cfg, npix):
    """[npix * npix, 4] neighbour ids and validity (``sipm_pixel.neighbours``)."""
    x, y = np.divmod(np.arange(npix * npix), npix)
    nx = np.stack([x - 1, x + 1, x, x], 1)
    ny = np.stack([y, y, y - 1, y + 1], 1)
    ok = np.stack([x > 0, x + 1 < cfg.n_pixels_x, y > 0, y + 1 < cfg.n_pixels_y], 1)
    return np.where(ok, nx * npix + ny, 0), ok


def pixel_classes(pmap, cfg, n_classes=32):
    """:class:`PixelClasses` of a photon map (module docstring). ``n_classes``: classes of photon-receiving pixels
    (equal photon share), or None for one pixel per class; alive pixels that are a neighbour of a photon-receiving
    pixel but get no photons form one more class. Pixels two or more steps from every photon-receiving pixel are not
    modelled, so a cross-talk cascade stops at the "near" class (an effect of order (q p)^2 of the charge)."""
    m2, alive2 = pixel_probabilities(pmap, cfg)
    npix = m2.shape[0]
    m, alive = m2.ravel(), alive2.ravel()
    nbr, ok = _neighbour_lists(cfg, npix)
    ok = ok & alive[nbr]
    lit = alive & (m > 0)
    near = alive & ~lit & np.any(ok & lit[nbr], axis=1)       # cross-talk only
    cls = np.full(npix * npix, -1, np.int64)
    ids = np.flatnonzero(lit)
    order = ids[np.argsort(m[ids], kind="stable")]
    if n_classes is None or n_classes >= len(order):
        cls[order] = np.arange(len(order))
        K = len(order)
    else:
        share = np.cumsum(m[order]) / m[order].sum()
        cls[order] = np.minimum((share * n_classes - 1e-12).astype(np.int64).clip(0), n_classes - 1)
        used = np.unique(cls[order])
        remap = np.full(n_classes, -1, np.int64)
        remap[used] = np.arange(len(used))
        cls[order] = remap[cls[order]]
        K = len(used)
    if near.any():
        cls[near] = K
        K += 1
    n = np.bincount(cls[cls >= 0], minlength=K).astype(np.float64)
    msum = np.bincount(cls[cls >= 0], m[cls >= 0], minlength=K)
    C = np.zeros((K, K))
    src = np.repeat(np.arange(npix * npix), 4)
    dst = nbr.ravel()
    use = ok.ravel() & (cls[src] >= 0) & (cls[dst] >= 0)
    np.add.at(C, (cls[src[use]], cls[dst[use]]), 1.0)
    C /= np.maximum(n, 1)[:, None]
    lost = float(m[~alive].sum())
    return PixelClasses(n, msum / np.maximum(n, 1), C, lost, cls)


def _fire(v, p1, p2):
    return p1 * (1.0 - jnp.exp(-v / p2))


def linear_charge_per_photon(classes, vov, p1, p2, q_ct, dtype="float64"):
    """Expected PE per photon in the linear (low-occupancy) limit: every pixel fully recovered, cross-talk cascades
    summed, ``F = p (I - q p C)^-1 A`` with ``A = m`` per photon."""
    dtype = check_dtype(dtype)
    n, m, C = (jnp.asarray(a, dtype) for a in (classes.n, classes.m, classes.C))
    pf = _fire(as_float(vov, dtype), as_float(p1, dtype), as_float(p2, dtype))
    q = as_float(q_ct, dtype)
    K = n.shape[0]
    F = jnp.linalg.solve(jnp.eye(K, dtype=dtype) - q * pf * C, pf * m)
    return jnp.sum(n * F)


def expected_charge(hist, dt, classes, vov, tau, p1, p2, q_ct, *, outside=None, lags=DEFAULT_LAGS,
                    generations=DEFAULT_GENERATIONS, dtype=None):
    """Expected SiPM charge [PE] per slot from expected photon arrivals ``hist`` [S, G] (photons per bin of width
    ``dt`` ns, in time order); ``outside`` [S]: expected photons outside the grid (linear response). Returns a dict:
    ``charge`` [S] expected PE (discharges x v / Vov), ``fired`` [S] expected discharges, ``linear`` [S] the linear
    response of the same photons (charge / linear: the saturation and recovery factor).

    Parameters may be traced; ``q_ct`` is the per-neighbour trial probability (``sipm_pixel.q_crosstalk``)."""
    dtype = check_dtype(dtype if dtype is not None else jnp.asarray(hist).dtype)
    hist = as_float(jnp.asarray(hist), dtype)
    vov, tau, p1, p2, q, dt = (as_float(jnp.asarray(a, dtype), dtype) for a in (vov, tau, p1, p2, q_ct, dt))
    n, m, C = (jnp.asarray(a, dtype) for a in (classes.n, classes.m, classes.C))
    S, K = hist.shape[0], n.shape[0]
    lag = jnp.arange(1, lags + 1, dtype=dtype)
    v = vov * (1.0 - jnp.exp(-lag * dt / tau))                       # [L]
    pl = _fire(v, p1, p2)
    pfresh = _fire(vov, p1, p2)
    qv = v / vov

    def step(state, h):
        phi, pi = state                                              # [S, K], [S, K, L]
        A = h[:, None] * m[None, :]

        def F_of(T):
            return phi * (-jnp.expm1(-T * pfresh)) + jnp.sum(pi * (-jnp.expm1(-T[..., None] * pl)), axis=-1)
        T = A
        for _ in range(generations):
            T = A + q * (F_of(T) @ C.T)
        pf_fresh = -jnp.expm1(-T * pfresh)
        pf_l = -jnp.expm1(-T[..., None] * pl)
        fired = phi * pf_fresh + jnp.sum(pi * pf_l, axis=-1)          # [S, K]
        charge = phi * pf_fresh + jnp.sum(pi * pf_l * qv, axis=-1)
        stay = pi * (1.0 - pf_l)
        recovered = stay[..., -1]
        pi_new = jnp.concatenate([fired[..., None], stay[..., :-1]], axis=-1)
        phi_new = phi * (1.0 - pf_fresh) + recovered
        return (phi_new, pi_new), (charge @ n, fired @ n)

    init = (jnp.ones((S, K), dtype), jnp.zeros((S, K, lags), dtype))
    _, (ch, fi) = jax.lax.scan(step, init, hist.T)
    charge, fired = ch.sum(0), fi.sum(0)
    lin = linear_charge_per_photon(classes, vov, p1, p2, q, dtype)
    total = hist.sum(1)
    if outside is not None:
        out = as_float(jnp.asarray(outside), dtype)
        charge, fired, total = charge + lin * out, fired + lin * out, total + out
    return dict(charge=charge, fired=fired, linear=lin * total)


def sipm_parameters(cfg):
    """(vov, tau, p1, p2, q_ct) of a ``sipm_pixel.SiPMConfig`` (q_ct = ``q_crosstalk``)."""
    return cfg.overvoltage, cfg.time_constant, cfg.p1, cfg.p2, q_crosstalk(cfg)


def q_crosstalk_of(cross_talk, vov, p1, p2):
    """``sipm_pixel.q_crosstalk`` as a traceable function of its parameters."""
    return (1.0 - (1.0 - cross_talk) ** 0.25) / _fire(vov, p1, p2)
