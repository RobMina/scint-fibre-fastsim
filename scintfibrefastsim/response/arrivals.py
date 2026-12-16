"""Stochastic photon arrivals at the photosensors from tabulated strip transport (NumPy reference).

The expected-response modules (``response.cell``) give means; this module draws the photons of individual energy
deposits, the stochastic sibling for event-level fast simulation. The JAX twin is ``arrivals_jax``.

Inputs:

* a **photon table** (duck-typed, e.g. a table set produced through ``scintfibrefastsim.core`` and stored in an
  experiment's format): the strip constants ``half_thickness``, ``half_width``, ``half_length``,
  ``fiber_separation``, ``hole_radius_x``, ``hole_radius_y``, ``fiber_radius``, ``corner_radius``,
  ``fiber_decay_time`` and optionally ``n_fibers`` (2 if absent); ``edges`` {x, y, z, beta, theta, phi, r: increasing bin edges}; and ``tables``
  {``TABLES[i]``: per-bin arrays ``prob`` [N] (arrival probability at the sensor), ``delays`` [N, D] (delay-histogram
  weights, 1 ns bins), ``delay_sum`` [N], and for a nonzero fibre decay time ``emis`` [N, E], ``emis_sum`` [N]}
  for the three photon sources of ``core.binning.SIM_TYPES`` (scintillation, Cerenkov in the scintillator,
  Cerenkov in the fibre). ``PhotonTable`` / ``SourceTable`` are a minimal container with these fields. Bins are
  numbered row-major in ``ORDER`` (slowest variable first), as ``core.binning.Binning`` numbers them.
* **rows**: one per (energy deposit, sensor), dict of arrays (``ROW_KEYS`` plus ``s``, ``d`` [R, 3], ``nsub``,
  ``step``, ``chan``): the straight segment from ``s`` to ``s + d`` in the table frame of that sensor (x thickness,
  y width, z length, sensor at z = -half_length), times ``t0``, ``t1`` at its ends, particle speed ``beta``, polar
  angle ``theta`` of the segment, a probability factor ``dev`` (yield scale x channel deviation) and optional
  attenuation shift ``mu`` [1/mm] (probability x exp(-mu z)), its number of substeps ``nsub`` and the photon numbers
  per substep per source ``n_scint``, ``n_ck_s``, ``n_ck_f`` (``per_substep``); ``step`` and ``chan`` are carried
  to the output. Mirroring a table to the other sensors of a strip, sector or module choices and the yields are the
  experiment's.

Fibres: ``n_fibers = 2`` (the default) puts two fibres and their elliptical holes at y = +-fiber_separation/2, x = 0;
``n_fibers = 1`` puts one central fibre at the origin and needs ``fiber_separation = 0`` (as ``core.Counter``), e.g. a
single-ended strip with one central fibre.

Per substep (centre of each of ``nsub`` equal pieces of the segment): in the scintillator (rounded rectangle minus
the fibre holes) the scintillation and scintillator-Cerenkov bins; else inside a fibre the fibre-Cerenkov bin
(beta, theta, phi, r, z), phi the angle between the segment direction and the radius vector of that fibre in (x, y). Arrivals are Binomial(n, min(1, prob x dev x exp(-mu z))) per substep and source; each arrival's
time is the substep time plus a delay drawn from its bin's histogram (the first j with u x delay_sum <= cumsum_j) plus,
for a nonzero fibre decay time, Gamma(n_emissions, decay) fibre re-emission delays.

Ported from the public Mu2e/Offline ``CRVResponse`` ``MakeCrvPhotons`` + ``CrvPhotonGenerator`` (see NOTICE).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TABLES = ("scint", "ckscint", "ckfiber")          # core.binning.SIM_TYPES 0, 1, 2
COUNTS = ("n_scint", "n_ck_s", "n_ck_f")          # per-substep photon numbers of each source, in TABLES order
ORDER = {"scint": ("x", "y", "z"), "ckscint": ("x", "y", "z", "beta"),
         "ckfiber": ("beta", "theta", "phi", "r", "z")}   # bin numbering, slowest variable first
ROW_KEYS = ("t0", "t1", "beta", "theta", "dev", "mu", "n_scint", "n_ck_s", "n_ck_f")
STRIP_CONSTANTS = ("half_thickness", "half_width", "half_length", "fiber_separation", "hole_radius_x",
                   "hole_radius_y", "fiber_radius", "corner_radius")
N_FIBERS = (1, 2)


def fiber_half_separation(L):
    """Hole and fibre centres at y = +-this (x = 0): ``fiber_separation / 2`` for two fibres, 0 for one central fibre.

    ``L.n_fibers`` (2 if the table has no such field) must be 1 or 2; one fibre needs ``fiber_separation == 0``."""
    n = getattr(L, "n_fibers", 2)
    if n not in N_FIBERS:
        raise ValueError(f"photon table n_fibers must be 1 or 2, got {n!r}")
    if n == 1:
        if L.fiber_separation != 0:
            raise ValueError("a single fibre sits at the origin: fiber_separation must be 0")
        return 0.0
    return L.fiber_separation / 2


def strip_constants(L):
    """The ``STRIP_CONSTANTS`` of a table as floats, with the separation of its fibre layout (``fiber_half_separation``
    times 2); the tuple the device twins compile in."""
    sep = float(2.0 * fiber_half_separation(L))
    return tuple(sep if k == "fiber_separation" else float(getattr(L, k)) for k in STRIP_CONSTANTS)


@dataclass
class SourceTable:
    """Per-bin tables of one photon source: arrival probability, delay histogram (1 ns bins) and, for a nonzero
    fibre decay time, the histogram of fibre emissions."""
    prob: np.ndarray
    delays: np.ndarray
    delay_sum: np.ndarray
    emis: np.ndarray = None
    emis_sum: np.ndarray = None


@dataclass
class PhotonTable:
    """Minimal photon-table container with the fields ``substep_photons`` reads (module docstring)."""
    half_thickness: float
    half_width: float
    half_length: float
    fiber_separation: float
    hole_radius_x: float
    hole_radius_y: float
    fiber_radius: float
    corner_radius: float
    edges: dict
    tables: dict
    fiber_decay_time: float = 0.0
    name: str = "table"
    extra: dict = field(default_factory=dict)
    n_fibers: int = 2                   # 2: fibres at y = +-fiber_separation/2; 1: one central fibre (separation 0)

    def __post_init__(self):
        fiber_half_separation(self)


def beta_of(p0, p1, mass):
    """Particle speed from the mean of the start and end energies (momenta and mass in one unit); massless -> 1."""
    e = 0.5 * (np.sqrt(p0 ** 2 + mass ** 2) + np.sqrt(p1 ** 2 + mass ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(mass > 0, e / np.where(mass > 0, mass, 1.0), np.inf)
        return np.sqrt(np.clip(1.0 - 1.0 / g ** 2, 0.0, 1.0))


def cerenkov_per_mm(beta, charge, cmap):
    """Cerenkov photons per mm: linear in beta from (0, 0) through the map [n, 2] (beta, photons/mm), flat beyond its
    end, times |charge|."""
    b = np.r_[0.0, cmap[:, 0]]
    n = np.r_[0.0, cmap[:, 1]]
    return np.interp(beta, b, n, right=n[-1]) * np.abs(charge)


def find_bin(edges, v):
    """The first i with edges[i] <= v <= edges[i+1] (both edges inclusive); -1 if outside."""
    i = np.searchsorted(edges, v, side="left")
    i = np.where(v == edges[0], 1, i)
    return np.where((i >= 1) & (i <= len(edges) - 1), i - 1, -1)


def draw_counts(avg, rng):
    """Photon number from its mean: Gauss(avg, sqrt avg) if avg > 10, else Poisson."""
    out = np.zeros(len(avg))
    big = avg > 10.0
    out[big] = rng.normal(avg[big], np.sqrt(avg[big]))
    out[~big] = rng.poisson(np.maximum(avg[~big], 0.0))
    return out


def per_substep(avg, nsub, rng):
    """Photons per substep: one draw for the whole segment (draw_counts), divided by nsub and rounded (lrint)."""
    return np.maximum(np.rint(draw_counts(avg, rng) / nsub), 0).astype(np.int64)


def flat_bin(bins, nb, order):
    """Row-major bin number in ``order`` (slowest first) from per-variable bins; -1 where any of them is -1."""
    out = np.zeros_like(bins[order[0]])
    ok = np.ones(out.shape, bool)
    for k in order:
        out = out * nb[k] + bins[k]
        ok &= bins[k] >= 0
    return np.where(ok, out, -1)


ROW_CHUNK = 1 << 18   # arrivals per cumulative-table block: bounds the [rows, bins] temporaries, same result


def _first_above(table, bins, thr):
    """Per row, the number of cumulative table entries below thr, over blocks of ROW_CHUNK rows."""
    out = np.empty(len(bins), np.int64)
    for a in range(0, len(bins), ROW_CHUNK):
        b = min(a + ROW_CHUNK, len(bins))
        cum = np.cumsum(table[bins[a:b]].astype(np.int32), axis=1)
        out[a:b] = (cum < thr[a:b, None]).sum(axis=1)
    return out


def sample_delays(T, bins, rng):
    """Delay index per arrival: first j with u * sum <= cumsum_j, u ~ U[0, 1)."""
    thr = rng.random(len(bins)) * T.delay_sum[bins]
    return _first_above(T.delays, bins, thr).astype(float)


def sample_emissions(T, bins, rng):
    thr = rng.random(len(bins)) * T.emis_sum[bins]
    return _first_above(T.emis, bins, thr)


def inside_scint(L, x, y, z):
    """In the scintillator: the rounded rectangle, minus the elliptical fibre holes, inside the length."""
    s2 = fiber_half_separation(L)
    ax, ay = np.abs(x), np.abs(y)
    ok = (ax < L.half_thickness) & (ay < L.half_width) & (np.abs(z) < L.half_length)
    ell = (ax / L.hole_radius_x) ** 2 + ((ay - s2) / L.hole_radius_y) ** 2
    ok &= ell >= 1.0
    cx, cy = L.half_thickness - L.corner_radius, L.half_width - L.corner_radius
    corner = (ax > cx) & (ay > cy) & (np.hypot(ax - cx, ay - cy) > L.corner_radius)
    return ok & ~corner


def inside_fiber(L, x, y, z, dx, dy):
    """In a fibre: (flag, r, phi); phi is the angle between the step direction and the radius vector in (x, y) (one
    central fibre: both centres at the origin)."""
    s2 = fiber_half_separation(L)
    ok = np.abs(z) < L.half_length
    r0 = np.hypot(x, y + s2)
    r1 = np.hypot(x, y - s2)
    in0, in1 = r0 <= L.fiber_radius, r1 <= L.fiber_radius
    ry = np.where(in1, y - s2, y + s2)
    r = np.where(in1, r1, r0)
    norm = np.hypot(dx, dy) * r
    cosang = np.where(norm > 0, (dx * x + dy * ry) / np.where(norm > 0, norm, 1.0), 1.0)
    phi = np.where(norm > 0, np.arccos(np.clip(cosang, -1.0, 1.0)), 0.0)
    return ok & (in0 | in1), r, phi


def substep_bins(L, rows, ri, frac, order=ORDER):
    """Per substep: position, time and the bin of each source (-1: none). ri: row of each substep; frac: its centre
    as a fraction of the segment."""
    E = L.edges
    nb = {k: len(v) - 1 for k, v in E.items()}
    p = rows["s"][ri] + rows["d"][ri] * frac[:, None]
    t = rows["t0"][ri] + (rows["t1"][ri] - rows["t0"][ri]) * frac
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    insc = inside_scint(L, x, y, z)
    infb, r, phi = inside_fiber(L, x, y, z, rows["d"][ri, 0], rows["d"][ri, 1])
    infb &= ~insc
    b = {"x": find_bin(E["x"], np.abs(x)), "y": find_bin(E["y"], y), "z": find_bin(E["z"], z),
         "beta": find_bin(E["beta"], rows["beta"][ri]), "theta": find_bin(E["theta"], rows["theta"][ri]),
         "phi": find_bin(E["phi"], phi), "r": find_bin(E["r"], r)}
    member = {"scint": insc, "ckscint": insc, "ckfiber": infb}
    bins = {k: np.where(member[k], flat_bin(b, nb, order[k]), -1) for k in TABLES}
    return z, t, bins


def substep_photons(L, rows, rng, max_sub=4_000_000, order=ORDER):
    """Arriving photons of the rows (module docstring): (step, chan, time) arrays."""
    nsub = rows["nsub"]
    out_s, out_c, out_t = [], [], []
    starts = np.r_[0, np.cumsum(nsub)]
    # chunk boundaries on rows so each chunk has <= max_sub substeps
    cuts = [0]
    while cuts[-1] < len(nsub):
        nxt = int(np.searchsorted(starts, starts[cuts[-1]] + max_sub, side="right")) - 1
        cuts.append(max(nxt, cuts[-1] + 1))
    mu = rows.get("mu")
    if mu is not None and not np.any(mu):
        mu = None
    for a, b in zip(cuts[:-1], cuts[1:]):
        n = nsub[a:b]
        ri = np.repeat(np.arange(a, b), n)
        k = np.arange(len(ri)) - np.repeat(starts[a:b] - starts[a], n)
        frac = (k + 0.5) / nsub[ri]
        z, t, bins = substep_bins(L, rows, ri, frac, order)
        for tname, ncol in zip(TABLES, COUNTS):
            T, bb = L.tables[tname], bins[tname]
            m = bb >= 0
            if not m.any():
                continue
            nn = rows[ncol][ri[m]]
            pr = T.prob[bb[m]].astype(float) * rows["dev"][ri[m]]
            if mu is not None:
                pr = pr * np.exp(-mu[ri[m]] * z[m])
            pr = np.minimum(pr, 1.0)
            narr = rng.binomial(nn, pr)
            if not narr.any():
                continue
            sel = np.repeat(np.flatnonzero(m), narr)
            bsel = np.repeat(bb[m], narr)
            tt = t[sel] + sample_delays(T, bsel, rng)
            if L.fiber_decay_time > 0:
                ne = sample_emissions(T, bsel, rng)
                tt += rng.gamma(np.maximum(ne, 1e-12), L.fiber_decay_time) * (ne > 0)
            out_s.append(rows["step"][ri[sel]])
            out_c.append(rows["chan"][ri[sel]])
            out_t.append(tt)
    if not out_s:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(out_s), np.concatenate(out_c), np.concatenate(out_t)
