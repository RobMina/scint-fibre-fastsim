"""Pixelated SiPM response to photon arrivals (NumPy reference): recovery, firing probability, nearest-neighbour
cross-talk, trap afterpulses and thermal noise.

Model, per SiPM (an event queue in time order):

* each photon lands on a pixel drawn from the fibre photon map ``pmap`` (``[nx, ny]`` weights, a bin by content and a
  uniform point in it, as ROOT's ``TH2::GetRandom2``), then a pixel id: ``pixel_id="truncate"`` keeps the bin (pixel
  i for a point in [i, i + 1)); ``"lrint"`` rounds the point to the nearest integer (pixel i or i + 1), half a pixel
  off the bins, so an id can reach ``n_pixels``. Both draw the same random numbers. Pixels listed in ``inactive``
  are dead; photons after ``t_end`` are dropped;
* a pixel fires with probability ``p1 (1 - exp(-v / p2))``, where ``v = Vov (1 - exp(-(t - t_last) / tau))``
  recovers after its previous discharge (``v = Vov`` if it never fired); a firing gives charge ``C v``, i.e.
  ``v / Vov`` PE;
* each firing schedules cross-talk at the same time on each existing 4-neighbour with probability
  ``(1 - (1 - P_ct)^(1/4)) / P_fire(Vov)``; trap afterpulses (two lifetimes) and thermal noise (a rate per SiPM)
  are optional.

Vectorised across SiPMs: SiPMs are ordered by photon count, and iteration k processes the k-th photon of every SiPM
that has one, then its cross-talk cascade breadth-first (a pixel hit m times in one cascade generation fires with
``1 - (1 - p)^m``: an event queue processes them one after the other, and the first firing leaves ``v = 0`` for the
rest). Pixel state is a dense ``[SiPMs, npix, npix]`` array of last-discharge times, chunked over SiPMs, with
``npix = max(n_pixels_x, n_pixels_y) + 1`` (room for the ``lrint`` id ``n_pixels``).

Every number is configuration. The field defaults are still the Mu2e CRV values of the public Mu2e/Offline
``CRVResponse`` module (``MakeCrvSiPMCharges`` + ``CrvSiPMChargeGenerator``), which this code ports (see NOTICE);
they are deprecated: start from a preset (``scintfibrefastsim.presets.MU2E_CRV_SIPM`` holds the same values) with
``dataclasses.replace``. Leaving an experiment-valued field to its default warns (``DeprecationWarning``) for one
release; the next release makes those fields required. The JAX twin is ``sipm_pixel_jax``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .._defaults import warn_implicit_defaults

PIXEL_IDS = ("lrint", "truncate")

# Fields whose defaults are Mu2e CRV values (required from the next release). The thermal rate and the trap
# probabilities default to 0 (off) and stay optional.
MU2E_DEFAULT_FIELDS = ("n_pixels_x", "n_pixels_y", "overvoltage", "time_constant", "capacitance", "p1", "p2",
                       "cross_talk", "trap0_lifetime", "trap1_lifetime", "inactive", "pixel_id")


@warn_implicit_defaults("scintfibrefastsim.presets.MU2E_CRV_SIPM", MU2E_DEFAULT_FIELDS)
@dataclass
class SiPMConfig:
    """SiPM pixel-model parameters: pixel grid, overvoltage [V], recovery time constant [ns], pixel capacitance [F],
    firing-probability curve ``p1 (1 - exp(-v / p2))``, cross-talk probability, thermal rate [1/ns], trap
    probabilities and lifetimes [ns], dead pixels and the photon-map pixel-id rule (``PIXEL_IDS``). The defaults
    (Mu2e CRV) are deprecated: start from ``presets.MU2E_CRV_SIPM``."""
    n_pixels_x: int = 40
    n_pixels_y: int = 40
    overvoltage: float = 3.0
    time_constant: float = 13.3
    capacitance: float = 8.84e-14
    p1: float = 0.607
    p2: float = 2.7
    cross_talk: float = 0.04
    thermal_rate: float = 0.0
    trap0_prob: float = 0.0
    trap1_prob: float = 0.0
    trap0_lifetime: float = 5.0
    trap1_lifetime: float = 50.0
    inactive: tuple = field(default_factory=lambda: tuple((x, y) for x in range(18, 22) for y in range(18, 22)))
    pixel_id: str = "lrint"

    def p_fire(self, v):
        return self.p1 * (1.0 - np.exp(-v / self.p2))


def npix_of(cfg):
    """Side of the dense pixel-state grid: the largest pixel count plus one (the ``lrint`` id ``n_pixels``)."""
    return int(max(cfg.n_pixels_x, cfg.n_pixels_y)) + 1


def q_crosstalk(cfg):
    """Per-neighbour cross-talk trial probability, relative to a fully recovered pixel's firing probability."""
    return (1.0 - (1.0 - cfg.cross_talk) ** 0.25) / cfg.p_fire(cfg.overvoltage)


def check_map(pmap, cfg):
    """Refuse a photon map with more bins than pixels: map bin i is pixel i (or i + 1), so a wider map would alias
    pixels on the npix_of(cfg) grid."""
    shape = np.shape(pmap)
    if len(shape) != 2 or shape[0] > cfg.n_pixels_x or shape[1] > cfg.n_pixels_y:
        raise ValueError(f"SiPM photon map shape {shape} must be 2-D and at most "
                         f"({cfg.n_pixels_x}, {cfg.n_pixels_y}) pixels")


def draw_pixels(pmap, n, rng, pixel_id="lrint"):
    """GetRandom2: a bin by content and a uniform point in it; then the pixel id of the point. "lrint" rounds it to the
    nearest integer (bin i -> pixel i or i + 1), "truncate" keeps the bin (pixel i). Both draw the same numbers."""
    if pixel_id not in PIXEL_IDS:
        raise ValueError(f"SiPM pixel_id must be one of {PIXEL_IDS}, got {pixel_id!r}")
    cum = np.cumsum(pmap.ravel())
    b = np.searchsorted(cum, rng.random(n) * cum[-1], side="right")
    bx, by = b // pmap.shape[1], b % pmap.shape[1]
    hx, hy = rng.random(n) >= 0.5, rng.random(n) >= 0.5
    if pixel_id == "truncate":
        return bx, by
    return bx + hx, by + hy


def neighbours(x, y, cfg):
    """[n, 4] neighbour pixel ids and validity (the four existing nearest neighbours)."""
    nx = np.stack([x - 1, x + 1, x, x], 1)
    ny = np.stack([y, y, y - 1, y + 1], 1)
    ok = np.stack([x > 0, x + 1 < cfg.n_pixels_x, y > 0, y + 1 < cfg.n_pixels_y], 1)
    return nx, ny, ok


def simulate(chan, time, photon, pmap, cfg, rng, t_end=1e5, t_start=0.0, thermal_chans=None, chunk=20000):
    """SiPM charges for photon arrivals.

    chan [P] SiPM channel per photon, time [P] ns, photon [P] an id carried to the charges (e.g. the step index).
    thermal_chans: channels that get thermal noise (every simulated SiPM, typically); ignored if the rate is 0.
    Returns dict of arrays per charge, sorted by (chan, time): chan, time, charge (C), pe, photon (-1 for dark noise).
    """
    chan, time, photon = np.asarray(chan), np.asarray(time, float), np.asarray(photon)
    keep = time <= t_end
    chan, time, photon = chan[keep], time[keep], photon[keep]
    dark = np.zeros(len(chan), bool)
    if cfg.thermal_rate > 0 and thermal_chans is not None:
        lam = cfg.thermal_rate / cfg.p_fire(cfg.overvoltage) * (t_end - t_start)
        nth = rng.poisson(lam, len(thermal_chans))
        tc = np.repeat(np.asarray(thermal_chans), nth)
        chan = np.r_[chan, tc]
        time = np.r_[time, t_start + (t_end - t_start) * rng.random(len(tc))]
        photon = np.r_[photon, np.full(len(tc), -1)]
        dark = np.r_[dark, np.ones(len(tc), bool)]
    check_map(pmap, cfg)
    px, py = draw_pixels(pmap, len(chan), rng, cfg.pixel_id)
    if dark.any():
        px[dark] = rng.integers(0, cfg.n_pixels_x, dark.sum())
        py[dark] = rng.integers(0, cfg.n_pixels_y, dark.sum())
    npix = npix_of(cfg)
    dead = np.zeros((npix, npix), bool)
    for x, y in cfg.inactive:
        dead[x, y] = True
    order = np.lexsort((time, chan))
    chan, time, photon, px, py = chan[order], time[order], photon[order], px[order], py[order]
    u, start, cnt = np.unique(chan, return_index=True, return_counts=True)
    by_cnt = np.argsort(-cnt, kind="stable")
    outs = []
    for c0 in range(0, len(u), chunk):
        sl = by_cnt[c0:c0 + chunk]
        outs.append(_simulate_chunk(u[sl], start[sl], cnt[sl], time, photon, px, py, dead, cfg, rng, t_end, npix))
    if not outs:
        return {k: np.zeros(0) for k in ("chan", "time", "charge", "pe", "photon")}
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def _simulate_chunk(chans, start, cnt, time, photon, px, py, dead, cfg, rng, t_end, npix):
    S = len(chans)
    last = np.full((S, npix * npix), -np.inf)
    q_ct = q_crosstalk(cfg)
    q_t0 = cfg.trap0_prob / cfg.p_fire(cfg.overvoltage)
    q_t1 = cfg.trap1_prob / cfg.p_fire(cfg.overvoltage)
    rec = {k: [] for k in ("slot", "time", "v", "photon")}
    traps = []  # (slot, pixel, time, photon) scheduled afterpulses
    for k in range(int(cnt.max())):
        n = int((cnt > k).sum())                              # slots sorted by count: active ones are a prefix
        idx = start[:n] + k
        slot = np.arange(n)
        pix = px[idx] * npix + py[idx]
        frontier = (slot, pix, time[idx], photon[idx], np.ones(n, np.int64))
        while len(frontier[0]):
            slot, pix, t, ph, m = frontier
            alive = ~dead.ravel()[pix]
            slot, pix, t, ph, m = slot[alive], pix[alive], t[alive], ph[alive], m[alive]
            v = cfg.overvoltage * (1.0 - np.exp(-(t - last[slot, pix]) / cfg.time_constant))
            p = 1.0 - (1.0 - cfg.p_fire(v)) ** m
            fire = rng.random(len(slot)) < p
            slot, pix, t, ph, v = slot[fire], pix[fire], t[fire], ph[fire], v[fire]
            last[slot, pix] = t
            rec["slot"].append(slot), rec["time"].append(t), rec["v"].append(v), rec["photon"].append(ph)
            if q_t0 > 0 or q_t1 > 0:
                for q, life in ((q_t0, cfg.trap0_lifetime), (q_t1, cfg.trap1_lifetime)):
                    tr = rng.random(len(slot)) < q
                    traps.append((slot[tr], pix[tr], t[tr] - life * np.log(rng.random(tr.sum())), ph[tr]))
            nx, ny, ok = neighbours(pix // npix, pix % npix, cfg)
            ok &= rng.random(ok.shape) < q_ct
            r = np.nonzero(ok)
            cs, cp, ct, cph = slot[r[0]], (nx * npix + ny)[r], t[r[0]], ph[r[0]]
            if len(cs):
                key = cs * (npix * npix) + cp
                uk, first, mult = np.unique(key, return_index=True, return_counts=True)
                frontier = (cs[first], cp[first], ct[first], cph[first], mult)
            else:
                frontier = (cs, cp, ct, cph, np.zeros(0, np.int64))
    if traps:
        # afterpulses are rare: processed after the photons, in time order per SiPM, without further cross-talk
        # cascades between them and later photons
        ts = np.concatenate([x[0] for x in traps])
        tp, tt, tph = (np.concatenate([x[i] for x in traps]) for i in (1, 2, 3))
        o = np.lexsort((tt, ts))
        for sl, pp, t1, ph1 in zip(ts[o], tp[o], tt[o], tph[o]):
            if t1 > t_end:
                continue
            v = cfg.overvoltage * (1.0 - np.exp(-(t1 - last[sl, pp]) / cfg.time_constant))
            if rng.random() < cfg.p_fire(v):
                last[sl, pp] = t1
                rec["slot"].append(np.array([sl])), rec["time"].append(np.array([t1]))
                rec["v"].append(np.array([v])), rec["photon"].append(np.array([ph1]))
    slot = np.concatenate(rec["slot"])
    v = np.concatenate(rec["v"])
    out = {"chan": chans[slot], "time": np.concatenate(rec["time"]), "charge": cfg.capacitance * v,
           "pe": v / cfg.overvoltage, "photon": np.concatenate(rec["photon"])}
    o = np.lexsort((out["time"], out["chan"]))
    return {k: a[o] for k, a in out.items()}
