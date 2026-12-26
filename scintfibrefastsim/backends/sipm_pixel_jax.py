"""JAX twin of ``sipm_pixel.simulate`` with per-pixel streams: SiPM charges on the device with a short scan.

A pixel's response depends only on the earlier hits on the same pixel (recovery) plus the cross-talk it receives, so:

1. hits = photons (pixel drawn from the photon map) plus cross-talk *candidates*: each hit proposes each existing
   4-neighbour with probability q_ct, drawn once (3 generations: candidates of candidates); a candidate counts only
   if its parent hit is active and fires;
2. all hits are sorted by (SiPM, pixel, time) on the device; the scan runs over the position inside a pixel stream
   (a few steps: ~130 photons spread over ~600 pixels), vectorised over all streams, with the pixel's
   last-discharge time as the carry; same-time hits on one pixel are handled one after the other, as an event queue
   does;
3. the active set is solved by a fixed point: active(candidate) = active(parent) and fired(parent); fired depends on
   the active hits before it on its pixel; iterated until stable (at most generations + 1 rounds).

Every hit carries its own pre-drawn uniform, so the fixed point is deterministic. Thermal noise is opt-in; trap
afterpulses are not in the twin (``simulate`` refuses them).

Approximation ``recovery=False`` (opt-in; default True): every hit lands on a fully recovered pixel (v = overvoltage,
one PE), so a hit fires with p_fire(overvoltage) unless its pixel is dead, and no sort into pixel streams, scan or
fixed point over recovery is needed; the photon pixels, the cross-talk candidates (edge and dead neighbours included)
and every uniform are the same draws as with recovery, so the two agree hit for hit wherever no pixel is hit twice.
Lost: recovery and saturation (a pixel hit again within a few time constants fires with the full charge).

Precision: every kernel takes ``dtype`` (float32 or float64, static); floating inputs are cast to it and every
floating creator and sampler names it (``scintfibrefastsim._device``). x64 is enabled at import (64-bit integers,
keys, sort keys); only floating arrays follow ``dtype``.
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .._device import as_float, check_dtype, host, to_device
from . import sipm_pixel as SP

jax.config.update("jax_enable_x64", True)

GENERATIONS = 3
F64 = np.dtype("float64")


def bucket(n, lo=1 << 12):
    """Power-of-two shape bucket of at least ``lo``."""
    return max(lo, 1 << int(np.ceil(np.log2(max(n, 1)))))


@partial(jax.jit, static_argnames=("M", "nx", "ny", "npix", "dtype"))
def _candidates(slot, pix, t, valid, key, q_ct, M, nx, ny, npix, dtype=F64):
    """Cross-talk candidates of the given hits: [M] compacted (slot, pixel, time, parent index, valid)."""
    q_ct = as_float(q_ct, dtype)
    x, y = pix // npix, pix % npix
    nxp = jnp.stack([x - 1, x + 1, x, x], 1)
    nyp = jnp.stack([y, y, y - 1, y + 1], 1)
    ok = jnp.stack([x > 0, x + 1 < nx, y > 0, y + 1 < ny], 1) & valid[:, None]
    ok &= jax.random.uniform(key, ok.shape, dtype=dtype) < q_ct
    r, j = jnp.nonzero(ok, size=M, fill_value=0)
    n = ok.sum()
    v = jnp.arange(M) < n
    return slot[r], (nxp * npix + nyp)[r, j], t[r], r, v, n


def _gather(arr_sorted, fill, di):
    return jnp.concatenate([arr_sorted, jnp.array([fill], arr_sorted.dtype)])[di]


@partial(jax.jit, static_argnames=("L", "SL", "LL", "rounds", "npix", "dtype"))
def _solve(key_sort, t, u, parent, valid, dead, vov, tau, p1, p2, L, SL, LL, rounds, npix, dtype=F64):
    """Sort hits into pixel streams, then the fixed point over the active set.

    Streams of at most L hits go to a short table [N, L]; longer streams (rare) go to a long table [SL, LL], so a few
    long streams do not inflate every row. Returns fired, v (per hit, input order), the long-stream count and the
    longest stream; the long table overflowed if count > SL or longest > LL (caller retries with exact buckets)."""
    t, u, vov, tau, p1, p2 = (as_float(a, dtype) for a in (t, u, vov, tau, p1, p2))
    np2 = npix * npix
    N = t.shape[0]
    pad_key = jnp.iinfo(jnp.int64).max
    o = jnp.lexsort((t, key_sort))
    ks, ts, us = key_sort[o], t[o], u[o]
    real = ks != pad_key
    new = jnp.concatenate([jnp.array([True]), ks[1:] != ks[:-1]])
    start = lax.cummax(jnp.where(new, jnp.arange(N), 0), axis=0)
    pos = jnp.arange(N) - start
    nst = jnp.cumsum(new) - 1
    slen = jax.ops.segment_sum(jnp.ones(N, jnp.int64), nst, num_segments=N)[nst]
    long_ = real & (slen > L)
    short = real & ~long_
    sid = jnp.cumsum(new & short) - 1
    lid = jnp.cumsum(new & long_) - 1
    n_long = (new & long_).sum()
    max_len = jnp.max(jnp.where(real, slen, 0))
    max_long = jnp.max(jnp.where(long_, slen, 0))
    hit = jnp.arange(N)
    di_s = jnp.full((N, L), N, jnp.int64).at[jnp.where(short, sid, N), jnp.minimum(pos, L - 1)].set(hit, mode="drop")
    di_l = jnp.full((SL, LL), N, jnp.int64).at[jnp.where(long_, lid, SL), jnp.minimum(pos, LL - 1)].set(hit, mode="drop")
    dead_s = dead[ks % np2]
    tabs = [(di, _gather(ts, 0.0, di), _gather(us, 2.0, di), _gather(dead_s, True, di)) for di in (di_s, di_l)]
    inv = jnp.zeros(N, jnp.int64).at[o].set(hit)   # input index -> sorted index

    def step(last, xs):
        tt, uu, aa = xs
        v = vov * (1.0 - jnp.exp(-(tt - last) / tau))
        f = aa & (uu < p1 * (1.0 - jnp.exp(-v / p2)))
        return jnp.where(f, tt, last), (f, v)

    def scan_streams(act_sorted):
        fired_sorted, v_sorted = jnp.zeros(N + 1, bool), jnp.zeros(N + 1, dtype)
        for di, tsd, usd, deadd in tabs:
            actd = _gather(act_sorted, False, di) & ~deadd
            _, (f, v) = lax.scan(step, jnp.full(di.shape[0], -jnp.inf, dtype), (tsd.T, usd.T, actd.T))
            idx = di.T.ravel()                      # sentinel N collects the empty cells and is dropped
            fired_sorted = fired_sorted.at[idx].set(f.ravel())
            v_sorted = v_sorted.at[idx].set(v.ravel())
        return fired_sorted[:N], v_sorted[:N]

    def body(_, state):
        active, fired = state
        f_s, _ = scan_streams(active[o])
        fired = f_s[inv]
        par_ok = jnp.where(parent >= 0, active[jnp.maximum(parent, 0)] & fired[jnp.maximum(parent, 0)], True)
        return valid & par_ok, fired

    active0 = valid & (parent < 0)
    active, fired = lax.fori_loop(0, rounds, body, (active0, jnp.zeros(N, bool)))
    f_s, v_s = scan_streams(active[o])
    return f_s[inv] & active, v_s[inv], n_long, max_long, max_len


@partial(jax.jit, static_argnames=("rounds", "dtype"))
def _solve_recovered(u, parent, valid, dead_hit, vov, p1, p2, rounds, dtype=F64):
    """_solve without recovery (approximation recovery=False): every pixel fully recovered, v = vov per hit, a hit
    fires when it is active, its pixel live and u < p1 (1 - exp(-vov / p2)) (_solve's step at last = -inf); active is
    resolved through the parents (a candidate is active when its parent is active and fires). Returns fired, v."""
    u, vov, p1, p2 = (as_float(a, dtype) for a in (u, vov, p1, p2))
    ok = valid & ~dead_hit & (u < p1 * (1.0 - jnp.exp(-vov / p2)))
    par = jnp.maximum(parent, 0)
    active = lax.fori_loop(0, rounds, lambda _, a: valid & jnp.where(parent >= 0, a[par] & ok[par], True),
                           valid & (parent < 0))
    return ok & active, jnp.full(u.shape, vov, dtype)


CT_SAFETY = 1.25  # candidate buffer per generation = CT_SAFETY x expected + 8 sigma + 256 (no power-of-two rounding);
                  # overflow is flagged and the chunk redone on the host, never lost silently
STREAM_L = 8      # short-table stream length: (SiPM, pixel) streams up to L hits (nearly all of them)
LONG_SL = 256     # first-attempt long table: streams longer than STREAM_L (showers) ...
LONG_LL = 64      # ... and their length; on overflow the caller retries once with buckets of the measured count/length
LONG_CELLS_MAX = 1 << 26  # long-table cells beyond which the chunk goes to the host path instead (memory guard)

DRAWS = ("offset", "section")


@partial(jax.jit, static_argnames=("NB", "M1", "M2", "M3", "Ntot", "L", "SL", "LL", "nx", "ny", "gens", "truncate",
                                   "draws", "recovery", "dtype"))
def device_sipm(slot, t, valid, key, cum, ncol, dead, q_ct, vov, tau, p1, p2, cap,
                NB, M1, M2, M3, Ntot, L, SL, LL, nx, ny, gens=GENERATIONS, *, pixel_override=None, truncate=False,
                draws="offset", recovery=True, dtype=F64):
    """All of the SiPM stage in one jitted call, fixed shapes, no host round trip.

    slot [NB] SiPM slot per photon, t [NB], valid [NB]; cum: normalised cumulative photon map (row-major ``[nx, ny]``);
    ncol: its row length; dead [npix * npix] dead-pixel mask, npix = max(nx, ny) + 1 (``sipm_pixel.npix_of``).
    pixel_override: optional [NB] flat pixel ids (x * npix + y); -1 keeps the optical draw.
    truncate: pixel id of the GetRandom2 point by truncation (SiPMConfig.pixel_id "truncate", the map bin) instead of
    lrint (bin or bin + 1); the same random numbers are drawn either way.
    draws: "offset" (default) draws each hit's firing uniform at its position in the concatenated [Ntot] hit list
    (photons, then each candidate generation after the previous buffer), so it depends on NB and M1..M3; "section"
    draws the photon section [NB] and each candidate generation [Mg] from their own keys (and the lrint offsets as
    [NB, 2]). With "section" a hit's draws depend only on its index inside its own section, which is fixed by the
    data, so the charges are the same for any buffer sizes that hold the chunk (fixed capacities), not only the
    power-of-two buckets of device_buckets. Another realization than "offset", same distributions.
    recovery: False is the approximation of the module docstring (every pixel fully recovered: no stream tables, so
    L, SL and LL are unused and the long-stream outputs are 0); the draws are those of recovery=True.
    Returns per hit (photons first, then cross-talk candidates): slot, time, root photon index, fired, charge, pe, and
    an overflow flag (a candidate buffer filled up, or the long-stream table [SL, LL] was too small: retry with
    long_buckets(r), else rerun those inputs on the host path).
    """
    if draws not in DRAWS:
        raise ValueError(f"sipm_pixel_jax: draws must be one of {DRAWS}, got {draws!r}")
    t, cum, q_ct, vov, tau, p1, p2, cap = (as_float(a, dtype) for a in (t, cum, q_ct, vov, tau, p1, p2, cap))
    npix = max(nx, ny) + 1
    np2 = npix * npix
    kp, kx, ku, *kg = jax.random.split(key, 3 + gens)
    b_ = jnp.searchsorted(cum, jax.random.uniform(kp, (NB,), dtype=dtype), side="right")
    if draws == "section":
        h = (jax.random.uniform(kx, (NB, 2), dtype=dtype) >= 0.5).T  # leading axis NB: a hit's pair is NB-independent
    else:
        h = jax.random.uniform(kx, (2, NB), dtype=dtype) >= 0.5      # GetRandom2 + lrint (sipm_pixel.draw_pixels)
    if truncate:
        h = jnp.zeros_like(h)
    pix = (b_ // ncol + h[0]) * npix + (b_ % ncol + h[1])
    if pixel_override is not None:
        pix = jnp.where(pixel_override >= 0, pixel_override, pix)
    hs, hp, ht, hpar, hv = [slot], [pix], [t], [jnp.full(NB, -1)], [valid]
    cs, cp, ctt, cv, off = slot, pix, t, valid, 0
    over = jnp.array(False)
    for M, k in zip((M1, M2, M3)[:gens], kg):
        s2, p2_, t2, par, v2, n = _candidates(cs, cp, ctt, cv, k, q_ct, M, nx, ny, npix, dtype)
        over |= n > M
        hs.append(s2), hp.append(p2_), ht.append(t2), hpar.append(par + off), hv.append(v2)
        off += cs.shape[0]
        cs, cp, ctt, cv = s2, p2_, t2, v2
    S_, P_, T_, PAR, V_ = (jnp.concatenate(x) for x in (hs, hp, ht, hpar, hv))
    pad = Ntot - S_.shape[0]
    S_, P_, T_ = jnp.pad(S_, (0, pad)), jnp.pad(P_, (0, pad)), jnp.pad(T_, (0, pad))
    PAR, V_ = jnp.pad(PAR, (0, pad), constant_values=-1), jnp.pad(V_, (0, pad))
    if draws == "section":
        U = jnp.concatenate([jax.random.uniform(ku if g == 0 else jax.random.fold_in(ku, g), (x.shape[0],),
                                                dtype=dtype)
                             for g, x in enumerate(hs)])
        U = jnp.pad(U, (0, pad))
    else:
        U = jax.random.uniform(ku, (Ntot,), dtype=dtype)
    if recovery:
        ksort = jnp.where(V_, S_ * np2 + P_, jnp.iinfo(jnp.int64).max)
        fired, v, n_long, max_long, max_len = _solve(ksort, T_, U, PAR, V_, dead, vov, tau, p1, p2, L, SL, LL,
                                                     gens + 1, npix, dtype)
    else:
        fired, v = _solve_recovered(U, PAR, V_, dead[jnp.clip(P_, 0, np2 - 1)], vov, p1, p2, gens + 1, dtype)
        n_long = max_long = max_len = jnp.zeros((), jnp.int64)
    stream_over = (n_long > SL) | (max_long > LL)
    root = jnp.arange(Ntot)
    for _ in range(gens):
        root = jnp.where(PAR[root] >= 0, PAR[root], root)
    return {"slot": S_, "time": T_, "root": root, "fired": fired, "charge": cap * v, "pe": v / vov,
            "overflow": over | stream_over, "candidate_overflow": over, "stream_overflow": stream_over,
            "n_long_streams": n_long, "max_long_stream": max_long, "max_stream": max_len}


def long_buckets(r, min_sl=None, min_ll=None):
    """Long-table shapes (SL, LL) that fit the measured long streams of a device_sipm result (two scalar syncs), or
    None when that table would exceed LONG_CELLS_MAX (send the chunk to the host path). Lower bounds default to
    LONG_SL, LONG_LL."""
    SL = bucket(int(r["n_long_streams"]), LONG_SL if min_sl is None else min_sl)
    LL = bucket(int(r["max_long_stream"]), LONG_LL if min_ll is None else min_ll)
    return None if SL * LL > LONG_CELLS_MAX else (SL, LL)


def truncate_of(cfg):
    """True for the "truncate" pixel-id rule, False for "lrint"; anything else raises."""
    pid = getattr(cfg, "pixel_id", "lrint")
    if pid not in SP.PIXEL_IDS:
        raise ValueError(f"sipm_pixel_jax: pixel_id must be one of {SP.PIXEL_IDS}, got {pid!r}")
    return pid == "truncate"


def run_device_sipm(args, cfg, *, pixel_override=None, draws="offset", recovery=True, dtype=F64, tables=None,
                    device=None):
    """device_sipm with the default long table, retried once with measured buckets on a stream overflow.
    tables: (L, SL, LL) first-attempt stream tables (default STREAM_L, LONG_SL, LONG_LL, read at call time).
    recovery: False runs the approximation without recovery (device_sipm; no stream overflow, so no retry).
    device: the kernel to call (default device_sipm with this dtype); a caller's own wrapper binds its dtype
    and receives only (*args, L, SL, LL, nx, ny, pixel_override=..., [truncate=, draws=, recovery=])."""
    kw = {"truncate": True} if truncate_of(cfg) else {}    # lrint: the same call (and compile-cache key) as before
    if draws != "offset":
        kw["draws"] = draws
    if not recovery:
        kw["recovery"] = False
    if device is None:
        device = partial(device_sipm, dtype=check_dtype(dtype))
    L, SL, LL = tables or (STREAM_L, LONG_SL, LONG_LL)
    r = device(*args, L, SL, LL, cfg.n_pixels_x, cfg.n_pixels_y, pixel_override=pixel_override, **kw)
    if bool(r["stream_overflow"]):
        b = long_buckets(r, SL, LL)
        if b is not None:
            r = device(*args, L, *b, cfg.n_pixels_x, cfg.n_pixels_y, pixel_override=pixel_override, **kw)
    return r


def device_buckets(n_photons, cfg, NB=None):
    """Static shapes for device_sipm from the photon count only (no data-dependent host sync); NB: a fixed photon
    capacity (>= n_photons) instead of the power-of-two bucket (the candidate buffers follow from NB)."""
    q_ct = SP.q_crosstalk(cfg)
    if NB is not None and NB < n_photons:
        raise ValueError(f"sipm_pixel_jax: photon capacity {NB} < {n_photons} photons")
    NB = bucket(n_photons) if NB is None else int(NB)
    Ms, prev = [], NB
    for _ in range(GENERATIONS):
        mu = 4 * q_ct * prev
        M = int(CT_SAFETY * mu + 8 * np.sqrt(mu) + 256)
        M = (M + 255) // 256 * 256
        Ms.append(M)
        prev = M
    Ntot = (NB + sum(Ms) + 1023) // 1024 * 1024
    return NB, Ms, Ntot, q_ct


def dead_mask(cfg):
    """Flat [npix * npix] dead-pixel mask of the configuration's inactive pixels."""
    npix = SP.npix_of(cfg)
    dead = np.zeros(npix * npix, bool)
    for x, y in cfg.inactive:
        dead[x * npix + y] = True
    return dead


def photon_cdf(pmap, dtype=F64):
    """Normalised cumulative photon map on the device (device_sipm's ``cum``)."""
    return to_device(np.cumsum(pmap.ravel()) / pmap.sum(), dtype)


def _channel_labels(chans, name):
    labels = np.asarray(chans)
    if labels.ndim != 1 or (labels.size and (labels.dtype.kind not in "iu" or
            np.any(labels < 0) or np.any(labels > np.iinfo(np.int64).max))):
        raise ValueError(f"sipm_pixel_jax: {name} must be one-dimensional nonnegative integer labels")
    return labels


def validate(cfg):
    """Refuse configurations the twin does not cover or cannot run (traps, bad grids, bad rates)."""
    if not np.isfinite(cfg.thermal_rate) or cfg.thermal_rate < 0:
        raise ValueError("sipm_pixel_jax: thermal_rate must be finite and nonnegative")
    if cfg.trap0_prob != 0 or cfg.trap1_prob != 0:
        raise NotImplementedError("sipm_pixel_jax: trap afterpulses are not in the twin")
    for n in (cfg.n_pixels_x, cfg.n_pixels_y):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("sipm_pixel_jax: pixel dimensions must be positive integers")
    npix = SP.npix_of(cfg)
    inactive = np.asarray(cfg.inactive)
    if inactive.size and (inactive.ndim != 2 or inactive.shape[1] != 2 or inactive.dtype.kind not in "iu" or
                          np.any(inactive < 0) or np.any(inactive >= npix)):
        raise ValueError(f"sipm_pixel_jax: inactive pixels must be integer pairs in 0..{npix - 1}")


def simulate(chan, time, photon, pmap, cfg, rng, key, t_end=1e5, max_photons=1 << 23,
             *, t_start=0.0, thermal_chans=None, dtype=F64, host_fallback=None, run=None, recovery=True):
    """JAX equivalent of sipm_pixel.simulate, with opt-in thermal noise and no traps.

    thermal_chans must list every eligible channel label once, including labels without photons. Thermal attempts are
    generated on the host and share device recovery/cross-talk with optical hits. Returns the same dict (host arrays,
    float64); dark hits and their descendants have photon id -1. Chunks that overflow are redone with
    ``host_fallback`` (default ``sipm_pixel.simulate``, the same signature) and the same rng, only when thermal_rate
    is zero. run: the device call per chunk, ``run(args, cfg)`` or ``run(args, cfg, pixel_override=...)`` (default
    ``run_device_sipm`` in ``dtype``; a caller's own run applies its dtype itself).
    recovery: False is the approximation without recovery (module docstring); ``run`` then also receives
    ``recovery=False``. Only a cross-talk candidate overflow can then send a chunk to ``host_fallback``, which runs its
    own model (the NumPy pixel model by default, with recovery).
    """
    dtype = check_dtype(dtype)
    fallback = host_fallback or SP.simulate
    if run is None:
        run = partial(run_device_sipm, dtype=dtype)
    validate(cfg)
    SP.check_map(pmap, cfg)
    if not (np.isfinite(t_start) and np.isfinite(t_end) and 0 <= t_start <= t_end):
        raise ValueError("sipm_pixel_jax: require finite 0 <= t_start <= t_end")
    npix = SP.npix_of(cfg)
    chan, time, photon = _channel_labels(chan, "chan"), np.asarray(time, float), np.asarray(photon)
    if time.ndim != 1 or photon.ndim != 1 or len(chan) != len(time) or len(chan) != len(photon):
        raise ValueError("sipm_pixel_jax: chan, time and photon must have matching one-dimensional shapes")
    if not np.all(np.isfinite(time)):
        raise ValueError("sipm_pixel_jax: photon times must be finite")
    keep = time <= t_end
    chan, time, photon = chan[keep], time[keep], photon[keep]
    pixels = None
    if cfg.thermal_rate > 0:
        if thermal_chans is None:
            raise ValueError("sipm_pixel_jax: positive thermal_rate requires explicit thermal_chans")
        labels = _channel_labels(thermal_chans, "thermal_chans")
        if not labels.size or len(np.unique(labels)) != len(labels):
            raise ValueError("sipm_pixel_jax: thermal_chans must be nonempty and unique")
        p_fire = cfg.p_fire(cfg.overvoltage)
        if not np.isfinite(p_fire) or not 0 < p_fire <= 1:
            raise ValueError("sipm_pixel_jax: thermal noise requires a finite firing probability in (0, 1]")
        lam = cfg.thermal_rate / p_fire * (t_end - t_start)
        if not np.isfinite(lam):
            raise ValueError("sipm_pixel_jax: thermal Poisson mean must be finite")
        counts = rng.poisson(lam, len(labels))
        dark_chan = np.repeat(labels.astype(np.int64), counts)
        ndark = len(dark_chan)
        dark_time = t_start + (t_end - t_start) * rng.random(ndark)
        dark_pix = rng.integers(0, cfg.n_pixels_x, ndark) * npix + rng.integers(0, cfg.n_pixels_y, ndark)
        pixels = np.r_[np.full(len(chan), -1, np.int64), dark_pix]
        chan = np.r_[chan.astype(np.int64), dark_chan]
        time = np.r_[time, dark_time]
        photon = np.r_[photon.astype(np.int64), np.full(ndark, -1, np.int64)]
    o = np.argsort(chan, kind="stable")
    chan, time, photon = chan[o], time[o], photon[o]
    if pixels is not None:
        pixels = pixels[o]
    dead_d = jnp.asarray(dead_mask(cfg))
    cum = photon_cdf(pmap, dtype)
    bounds = np.flatnonzero(np.r_[True, chan[1:] != chan[:-1]])
    cuts = [0]
    while cuts[-1] < len(chan):
        j = int(np.searchsorted(bounds, cuts[-1] + max_photons, side="right")) - 1
        nxt = int(bounds[j]) if j < len(bounds) and bounds[j] > cuts[-1] else len(chan)
        cuts.append(nxt if nxt > cuts[-1] else len(chan))
    outs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        n = b - a
        NB, Ms, Ntot, q_ct = device_buckets(n, cfg)
        uc, slot_np = np.unique(chan[a:b], return_inverse=True)
        key, sub = jax.random.split(key)
        args = (jnp.asarray(np.pad(slot_np.ravel(), (0, NB - n))), to_device(np.pad(time[a:b], (0, NB - n)), dtype),
                jnp.arange(NB) < n, sub, cum, pmap.shape[1], dead_d, q_ct, cfg.overvoltage,
                cfg.time_constant, cfg.p1, cfg.p2, cfg.capacitance, NB, *Ms, Ntot)
        rkw = {} if recovery else {"recovery": False}
        if pixels is None:
            r = run(args, cfg, **rkw)
        else:
            override = jnp.asarray(np.pad(pixels[a:b], (0, NB - n), constant_values=-1))
            r = run(args, cfg, pixel_override=override, **rkw)
        if bool(r["overflow"]):
            if pixels is not None:
                raise RuntimeError("sipm_pixel_jax: thermal device overflow; host fallback cannot preserve dark pixels")
            outs.append(fallback(chan[a:b], time[a:b], photon[a:b], pmap, cfg, rng, t_end=t_end))
            continue
        f = np.asarray(r["fired"])
        idx = np.flatnonzero(f)
        rt = np.asarray(r["root"])[idx]
        outs.append({"chan": uc[np.asarray(r["slot"])[idx]], "time": host(r["time"])[idx],
                     "charge": host(r["charge"])[idx], "pe": host(r["pe"])[idx],
                     "photon": photon[a:b][np.minimum(rt, n - 1)]})
    if not outs:
        return {k: np.zeros(0) for k in ("chan", "time", "charge", "pe", "photon")}
    out = {k: np.concatenate([o_[k] for o_ in outs]) for k in outs[0]}
    o = np.lexsort((out["time"], out["chan"]))
    return {k: a_[o] for k, a_ in out.items()}
