"""Generic per-channel readout (NumPy reference): integration window, dead time, threshold and zero suppression.

Input: hits ``(chan, time, charge)`` of any photosensor (charge in any unit, e.g. PE). Per channel, in time order:

* a hit on a **live** channel opens a record at its time ``t0``; every later hit with ``t < t0 + window`` is merged
  into it (charges summed in time order);
* after the window the channel is **dead** until ``t0 + window + dead_time``; hits in that interval are lost. With
  ``paralysable=True`` each lost hit extends the dead period to at least ``t_hit + dead_time`` (the channel comes
  back only after a quiet ``dead_time``); with ``paralysable=False`` (non-paralysable) the dead period is fixed.
  ``dead_time = 0`` gives back-to-back windows;
* the first hit at or after the end of the dead period opens the next record (a hit exactly at ``t0 + window`` is
  lost when ``dead_time > 0``; with ``window = 0`` every hit opens its own record or is lost, even at equal times);
* a record is **above threshold** if its summed charge is ``>= threshold``; with ``zero_suppress=True`` only records
  above threshold are returned.

Expected-mode companions (deterministic): :func:`expected_rates` gives, for a Poisson hit rate ``r`` on one channel,
the record rate and the merged and lost hit fractions (renewal cycle = gap to the opening hit + window + dead
period):

* non-paralysable: records ``r / (1 + r (W + D))``, lost fraction ``r D / (1 + r (W + D))``;
* paralysable: records ``r / (r W + exp(r D))``, lost fraction ``(exp(r D) - 1) / (r W + exp(r D))``
  (the dead period ends at the first gap of length ``D``);

and :func:`threshold_probability` the probability that a Poisson(``mu``) charge passes the threshold.

Every value is a parameter (``ReadoutConfig``); experiment values belong to the experiment layer. Not modelled:
pre-window "zombie" retriggering, board-level dead time (pass a board id as ``chan`` for that) and noise. The JAX twin
is ``readout_jax``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

F64 = np.dtype("float64")


@dataclass(frozen=True)
class ReadoutConfig:
    """Integration ``window`` [ns] opened by the first hit on a live channel, ``dead_time`` [ns] after the window
    (0: none), record ``threshold`` (charge units of the hits), ``paralysable`` dead time and ``zero_suppress``
    (return only records above threshold)."""

    window: float
    dead_time: float
    threshold: float
    paralysable: bool = False
    zero_suppress: bool = True

    def __post_init__(self):
        if not (self.window >= 0 and self.dead_time >= 0):
            raise ValueError("readout window and dead time must be >= 0")
        if not math.isfinite(self.threshold):
            raise ValueError("readout threshold must be finite")


def _check_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), F64):
        raise ValueError(f"readout dtype must be float32 or float64, got {dtype}")
    return dtype


def readout(chan, time, charge, cfg: ReadoutConfig, dtype=F64):
    """Records of hits ``chan [H]`` (int), ``time [H]`` (ns), ``charge [H]`` (module docstring), in ``dtype``.

    Returns a dict:

    * per record (sorted by channel, then time): ``chan``, ``time`` (first hit), ``charge`` (sum), ``n_hits``,
      ``above`` (charge >= threshold); only records above threshold if ``cfg.zero_suppress``;
    * per input hit (input order): ``hit_record`` (index of its returned record, -1 if lost or suppressed) and
      ``hit_lost`` (lost to dead time).
    """
    dtype = _check_dtype(dtype)
    chan = np.asarray(chan, np.int64)
    time = np.asarray(time).astype(dtype)
    charge = np.asarray(charge).astype(dtype)
    H = len(chan)
    if not (len(time) == H and len(charge) == H):
        raise ValueError("chan, time and charge must have the same length")
    W, D = dtype.type(cfg.window), dtype.type(cfg.dead_time)
    order = np.lexsort((time, chan))
    c, t, q = chan[order], time[order], charge[order]
    u, start, cnt = np.unique(c, return_index=True, return_counts=True)
    by_cnt = np.argsort(-cnt, kind="stable")             # active channels form a prefix at every rank
    start, cnt = start[by_cnt], cnt[by_cnt]
    S = len(u)
    open_end = np.full(S, -np.inf, dtype)
    dead_end = np.full(S, -np.inf, dtype)
    cur = np.full(S, -1, np.int64)                       # current record (in opening order) per channel slot
    rec_sorted = np.full(H, -1, np.int64)                # record of each sorted hit (-1: lost)
    opener = np.zeros(H, bool)
    n_open = 0
    for k in range(int(cnt.max()) if S else 0):
        n = int((cnt > k).sum())
        idx = start[:n] + k
        tk = t[idx]
        merge = tk < open_end[:n]
        lost = ~merge & (tk < dead_end[:n])
        new = ~merge & ~lost
        if cfg.paralysable:
            dead_end[:n] = np.where(lost, np.maximum(dead_end[:n], tk + D), dead_end[:n])
        slots = np.flatnonzero(new)
        cur[slots] = n_open + np.arange(len(slots))
        n_open += len(slots)
        open_end[slots] = tk[slots] + W
        dead_end[slots] = tk[slots] + W + D
        opener[idx[slots]] = True
        rec_sorted[idx] = np.where(lost, -1, cur[:n])
    # records in (channel, time) order: the sorted position of their opening hit
    first = np.flatnonzero(opener)
    rank = np.empty(n_open, np.int64)
    rank[rec_sorted[first]] = np.arange(n_open)
    rec_sorted = np.where(rec_sorted >= 0, rank[np.maximum(rec_sorted, 0)], -1)
    rc, rt = c[first], t[first]
    rq = np.zeros(n_open, dtype)
    rn = np.zeros(n_open, np.int64)
    kept = rec_sorted >= 0
    np.add.at(rq, rec_sorted[kept], q[kept])             # unbuffered, in sorted (time) order
    np.add.at(rn, rec_sorted[kept], 1)
    above = rq >= dtype.type(cfg.threshold)
    keep = above if cfg.zero_suppress else np.ones(n_open, bool)
    newid = np.where(keep, np.cumsum(keep) - 1, -1)
    hit_record = np.full(H, -1, np.int64)
    hit_lost = np.zeros(H, bool)
    hit_record[order] = np.where(kept, newid[np.maximum(rec_sorted, 0)], -1)
    hit_lost[order] = ~kept
    return {"chan": rc[keep], "time": rt[keep], "charge": rq[keep], "n_hits": rn[keep], "above": above[keep],
            "hit_record": hit_record, "hit_lost": hit_lost}


def expected_rates(rate, cfg: ReadoutConfig):
    """For Poisson hits at ``rate`` [1/ns] on one channel: ``(record_rate, merged_fraction, lost_fraction)``; the
    fractions are of all hits (opening hits are the rest). NumPy or JAX arrays (module docstring)."""
    xp = _xp(rate)
    r, W, D = rate, cfg.window, cfg.dead_time
    if cfg.paralysable:
        lost = xp.expm1(r * D)                           # exp(r D) - 1 without cancellation at small r D
        hits_per_cycle = r * W + 1.0 + lost
    else:
        hits_per_cycle = 1.0 + r * (W + D)
        lost = r * D
    return r / hits_per_cycle, r * W / hits_per_cycle, lost / hits_per_cycle


def threshold_probability(mu, threshold):
    """P(N >= threshold) for N ~ Poisson(``mu``): ``1 - sum_{k < ceil(threshold)} exp(-mu) mu^k / k!`` (a finite
    sum, ``threshold`` a Python number). NumPy or JAX arrays."""
    xp = _xp(mu)
    K = max(int(math.ceil(threshold)), 0)
    term = xp.exp(-mu)
    cdf = xp.zeros_like(term)
    for k in range(K):
        cdf = cdf + term
        term = term * mu / (k + 1)
    return 1.0 - cdf


def _xp(*xs):
    for x in xs:
        if type(x).__module__.split(".")[0] in ("jax", "jaxlib"):
            import jax.numpy as jnp
            return jnp
    return np
