"""JAX twin of ``readout``: the per-channel window / dead-time / threshold readout on the device, fixed shapes.

Hits are sorted by (channel, time) with a stable sort (``readout.readout``'s order), then one ``lax.scan`` carries
each channel's window end, dead-period end and running record charge: the same decisions, in the same order and
dtype, as the NumPy reference (record charges are summed in time order in both). Outputs have the length of the
input (records padded); :func:`compact` turns them into the NumPy reference's dict.

Precision: ``dtype`` float32 or float64 (static) for times and charges; x64 is enabled at import (int64 ids).
The expected-mode companions are ``readout.expected_rates`` and ``readout.threshold_probability`` (they accept JAX
arrays), jitted here as :func:`expected_rates` and :func:`threshold_probability`.
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from . import readout as _ref
from .readout import ReadoutConfig

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")


@partial(jax.jit, static_argnames=("window", "dead_time", "threshold", "paralysable", "zero_suppress", "dtype"))
def _readout(chan, time, charge, window, dead_time, threshold, paralysable, zero_suppress, dtype):
    H = chan.shape[0]
    time, charge = time.astype(dtype), charge.astype(dtype)
    W, D = jnp.asarray(window, dtype), jnp.asarray(dead_time, dtype)
    c, t, order = jax.lax.sort((chan, time, jnp.arange(H)), num_keys=2, is_stable=True)
    q = charge[order]
    ninf = jnp.asarray(-jnp.inf, dtype)

    def step(carry, x):
        prev, oe, de, nrec, cur, acc = carry
        ci, ti, qi = x
        fresh = ci != prev
        oe = jnp.where(fresh, ninf, oe)
        de = jnp.where(fresh, ninf, de)
        merge = ti < oe
        lost = ~merge & (ti < de)
        new = ~merge & ~lost
        if paralysable:
            de = jnp.where(lost, jnp.maximum(de, ti + D), de)
        cur = jnp.where(new, nrec, cur)
        nrec = nrec + new.astype(nrec.dtype)
        oe = jnp.where(new, ti + W, oe)
        de = jnp.where(new, ti + W + D, de)
        acc = jnp.where(new, qi, jnp.where(merge, acc + qi, acc))
        return (ci, oe, de, nrec, cur, acc), (jnp.where(lost, -1, cur), new, acc)

    init = (jnp.asarray(-1, c.dtype) if H == 0 else c[0] - 1, ninf, ninf, jnp.asarray(0, jnp.int64),
            jnp.asarray(-1, jnp.int64), jnp.asarray(0, dtype))
    (_, _, _, nrec, _, _), (rec, new, acc) = jax.lax.scan(step, init, (c, t, q))
    pos = jnp.nonzero(new, size=H, fill_value=H)[0]                  # opening hit of record r (sorted position)
    nxt = jnp.concatenate([pos[1:], jnp.full((1,), H, pos.dtype)])
    r = jnp.arange(H)
    exists = r < nrec
    rq = jnp.where(exists, acc[jnp.clip(nxt - 1, 0, H - 1)], 0)       # running charge before the next record opens
    rn = jax.ops.segment_sum(jnp.ones(H, jnp.int64), jnp.where(rec >= 0, rec, H), num_segments=H + 1)[:H]
    pc = jnp.clip(pos, 0, H - 1)
    above = rq >= jnp.asarray(threshold, dtype)
    valid = exists & (above | (not zero_suppress))
    newid = jnp.where(valid, jnp.cumsum(valid) - 1, -1)
    hrec_sorted = jnp.where(rec >= 0, newid[jnp.clip(rec, 0, H - 1)], -1)
    hit_record = jnp.zeros(H, jnp.int64).at[order].set(hrec_sorted)
    hit_lost = jnp.zeros(H, bool).at[order].set(rec < 0)
    return {"chan": c[pc], "time": t[pc], "charge": rq, "n_hits": rn, "above": above, "valid": valid,
            "hit_record": hit_record, "hit_lost": hit_lost}


def readout(chan, time, charge, cfg: ReadoutConfig, dtype=F64):
    """Device readout of hits (``readout.readout`` arguments): a dict of device arrays of the input length; per-record
    fields are valid where ``valid`` (record order; with zero suppression the suppressed records leave gaps, so take
    the valid entries, e.g. with :func:`compact`)."""
    dtype = _ref._check_dtype(dtype)
    chan = jnp.asarray(np.asarray(chan, np.int64))
    if chan.shape[0] == 0:
        e = np.zeros(0)
        return {"chan": e.astype(np.int64), "time": e.astype(dtype), "charge": e.astype(dtype),
                "n_hits": e.astype(np.int64), "above": e.astype(bool), "valid": e.astype(bool),
                "hit_record": e.astype(np.int64), "hit_lost": e.astype(bool)}
    return _readout(chan, jnp.asarray(time), jnp.asarray(charge), float(cfg.window), float(cfg.dead_time),
                    float(cfg.threshold), bool(cfg.paralysable), bool(cfg.zero_suppress), dtype)


def compact(out):
    """Host dict in the form of ``readout.readout``: the valid records in order, and the per-hit fields."""
    out = {k: np.asarray(v) for k, v in out.items()}
    v = out.pop("valid")
    rec = {k: out[k][v] for k in ("chan", "time", "charge", "n_hits", "above")}
    rec["hit_record"], rec["hit_lost"] = out["hit_record"], out["hit_lost"]
    return rec


@partial(jax.jit, static_argnames=("cfg",))
def expected_rates(rate, cfg: ReadoutConfig):
    """Jitted ``readout.expected_rates`` (``cfg`` static)."""
    return _ref.expected_rates(rate, cfg)


@partial(jax.jit, static_argnames=("threshold",))
def threshold_probability(mu, threshold):
    """Jitted ``readout.threshold_probability`` (``threshold`` static)."""
    return _ref.threshold_probability(mu, threshold)
