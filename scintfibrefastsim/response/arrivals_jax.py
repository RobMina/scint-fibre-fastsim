"""JAX twin of ``arrivals.substep_photons``: the substep loop of the stochastic photon stage on the device, fixed shapes.

The rows and their per-substep photon numbers come from the host (``arrivals`` module docstring: one draw per row and
source). On the device, per chunk of rows padded to a power-of-two bucket:

* kernel A: expand rows to substeps, position and time per substep, scintillator / fibre membership, the three
  lookup bins, arrival probability x yield factor, and Binomial(n, p) arrivals per substep and source;
* kernel B: one entry per arrival (repeat with a padded total length): the delay draw from the bin's cumulative
  weights (the three tables are stacked into one [N, D] int32 array, offset per source) and the arrival time.

``substep_photons`` moves only the arrival total to the host between the kernels (to size kernel B);
``device_photons`` sizes kernel B from the expected count instead and leaves the arrivals on the device.
Tables with a nonzero fibre decay time are refused (the twin has no emission draw).

Substep stride (opt-in approximation, ``DeviceTable(..., stride=M)``): kernel A takes groups of M consecutive substeps
of a row as one substep at the group's centre, with M times the photon numbers (the last group of a row takes the
remainder, so every row keeps its photon total). Kernel A then handles about M times fewer substeps; the photons'
emission points along the step are quantised to M substep lengths (table bins, scintillator / fibre membership and
emission time taken at the group centre). M = 1 (the default) is the exact substep loop, the same compiled program.

Draws: kernel A's Binomial(n, p) is ``jax.random.binomial`` by default (``binomial="jax"``). That sampler's draws
depend on the array's size and contents: its rejection loop (BTRS, used where n min(p, 1 - p) > 10) runs until every
element of the array is accepted and keeps each element's last acceptance, so an element accepted early is redrawn
while others still run, and a larger substep buffer SB (more padding) changes the draws of the same substeps.
``binomial="stable"`` (opt-in, a different random stream with the same law; every driver takes it) draws each element
with its own key under ``vmap``, which keeps the first acceptance: a substep's arrivals depend only on the key, its
position and its (n, p), not on SB (``draws_jax.stable_binomial``). Kernel B's delay draws are uniforms, which do
not depend on the buffer size with ``jax_threefry_partitionable`` (the JAX default).

Precision: ``DeviceTable(L, dtype)`` holds the table in the device float, and every kernel takes ``dtype``
(float32 or float64, static) for its floating creators, samplers and inputs (``scintfibrefastsim._device``). No
matmuls (no TF32 concern). x64 is enabled at import (64-bit integers and indices).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from .._device import as_float, check_dtype, host, to_device
from ..draws_jax import stable_binomial  # noqa: F401  (kernel A's binomial="stable"; re-exported)
from .arrivals import COUNTS, ORDER, ROW_KEYS, STRIP_CONSTANTS, TABLES, strip_constants  # noqa: F401

jax.config.update("jax_enable_x64", True)

MIN_BUCKET = 1 << 12
F64 = np.dtype("float64")
BINOMIALS = ("jax", "stable")    # kernel A's Binomial sampler: jax.random.binomial (default), or stable_binomial


def bucket(n):
    """Power-of-two shape bucket of at least MIN_BUCKET."""
    return max(MIN_BUCKET, 1 << int(np.ceil(np.log2(max(n, 1)))))


class StaticDict(dict):
    """Hashable dict (a static jit argument), e.g. the bin counts per variable."""

    def __hash__(self):
        return hash(tuple(sorted(self.items())))


def _static_order(order):
    return tuple((k, tuple(order[k])) for k in TABLES)


class DeviceTable:
    """A photon table on the device: constants, bin edges, stacked probabilities and cumulative delay weights, in
    ``dtype`` (float32 or float64)."""

    def __init__(self, L, dtype=F64, order=ORDER, stride=1):
        if L.fiber_decay_time != 0:
            raise NotImplementedError("arrivals_jax assumes zero fibre decay time")
        try:
            ok = not isinstance(stride, bool) and int(stride) == stride and stride >= 1
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"stride must be a positive integer, not {stride!r}")
        self.stride = int(stride)               # kernel A substep groups (module docstring); 1: the exact loop
        self.dtype = dtype = check_dtype(dtype)
        self.L = L
        T = [L.tables[k] for k in TABLES]
        D = max(t.delays.shape[1] for t in T)
        cum = [np.pad(np.cumsum(t.delays.astype(np.int32), axis=1), ((0, 0), (0, D - t.delays.shape[1])), mode="edge")
               for t in T]
        self.offsets = tuple(int(x) for x in np.r_[0, np.cumsum([len(t.prob) for t in T])[:-1]])
        self.cum = jnp.asarray(np.vstack(cum))
        self.prob = to_device(np.concatenate([t.prob for t in T]).astype(dtype), dtype)
        self.dsum = to_device(np.concatenate([t.delay_sum for t in T]).astype(dtype), dtype)
        self.edges = {k: to_device(np.asarray(v), dtype) for k, v in L.edges.items()}
        self.p_typical = 2.0 * float(L.tables["scint"].prob.mean())  # buffer estimate for device_photons (x2 margin)
        self.nb = StaticDict({k: len(v) - 1 for k, v in L.edges.items()})
        self.const = strip_constants(L)
        self.order = _static_order(order)


def kernel_substeps(nsub, stride=1):
    """Kernel A substeps per row: nsub, or ceil(nsub / stride) with a substep stride."""
    nsub = np.asarray(nsub)
    return nsub if stride == 1 else (nsub + stride - 1) // stride


def _stride_kw(dt):
    """kernel_a's stride argument of a table: none at stride 1 (the call as before the option)."""
    stride = getattr(dt, "stride", 1)
    return {} if stride == 1 else {"stride": stride}


def row_value(rows, k):
    """Per-row array k; rows without an attenuation shift (mu) get zeros."""
    return rows[k] if k in rows else np.zeros(len(rows["nsub"]))


def find_bin(edges, v):
    """The first i with edges[i] <= v <= edges[i+1] (both inclusive); -1 if outside (``arrivals.find_bin``)."""
    i = jnp.searchsorted(edges, v, side="left")
    i = jnp.where(v == edges[0], 1, i)
    return jnp.where((i >= 1) & (i <= edges.shape[0] - 1), i - 1, -1)


def _flat(b, nb, names):
    out = jnp.zeros_like(b[names[0]])
    ok = jnp.ones(out.shape, bool)
    for k in names:
        out = out * nb[k] + b[k]
        ok &= b[k] >= 0
    return out, ok


@partial(jax.jit, static_argnames=("SB", "nb", "const", "offsets", "order", "dtype", "binomial", "stride"))
def kernel_a(rows, key, edges, prob, SB, nb, const, offsets, order=_static_order(ORDER), dtype=F64, binomial="jax",
             stride=1):
    """Rows (padded) -> per substep: arrivals per source [SB, 3], their table bins [SB, 3], times [SB], row ids [SB].
    ``binomial``: "jax" (default, jax.random.binomial: the draws depend on SB) or "stable" (``stable_binomial``: a
    substep's arrivals do not depend on SB; a different random stream). ``stride``: substeps per kernel substep
    (module docstring; SB then counts ``kernel_substeps``)."""
    if binomial not in BINOMIALS:
        raise ValueError(f"binomial must be one of {BINOMIALS}, not {binomial!r}")
    rows = {k: as_float(v, dtype) for k, v in rows.items()}
    edges = {k: as_float(v, dtype) for k, v in edges.items()}
    prob = as_float(prob, dtype)
    hT, hW, hL, fsep, hrx, hry, frad, crad = const
    R = rows["nsub"].shape[0]
    if stride == 1:
        ri = jnp.repeat(jnp.arange(R), rows["nsub"], total_repeat_length=SB)
        first = jnp.cumsum(rows["nsub"]) - rows["nsub"]
        k = jnp.arange(SB) - first[ri]
        valid = jnp.arange(SB) < rows["nsub"].sum()
        frac = (k.astype(dtype) + 0.5) / rows["nsub"][ri]
    else:                     # groups of `stride` substeps: centre of the group, photon numbers x its length
        nsc = (rows["nsub"] + stride - 1) // stride
        ri = jnp.repeat(jnp.arange(R), nsc, total_repeat_length=SB)
        first = jnp.cumsum(nsc) - nsc
        k = jnp.arange(SB) - first[ri]
        valid = jnp.arange(SB) < nsc.sum()
        mult = jnp.clip(rows["nsub"][ri] - k * stride, 0, stride)
        frac = (k.astype(dtype) * stride + mult.astype(dtype) / 2) / rows["nsub"][ri]
    p = rows["s"][ri] + rows["d"][ri] * frac[:, None]
    t = rows["t0"][ri] + (rows["t1"][ri] - rows["t0"][ri]) * frac
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ax, ay = jnp.abs(x), jnp.abs(y)
    insc = (ax < hT) & (ay < hW) & (jnp.abs(z) < hL)
    insc &= (ax / hrx) ** 2 + ((ay - fsep / 2) / hry) ** 2 >= 1.0
    cx, cy = hT - crad, hW - crad
    insc &= ~((ax > cx) & (ay > cy) & (jnp.hypot(ax - cx, ay - cy) > crad))
    r0, r1 = jnp.hypot(x, y + fsep / 2), jnp.hypot(x, y - fsep / 2)
    in0, in1 = r0 <= frad, r1 <= frad
    ry = jnp.where(in1, y - fsep / 2, y + fsep / 2)
    r = jnp.where(in1, r1, r0)
    dx, dy = rows["d"][ri, 0], rows["d"][ri, 1]
    norm = jnp.hypot(dx, dy) * r
    phi = jnp.where(norm > 0, jnp.arccos(jnp.clip((dx * x + dy * ry) / jnp.where(norm > 0, norm, 1.0), -1.0, 1.0)), 0.0)
    infb = (jnp.abs(z) < hL) & (in0 | in1) & ~insc
    b = {"x": find_bin(edges["x"], ax), "y": find_bin(edges["y"], y), "z": find_bin(edges["z"], z),
         "beta": find_bin(edges["beta"], rows["beta"][ri]), "theta": find_bin(edges["theta"], rows["theta"][ri]),
         "phi": find_bin(edges["phi"], phi), "r": find_bin(edges["r"], r)}
    member = {"scint": insc, "ckscint": insc, "ckfiber": infb}
    cols = []
    for name, names in order:
        flat, ok = _flat(b, nb, names)
        cols.append(jnp.where(member[name] & ok, flat, -1))
    bins = jnp.stack(cols, 1)
    n = jnp.stack([rows[c][ri] for c in COUNTS], 1)
    if stride != 1:
        n = n * mult[:, None]
    gbin = jnp.where(bins >= 0, bins + jnp.asarray(offsets)[None, :], 0)
    pr = jnp.minimum(prob[gbin] * (rows["dev"][ri] * jnp.exp(-rows["mu"][ri] * z))[:, None], 1.0)
    n = jnp.where((bins >= 0) & valid[:, None], n, 0)
    if binomial == "stable":
        narr = stable_binomial(key, n.astype(dtype), pr, dtype=dtype).astype(jnp.int64)
    else:
        narr = jax.random.binomial(key, n.astype(dtype), pr, dtype=dtype).astype(jnp.int64)
    narr = jnp.where(n > 0, narr, 0)
    return narr, gbin, t, ri


@partial(jax.jit, static_argnames=("AB", "dtype"))
def kernel_b(narr, gbin, t, ri, key, cum, dsum, AB, dtype=F64):
    """One entry per arrival: substep, delay draw, time; plus the validity mask of the padded tail."""
    t, dsum = as_float(t, dtype), as_float(dsum, dtype)
    flat = jnp.repeat(jnp.arange(narr.size), narr.ravel(), total_repeat_length=AB)
    valid = jnp.arange(AB) < narr.sum()
    sub = flat // 3
    g = gbin.ravel()[flat]
    thr = jax.random.uniform(key, (AB,), dtype=dtype) * dsum[g]
    delay = (cum[g] < thr[:, None]).sum(axis=1)
    return t[sub] + delay, ri[sub], valid


def pad_rows(rows, a, b, RB, dtype):
    """Rows a:b padded to RB rows, on the device (floats in dtype); padded rows have 0 substeps."""
    pad = RB - (b - a)
    chunk = {k: to_device(np.pad(rows[k][a:b], ((0, pad), (0, 0))), dtype) for k in ("s", "d")}
    for k in ROW_KEYS:
        chunk[k] = to_device(np.pad(row_value(rows, k)[a:b], (0, pad)), dtype)
    chunk["nsub"] = jnp.asarray(np.pad(rows["nsub"][a:b], (0, pad)))
    return chunk


def substep_photons(dt, rows, key, max_sub=1 << 22, binomial="jax"):
    """JAX equivalent of arrivals.substep_photons(L, rows, rng): (step, chan, time) host arrays (time float64)."""
    dtype = dt.dtype
    nsub = rows["nsub"]
    starts = np.r_[0, np.cumsum(nsub)]
    cuts = [0]
    while cuts[-1] < len(nsub):
        nxt = int(np.searchsorted(starts, starts[cuts[-1]] + max_sub, side="right")) - 1
        cuts.append(max(nxt, cuts[-1] + 1))
    out_s, out_c, out_t = [], [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        chunk = pad_rows(rows, a, b, bucket(b - a), dtype)
        SB = bucket(int(kernel_substeps(nsub[a:b], getattr(dt, "stride", 1)).sum()))
        key, ka, kb = jax.random.split(key, 3)
        narr, gbin, t, ri = kernel_a(chunk, ka, dt.edges, dt.prob, SB, dt.nb, dt.const, dt.offsets, dt.order,
                                     dtype=dtype, binomial=binomial, **_stride_kw(dt))
        total = int(narr.sum())
        if total == 0:
            continue
        tt, rr, valid = kernel_b(narr, gbin, t, ri, kb, dt.cum, dt.dsum, bucket(total), dtype=dtype)
        tt, rr = host(tt)[:total], np.asarray(rr)[:total] + a
        out_s.append(rows["step"][rr])
        out_c.append(rows["chan"][rr])
        out_t.append(tt)
    if not out_s:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return np.concatenate(out_s), np.concatenate(out_c), np.concatenate(out_t)


ARRIVAL_SAFETY = 1.25  # kernel-B buffer = 1.25 x expected arrivals + 8 sigma + 4096; overflow flagged


@partial(jax.jit, static_argnames=("SB", "AB", "nb", "const", "offsets", "order", "dtype", "binomial", "stride"))
def photons_device(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets,
                   order=_static_order(ORDER), dtype=F64, binomial="jax", stride=1):
    """Kernels A and B in one call with a static arrival buffer: (step, channel, time, valid, overflow) on device."""
    ka, kb = jax.random.split(key)
    narr, gbin, t, ri = kernel_a(chunk, ka, edges, prob, SB, nb, const, offsets, order, dtype=dtype, binomial=binomial,
                                 **({} if stride == 1 else {"stride": stride}))
    tt, rr, valid = kernel_b(narr, gbin, t, ri, kb, cum, dsum, AB, dtype=dtype)
    return step[rr], chan[rr], tt, valid, narr.sum() > AB


@jax.jit
def _take_rows(step, chan, rr, narr, AB):
    return step[rr], chan[rr], narr.sum() > AB


def photons_device_split(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets,
                         order=_static_order(ORDER), dtype=F64, binomial="jax", stride=1):
    """photons_device as two compiled kernels (no cross-kernel fusion, e.g. for compilers that reject the fused
    kernel); same keys, so the same photons."""
    ka, kb = jax.random.split(key)
    narr, gbin, t, ri = kernel_a(chunk, ka, edges, prob, SB, nb, const, offsets, order, dtype=dtype, binomial=binomial,
                                 **({} if stride == 1 else {"stride": stride}))
    tt, rr, valid = kernel_b(narr, gbin, t, ri, kb, cum, dsum, AB, dtype=dtype)
    s, c, over = _take_rows(step, chan, rr, narr, AB)
    return s, c, tt, valid, over


def device_photons(dt, rows, key, row_step_offset=0, split=False, binomial="jax"):
    """Photons of one block of rows, left on the device. The arrival buffer comes from the expected count (rows'
    photon numbers x mean arrival probability), not from a host sync. Returns dict of device arrays + overflow flag."""
    dtype = dt.dtype
    nsub = rows["nsub"]
    R = len(nsub)
    RB = bucket(R)
    pad = RB - R
    chunk = pad_rows(rows, 0, R, RB, dtype)
    SB = bucket(int(kernel_substeps(nsub, getattr(dt, "stride", 1)).sum()))
    ntot = float(((rows["n_scint"] + rows["n_ck_s"] + rows["n_ck_f"]) * nsub * np.minimum(rows["dev"], 1.0)).sum())
    mu = ntot * dt.p_typical                             # expected arrivals; overflow is flagged and redone
    AB = bucket(int(ARRIVAL_SAFETY * mu + 8 * np.sqrt(mu) + 4096))
    step = jnp.asarray(np.pad(rows["step"] + row_step_offset, (0, pad)))
    chan = jnp.asarray(np.pad(rows["chan"], (0, pad)))
    fn = photons_device_split if split else photons_device
    s, c, t, v, over = fn(chunk, step, chan, key, dt.edges, dt.prob, dt.cum, dt.dsum, SB, AB, dt.nb, dt.const,
                          dt.offsets, dt.order, dtype=dtype, binomial=binomial, **_stride_kw(dt))
    return {"step": s, "chan": c, "time": t, "valid": v, "overflow": over}
