"""JAX twin of ``optics``: expected PE (and photon arrival-time moments) along chords, on the device.

The NumPy reference (``optics.expected_pe``, ``optics.expected_pe_native``, ``optics.arrival_moments``) reads one table
per call. The twin reads any number of tables in one device program:

* ``DeviceTables(tables)`` stacks ``TableModel`` grids on the device (probabilities, delay statistics, bin edges padded
  to a common length, half lengths, attenuation, folds, signal speed). A row names its table by index.
* ``scaled_rows`` / ``native_rows`` turn the reference's arguments into per-row inputs (chord ends, half lengths,
  stopping power, the yield and calibration constants, read-out sides, table index): host NumPy, the same arithmetic
  as the reference. ``concat_rows`` joins rows of several tables, modes or strips.
* ``light(tables, rows, n_samples, times, dtype)`` evaluates every row in one call: [n, 2] expected PE per end and,
  with ``times`` a ``DELAY_STATS`` key, the arrival time and its variance per end.

A row may carry its own photon number (``nphot``, e.g. from a deposited energy) instead of the stopping power and the
chord length; ``n_samples=1`` reads a single point per row. Both serve a per-deposit caller as well as chords.

Precision: the chord points, the expected PE and the PE sums are computed in ``dtype`` (float32 or float64, static),
as the reference computes them; the table reads (probability, attenuation beyond the table, delay statistics) and the
arrival-time moments are float64, as in the reference. The per-point sums follow NumPy's row-sum order (its
eight-accumulator pairwise sum), so the twin agrees with the reference to rounding: compilers may fuse a multiply and
an add (one rounding instead of two), which can move a value by an ulp and, rarely, a point across a bin edge.
This assumes the reference's usual argument types: table half lengths, attenuation, signal speed and coating as
Python floats (rounded to ``dtype`` where they meet device-float arrays) and float64 bin edges; the reference
promotes differently for NumPy float64 scalars or float32 edges, the twin does not.
x64 is enabled at import (64-bit indices and float64 table reads).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

from .._device import check_dtype
from . import optics as O
from .arrivals_jax import bucket

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")
SCALED, NATIVE_RECT, NATIVE_TRI = 0, 1, 2      # row modes

__all__ = ["DeviceTables", "scaled_rows", "native_rows", "concat_rows", "light", "expected_pe", "expected_pe_native"]


class DeviceTables:
    """``TableModel`` grids stacked on the device, float64 (the reference reads its tables in float64). Row ``tid``
    i reads ``tables[i]``; ``index(table)`` gives it. Tables without delay statistics (``dstat`` None) give the
    propagation-only arrival time, as ``TableModel.delay_at`` does. The arrays are copied when stacked: a table
    changed in place afterwards is not seen."""

    def __init__(self, tables):
        T = list(tables)
        if not T:
            raise ValueError("DeviceTables needs at least one table")
        for t in T:
            sh = np.shape(t.prob)
            if len(sh) != 3 or tuple(len(getattr(t, "e" + a)) - 1 for a in "xyz") != sh:
                raise ValueError(f"table {t.name}: prob shape {sh} does not match its bin edges")
            if t.dstat is not None:
                miss = [k for k in O.DELAY_STATS if k not in t.dstat]
                bad = [k for k in O.DELAY_STATS if k in t.dstat and np.size(t.dstat[k]) != np.size(t.prob)]
                if miss or bad:
                    raise ValueError(f"table {t.name}: delay statistics missing {miss} or of the wrong size {bad}")
        self.tables = T
        self._ids = {id(t): i for i, t in enumerate(T)}
        edges, estart = {}, {}
        for a in "xyz":
            e = [np.asarray(getattr(t, "e" + a), F64) for t in T]
            edges[a] = np.concatenate(e)                                     # flat, per-table start offsets
            estart[a] = np.r_[0, np.cumsum([len(x) for x in e])[:-1]].astype(np.int64)
        shape = np.array([t.prob.shape for t in T], np.int64)
        self.nbits = int(np.ceil(np.log2(shape.max() + 2))) + 1                 # binary-search steps (static)
        size = shape.prod(1)
        dstat = {k: np.concatenate([np.asarray(t.dstat[k], F64).ravel() if t.dstat is not None else np.zeros(s)
                                    for t, s in zip(T, size)]) for k in O.DELAY_STATS}
        self.arrays = dict(
            ex=jnp.asarray(edges["x"]), ey=jnp.asarray(edges["y"]), ez=jnp.asarray(edges["z"]),
            sx=jnp.asarray(estart["x"]), sy=jnp.asarray(estart["y"]), sz=jnp.asarray(estart["z"]),
            ne=jnp.asarray(shape + 1),                                       # edge counts per axis
            shape=jnp.asarray(shape),
            offset=jnp.asarray(np.r_[0, np.cumsum(size)[:-1]].astype(np.int64)),
            prob=jnp.asarray(np.concatenate([np.asarray(t.prob, F64).ravel() for t in T])),
            dstat={k: jnp.asarray(v) for k, v in dstat.items()},
            has_dstat=jnp.asarray([t.dstat is not None for t in T]),
            half=jnp.asarray(np.array([t.half for t in T], F64)),
            zlast=jnp.asarray(np.array([0.5 * (t.ez[-2] + t.ez[-1]) for t in T], F64)),
            atten=jnp.asarray(np.array([t.atten for t in T], F64)),
            fold=jnp.asarray(np.array([(t.fold_x, t.fold_y) for t in T], bool)),
            inv_v=jnp.asarray(np.array([t.inv_v for t in T], F64)),
        )

    def index(self, table):
        """Row table index of ``table`` (the same object as given)."""
        try:
            return self._ids[id(table)]
        except KeyError:
            raise ValueError(f"table {getattr(table, 'name', table)!r} is not in these DeviceTables") from None


def _rows(tid, mode, local_in, local_out, halflen, dtype, c1, dedx_v, c2, sides, coat_t=0.0, coat_w=0.0, coat=0.0,
          orient=None, nphot=None):
    n = len(local_in)
    side = np.zeros((n, 2), bool)
    side[:, list(sides)] = True
    r = dict(tid=np.full(n, tid, np.int64), mode=np.full(n, mode, np.int64),
             lin=np.asarray(local_in, dtype), lout=np.asarray(local_out, dtype), hl=np.asarray(halflen, dtype),
             coat_t=np.full(n, coat_t, F64), coat_w=np.full(n, coat_w, F64), coat=np.full(n, coat, F64),
             orient=np.zeros(n, np.int64) if orient is None else np.asarray(orient, np.int64),
             c1=np.full(n, c1, F64), dedx=np.asarray(dedx_v, F64) * np.ones(n), c2=np.full(n, c2, F64), sides=side)
    if nphot is not None:
        r["nphot"] = np.asarray(nphot, dtype) * np.ones(n, dtype)
    return r


def scaled_rows(tables, local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_ref, sides,
                cfg=O.OpticsConfig(), dtype=np.float64, *, dedx, coating, pe_per_arrival, nphot=None):
    """Rows of ``optics.expected_pe`` (``table_mode`` "scaled"; same arguments, one cross-section per call, that of
    halflen[0]) for ``light``. nphot: None, or the mean photon number per row (replaces yield x photon_yield_scale x
    dE/dx x path; p_mu and dedx are then not used)."""
    dtype = check_dtype(dtype)
    halflen = np.asarray(halflen, dtype)
    n = len(halflen)
    if n == 0:
        return _rows(0, SCALED, np.zeros((0, 3)), np.zeros((0, 3)), halflen, dtype, 0.0, np.zeros(0), 0.0, sides)
    cap = O.capture_factor(2 * float(halflen[0, 0]), 2 * float(halflen[0, 1]), d, d_ref, table, cfg, coating)
    dedx_v = np.zeros(n) if nphot is not None else dedx(np.asarray(p_mu, np.float64))
    return _rows(tables.index(table), SCALED, local_in, local_out, halflen, dtype,
                 yield_per_mev * cfg.photon_yield_scale, dedx_v, cap * pe_per_arrival * cfg.pe_scale * cfg.aging, sides,
                 coat_t=coating[0], coat_w=coating[1], nphot=nphot)


def native_rows(tables, local_in, local_out, halflen, p_mu, table, yield_per_mev, d_ref, sides, orient,
                cfg=O.OpticsConfig(), dtype=np.float64, *, dedx, pe_per_arrival, d_table, nphot=None):
    """Rows of ``optics.expected_pe_native`` (same arguments; orient [n]: 0 rectangles, +1 / -1 triangular prisms,
    one profile per call) for ``light``. nphot: as scaled_rows."""
    dtype = check_dtype(dtype)
    halflen = np.asarray(halflen, dtype)
    n = len(halflen)
    if n == 0:
        return _rows(0, NATIVE_RECT, np.zeros((0, 3)), np.zeros((0, 3)), halflen, dtype, 0.0, np.zeros(0), 0.0,
                     sides)
    orient = np.asarray(orient)
    tri = bool(orient[0] != 0)
    coat = float(O.check_native_table(table, np.asarray(halflen[0], np.float64), tri))
    dedx_v = np.zeros(n) if nphot is not None else dedx(np.asarray(p_mu, np.float64))
    return _rows(tables.index(table), NATIVE_TRI if tri else NATIVE_RECT, local_in, local_out, halflen, dtype,
                 O.native_yield(yield_per_mev, d_ref, cfg, d_table) * cfg.photon_yield_scale, dedx_v,
                 pe_per_arrival * cfg.pe_scale * cfg.aging * cfg.native_model_scale, sides, coat=coat, orient=orient,
                 nphot=nphot)


def concat_rows(parts):
    """Rows of several scaled_rows / native_rows calls as one set (in order). Either all or none carry nphot; all
    made for the same float."""
    if not parts:
        raise ValueError("concat_rows: no rows")
    if len({p["lin"].dtype for p in parts}) > 1:
        raise ValueError("concat_rows: rows made for different floats")
    parts = [p for p in parts if len(p["tid"])] or parts[:1]
    has = {"nphot" in p for p in parts}
    if len(has) > 1:
        raise ValueError("concat_rows: either every part or none carries nphot")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _np_rowsum(x):
    """Sum over the last axis in NumPy's order for a contiguous row (pairwise_sum: eight accumulators up to 128
    terms, halves above), so a float32 sum rounds as ``ndarray.sum(-1)`` does."""
    n = x.shape[-1]
    if n < 8:
        r = x[..., 0]
        for i in range(1, n):
            r = r + x[..., i]
        return r
    if n <= 128:
        acc = [x[..., j] for j in range(8)]
        m = n - n % 8
        for i in range(8, m, 8):
            acc = [acc[j] + x[..., i + j] for j in range(8)]
        r = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
        for i in range(m, n):
            r = r + x[..., i]
        return r
    n2 = n // 2
    n2 -= n2 % 8
    return _np_rowsum(x[..., :n2]) + _np_rowsum(x[..., n2:])


def _find_bin(flat, start, ne, v, nbits):
    """arrivals.find_bin per row on the flat edges of every table: each row's edges are flat[start : start + ne]
    (start, ne [n]); v [n, K] float64. A fixed-step binary search (searchsorted side "left"), no per-row edge copy."""
    s = start[:, None]
    lo = jnp.broadcast_to(s, v.shape)
    hi = lo + ne[:, None]
    for _ in range(nbits):
        act = lo < hi
        mid = (lo + hi) // 2
        right = flat[jnp.where(act, mid, s)] < v
        lo = jnp.where(act & right, mid + 1, lo)
        hi = jnp.where(act & ~right, mid, hi)
    i = lo - s
    i = jnp.where(v == flat[start][:, None], 1, i)
    return jnp.where((i >= 1) & (i <= ne[:, None] - 1), i - 1, -1)


@partial(jax.jit, static_argnames=("K", "times", "dtype", "nbits"))
def _light(tab, rows, K, times, dtype, nbits):
    f = jnp.dtype(dtype)
    tid, mode = rows["tid"], rows["mode"]
    lin, lout, hl = rows["lin"].astype(f), rows["lout"].astype(f), rows["hl"].astype(f)
    half = tab["half"][tid]                                                       # [n, 3] float64
    dd = lout - lin
    sq = dd * dd
    path = jnp.sqrt((sq[:, 0] + sq[:, 1]) + sq[:, 2])                            # np.linalg.norm, in dtype
    if "nphot" in rows:
        nphot = rows["nphot"].astype(f)
    else:
        nphot = ((rows["c1"] * rows["dedx"]) * path.astype(F64)).astype(f)
    scale = (nphot * rows["c2"].astype(f)) / f.type(K)
    fr = (jnp.arange(K, dtype=f) + f.type(0.5)) / f.type(K)
    pts = lin[:, None, :] + dd[:, None, :] * fr[None, :, None]                   # [n, K, 3]
    p0, p1, p2 = pts[..., 0], pts[..., 1], pts[..., 2]

    # strip point -> table frame, inside the light-giving core, number of fibres (optics.expected_pe(_native))
    core_t = hl[:, 0] - rows["coat_t"].astype(f)
    core_w = hl[:, 1] - rows["coat_w"].astype(f)
    h0, h1 = half[:, 0].astype(f), half[:, 1].astype(f)
    sc_in = (jnp.abs(p0) < core_t[:, None]) & (jnp.abs(p1) < core_w[:, None])
    sc_x = p0 * (h0 / core_t)[:, None]
    sc_y = p1 * (h1 / core_w)[:, None]
    nr_in = (jnp.abs(p0) < h0[:, None]) & (jnp.abs(p1) < h1[:, None])
    t2, w2 = 2 * hl[:, None, 0], 2 * hl[:, None, 1]
    coat = rows["coat"][:, None]
    tri_x = rows["orient"].astype(f)[:, None] * p0 + t2 / 6
    ln = jnp.sqrt((w2 / 2).astype(F64) ** 2 + t2.astype(F64) ** 2).astype(f)      # hypot, correctly rounded
    tri_in = ((-tri_x).astype(F64) <= (t2 / 3).astype(F64) - coat) & \
             (((w2 / 2) * tri_x + t2 * jnp.abs(p1)).astype(F64) <= (w2 * t2 / 3).astype(F64) - coat * ln.astype(F64))
    m = mode[:, None]
    xt = jnp.where(m == SCALED, sc_x, jnp.where(m == NATIVE_TRI, tri_x, p0))
    yt = jnp.where(m == SCALED, sc_y, p1)
    inside = jnp.where(m == SCALED, sc_in, jnp.where(m == NATIVE_TRI, tri_in, nr_in))
    two = mode != NATIVE_TRI

    # table bins (TableModel._bin_eval): x per point, y per fibre, z per side
    fold = tab["fold"][tid]
    ne = tab["ne"][tid]
    shp = tab["shape"][tid]
    xq = jnp.where(fold[:, :1], jnp.abs(xt), xt).astype(F64)
    bx = _find_bin(tab["ex"], tab["sx"][tid], ne[:, 0], xq, nbits)
    by = [_find_bin(tab["ey"], tab["sy"][tid], ne[:, 1], jnp.where(fold[:, 1:], jnp.abs(y), y).astype(F64), nbits)
          for y in (yt, -yt)]
    sz = tab["sz"][tid]
    zlast = tab["zlast"][tid][:, None]
    h2 = half[:, 2].astype(f)[:, None]
    atten = tab["atten"][tid][:, None]
    inv_v = tab["inv_v"][tid][:, None]
    has_d = tab["has_dstat"][tid][:, None]
    off = tab["offset"][tid][:, None]
    nyz = (shp[:, 1] * shp[:, 2])[:, None]
    nz = shp[:, 2][:, None]

    if times is not None:
        dd64 = lout.astype(F64) - lin.astype(F64)
        sq64 = dd64 * dd64
        path64 = jnp.sqrt((sq64[:, 0] + sq64[:, 1]) + sq64[:, 2])
        fr64 = (jnp.arange(K, dtype=F64) + 0.5) / K
        tof = (path64[:, None] * fr64[None, :]) / O.C_MM_NS

    pe, tm, tv = [], [], []
    for side in (0, 1):
        dist = (p2 + hl[:, None, 2]) if side == 0 else (hl[:, None, 2] - p2)
        zt = dist - h2
        zt64 = zt.astype(F64)
        beyond = zt64 > zlast
        bz = _find_bin(tab["ez"], sz, ne[:, 2], jnp.where(beyond, zlast, zt64), nbits)
        extra = jnp.where(beyond, zt64 - zlast, 0.0)
        psum = 0
        look = []
        for k in (0, 1):
            ok = (bx >= 0) & (by[k] >= 0) & (bz >= 0)
            flat = off + jnp.maximum(bx, 0) * nyz + jnp.maximum(by[k], 0) * nz + jnp.maximum(bz, 0)
            p = jnp.where(ok, tab["prob"][flat], 0.0)
            p = jnp.where(extra > 0, p * jnp.exp(-extra / atten), p)
            if k == 1:
                p = jnp.where(two[:, None], p, 0.0)
            look.append((ok, flat, p))
            psum = p.astype(f) if k == 0 else psum + p.astype(f)
        read = rows["sides"][:, side]
        pe.append(jnp.where(read, scale * _np_rowsum(jnp.where(inside, psum, f.type(0))), f.type(0)))
        if times is None:
            continue
        s = extra * inv_v

        def delay(stat, ok, flat):
            if stat == "m2":
                mu = jnp.where(ok, tab["dstat"]["mean"][flat], 0.0)
                got = jnp.where(ok, tab["dstat"]["m2"][flat], 0.0) + 2 * mu * s + s * s
            else:
                got = jnp.where(ok, tab["dstat"][stat][flat], 0.0) + s
            prop = (dist * inv_v.astype(f)).astype(F64)                          # no dstat: propagation only
            return jnp.where(has_d, got, prop * prop if stat == "m2" else prop)

        sw = st = s2 = sm = None
        for ok, flat, p in look:
            w = jnp.where(inside, p, 0.0)
            dmean = delay("mean", ok, flat)
            dt = (dmean if times == "mean" else delay(times, ok, flat)) + tof
            m2 = (delay("m2", ok, flat) + 2 * tof * dmean) + tof * tof
            a, b, c = _np_rowsum(w), _np_rowsum(w * dt), _np_rowsum(w * m2)
            e = _np_rowsum(w * (dmean + tof)) if times != "mean" else None
            if sw is None:
                sw, st, s2, sm = a, b, c, e
            else:
                sw, st, s2 = sw + a, st + b, s2 + c
                sm = None if e is None else sm + e
        lit = sw > 0
        swn = jnp.where(lit, sw, 1.0)
        t = jnp.where(lit, st / swn, 0.0)
        m2mix = jnp.where(lit, s2 / swn, 0.0)
        mu = t if times == "mean" else jnp.where(lit, sm / swn, 0.0)
        v = jnp.maximum(m2mix - mu ** 2, 0.0)
        tm.append(jnp.where(read, t, 0.0).astype(f))
        tv.append(jnp.where(read, v, 0.0).astype(f))
    pe = jnp.stack(pe, 1)
    return pe if times is None else (pe, jnp.stack(tm, 1), jnp.stack(tv, 1))


def _pad(rows, n):
    nb = bucket(n)
    out = {}
    for k, v in rows.items():
        if k == "hl":                       # padded rows: a unit strip with a zero chord (no light, no division by 0)
            pad = np.ones((nb - n,) + v.shape[1:], v.dtype)
        else:
            pad = np.zeros((nb - n,) + v.shape[1:], v.dtype)
        out[k] = np.concatenate([v, pad])
    return out


def light(tables, rows, n_samples=O.N_SAMPLES, times=None, dtype=np.float64):
    """Expected PE [n, 2] (in ``dtype``) per row of scaled_rows / native_rows / concat_rows, in one device call; with
    ``times`` a DELAY_STATS key also the arrival time and its variance per end [n, 2] ((pe, t, var), as
    optics.expected_pe returns them). Unread ends: 0."""
    dtype = check_dtype(dtype)
    if times is not None and times not in O.DELAY_STATS:
        raise ValueError(f"times must be None or one of {O.DELAY_STATS}")
    n = len(rows["tid"])
    if n == 0:                                   # as the reference: PE in dtype, the times float64
        z = np.zeros((0, 2), dtype)
        return z if times is None else (z, np.zeros((0, 2)), np.zeros((0, 2)))
    if rows["lin"].dtype != dtype:
        raise ValueError(f"rows were made for {rows['lin'].dtype}, not {dtype}")
    out = _light(tables.arrays, {k: jnp.asarray(v) for k, v in _pad(rows, n).items()}, int(n_samples), times,
                 dtype.name, tables.nbits)
    if times is None:
        return np.asarray(out)[:n]
    return tuple(np.asarray(o)[:n] for o in out)


_ONE = {}


def _arrays_of(t):
    return (t.prob, t.ex, t.ey, t.ez, t.dstat, t.half, t.atten, t.fold_x, t.fold_y, t.inv_v)


def _tables_of(table):
    """One-table DeviceTables, cached while the table object and its arrays are the same objects."""
    got = _ONE.get(id(table))
    if got is None or got[0] is not table or any(a is not b for a, b in zip(got[1], _arrays_of(table))):
        if len(_ONE) > 64:
            _ONE.clear()
        got = _ONE[id(table)] = (table, _arrays_of(table), DeviceTables([table]))
    return got[2]


def expected_pe(local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_ref, sides, cfg=O.OpticsConfig(),
                dtype=np.float64, times=None, n_samples=O.N_SAMPLES, *, dedx, coating, pe_per_arrival):
    """optics.expected_pe on the device (same arguments and results)."""
    dt = _tables_of(table)
    rows = scaled_rows(dt, local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_ref, sides, cfg, dtype,
                       dedx=dedx, coating=coating, pe_per_arrival=pe_per_arrival)
    return light(dt, rows, n_samples, times, dtype)


def expected_pe_native(local_in, local_out, halflen, p_mu, table, yield_per_mev, d_ref, sides, orient,
                       cfg=O.OpticsConfig(), dtype=np.float64, times=None, n_samples=O.N_SAMPLES, *, dedx,
                       pe_per_arrival, d_table):
    """optics.expected_pe_native on the device (same arguments and results)."""
    dt = _tables_of(table)
    rows = native_rows(dt, local_in, local_out, halflen, p_mu, table, yield_per_mev, d_ref, sides, orient, cfg, dtype,
                       dedx=dedx, pe_per_arrival=pe_per_arrival, d_table=d_table)
    return light(dt, rows, n_samples, times, dtype)
