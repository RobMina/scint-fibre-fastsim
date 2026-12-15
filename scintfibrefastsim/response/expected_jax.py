"""Expected photon arrivals: the mean of the sampled substep chain (``arrivals`` / ``arrivals_jax``) as a deterministic,
differentiable device program.

The sampled chain (``arrivals`` module docstring) draws, per row (energy deposit, sensor) and source, one photon number
``N`` (Gauss(avg, sqrt avg) above 10, else Poisson), divides it by the row's ``nsub`` substeps and rounds
(``per_substep``); each substep then has Binomial(n, p) arrivals with ``p = min(1, prob[bin] x dev x exp(-mu z))`` and
a delay per arrival drawn from the bin's 1 ns histogram. Per substep and source its mean is

    E[arrivals] = E[max(rint(N / nsub), 0)] x min(1, prob x dev x exp(-mu z))

and an arrival's mean time is the substep time plus the bin's mean delay. This module evaluates these means:

* :func:`expected_per_substep`: the exact mean of the rounded per-substep photon number. The rounding is part of the
  sampled chain, so a segment whose ``avg / nsub`` is near a half-integer gets the sampled mean, not ``avg / nsub``.
  Smooth in ``avg``; the Gauss/Poisson switch at ``avg = 10`` is the sampled chain's.
* the arrival probability through :class:`hepsimlib.expected.TableResponse` (one table per source; one channel, the
  table's sensor), with ``interpolation``:

  - ``"nearest"``: the sampled chain's bin (each coordinate snapped to the centre of its ``find_bin`` bin, where the
    multilinear weights are exactly 0 and 1): the exact mean of the sampled chain, the closure reference;
  - ``"linear"``: multilinear between bin centres (the end value holds in the outermost half cells): smooth in the
    substep position, so the response has gradients in the geometry. It differs from the sampled mean by the
    interpolation; the sampled chain keeps its nearest-bin lookups.

  A substep outside a table's bin edges contributes nothing, as in the sampled chain (``find_bin`` -1), in both modes.
* delays as TableResponse delay CDFs on the edges ``j - 1/2``: the sampled delay is an integer ``j`` ns (kernel B:
  the number of cumulative weights below ``u x delay_sum``); spreading it uniformly over ``[j - 1/2, j + 1/2)`` keeps
  its mean (and adds 1/12 ns^2 to its variance, for the optional time histogram only).

Outputs per slot (an output channel, e.g. one sensor in one event): the expected arrivals, their summed expected
arrival time relative to the slot's ``t_ref`` (mean time = ``t_ref + tsum / counts``) and, optionally, the expected
arrivals per bin of a time grid (the input of the expected sensor response ``backends.sipm_expected_jax``).

Differentiable (``jax.grad`` / ``jax.jacfwd``) in every floating row input: ``dev`` (yield scale x channel factor),
``mu`` (attenuation shift, 1/mm), ``kdel`` (extra delay per mm to the sensor end, ns/mm: a signal-speed change),
``avg`` (mean photon numbers per source), the segment ends and times. Not modelled, so documented differences to the
sampled chain: the ``min(1, ...)`` clamp of the arrival probability (``clamped`` counts substeps where
``prob x dev x exp(-mu z)`` exceeds 1, where the two differ), the sensor stage's window cut on arrival times, and fibre
emission delays (tables with a nonzero fibre decay time are refused, as by ``arrivals_jax``).

Rows (``R``, padded rows have ``nsub = 0``): ``s``, ``d`` [R, 3] segment start and extent in the sensor's table frame;
``t0``, ``t1`` times at the ends; ``beta``, ``theta`` (fibre-Cerenkov keys); ``dev``; ``mu``; ``kdel`` (optional,
default 0: the substep time gains ``kdel x (z + half_length)``, the sensor at ``z = -half_length``, as the sampled
callers fold a speed ratio into ``t0`` / ``t1``); ``avg`` [R, 3] mean photon numbers per source in ``TABLES`` order;
``nsub`` (integer); ``slot`` (integer in ``[0, n_slots)``).

Precision: everything floating runs in ``dtype`` (float32 or float64); x64 stays on for indices. Times inside the
kernel are relative to the slot's ``t_ref``, taken in the inputs' precision before the cast, so float32 keeps
sub-ns precision far from the time origin when ``t_ref`` and the row times come in float64; ``mean_time`` is returned
in ``t_ref``'s precision. Requires
``hep-simlib`` (the ``expected`` extra).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, ndtr

from .._device import as_float, check_dtype
from .arrivals import ORDER, STRIP_CONSTANTS, TABLES

jax.config.update("jax_enable_x64", True)

INTERPOLATIONS = ("nearest", "linear")
POISSON_MAX_AVG = 10.0      # the sampled chain draws Poisson at or below this mean, Gauss above (draw_counts)
POISSON_TERMS = 64          # P(N >= 64 | avg <= 10) < 1e-27
GAUSS_WINDOW = 64           # half-integer thresholds summed exactly around the mean of N / nsub
GAUSS_SMAX = 3.0            # wider than this (sd of N / nsub), the rounding is unbiased to e^{-2 pi^2 s^2} < 1e-77
UNITS = {"x": "mm", "y": "mm", "z": "mm", "beta": "1", "theta": "rad", "phi": "rad", "r": "mm"}
DEFAULT_CHUNK = 1 << 14
_INV_SQRT_2PI = float(1.0 / np.sqrt(2.0 * np.pi))   # a Python float: weakly typed, keeps float32 in float32


# ------------------------------------------------------------------------------------------------ photon numbers

def expected_per_substep(avg, nsub):
    """Exact mean of ``max(rint(N / nsub), 0)`` (``arrivals.per_substep``), N ~ Gauss(avg, sqrt avg) for avg > 10,
    else Poisson(avg); ``rint`` rounds half to even, as NumPy. Arrays broadcast; the dtype is ``avg``'s.

    Poisson: the sum over ``k < POISSON_TERMS``. Gauss: with ``Y = N / nsub ~ Normal(m, s)``,
    ``E[max(rint Y, 0)] = sum_{j >= 1} P(Y >= j - 1/2)``, exact over a window of ``GAUSS_WINDOW`` thresholds about
    ``m`` (the terms below it are 1, above it 0, to ``Phi(-10)``) while ``s <= GAUSS_SMAX``; wider, the rounding
    averages out and the mean is ``m`` plus the clamp's ``s phi(m/s) - m Phi(-m/s)`` and the midpoint-rule boundary
    terms at 0 (Euler-Maclaurin, two terms).
    """
    avg = jnp.asarray(avg)
    if avg.dtype.kind != "f":
        avg = avg.astype(jnp.float64)
    dt = avg.dtype
    n = jnp.asarray(nsub).astype(dt)
    # Poisson branch (inputs clipped into its domain, so the unused branch stays finite under autodiff)
    ap = jnp.clip(avg, 0.0, POISSON_MAX_AVG)
    k = jnp.arange(POISSON_TERMS, dtype=dt)
    lap = jnp.log(jnp.where(ap > 0, ap, 1.0))[..., None]
    logp = jnp.where(ap[..., None] > 0, -ap[..., None] + k * lap - gammaln(k + 1.0),
                     jnp.where(k == 0, 0.0, -jnp.inf))
    e_pois = jnp.sum(jnp.exp(logp) * jnp.rint(k / n[..., None]), axis=-1)
    # Gauss branch
    ag = jnp.where(avg > POISSON_MAX_AVG, avg, 2 * POISSON_MAX_AVG)
    m, s = ag / n, jnp.sqrt(ag) / n
    jlo = jnp.maximum(jnp.floor(m) - (GAUSS_WINDOW // 2 - 1), 1.0)
    j = jlo[..., None] + jnp.arange(GAUSS_WINDOW, dtype=dt)
    ss = jnp.minimum(s, GAUSS_SMAX)
    e_win = (jlo - 1.0) + jnp.sum(ndtr((m[..., None] - (j - 0.5)) / ss[..., None]), axis=-1)
    z = m / s
    # E[max(Y, 0)] plus the midpoint-rule (Euler-Maclaurin) boundary terms of sum_j P(Y >= j - 1/2) at 0:
    # -phi(z) / (24 s) - 7 (1 - z^2) phi(z) / (5760 s^3); the next one is below 1e-7 for s > GAUSS_SMAX and the
    # periodic part is e^{-2 pi^2 s^2}
    pdf = jnp.exp(-0.5 * z * z) * _INV_SQRT_2PI
    e_wide = m + s * pdf - m * ndtr(-z) - pdf / (24.0 * s) - 7.0 * (1.0 - z * z) * pdf / (5760.0 * s ** 3)
    e_gauss = jnp.where(s <= GAUSS_SMAX, e_win, e_wide)
    return jnp.where(avg > POISSON_MAX_AVG, e_gauss, e_pois)


# ------------------------------------------------------------------------------------------------ tables

def _delay_cdf(T):
    """Per bin, the CDF of the sampled delay on the edges j - 1/2 (j = 0 .. D): the delay is the number of cumulative
    weights strictly below u x delay_sum, so P(j) = (min(cum_j, S) - min(cum_{j-1}, S)) / S; a bin with S = 0 has
    delay 0."""
    w = np.asarray(T.delays, np.float64)
    S = np.asarray(T.delay_sum, np.float64)
    cum = np.cumsum(w, axis=1)
    lo = np.minimum(np.concatenate([np.zeros((len(w), 1)), cum], axis=1), S[:, None])    # cum_{j-1}, j = 0 .. D
    F = np.where(S[:, None] > 0, lo / np.where(S > 0, S, 1.0)[:, None], 0.0)
    F = np.concatenate([F, np.ones((len(w), 1))], axis=1)                                 # D + 2 edges
    F[S == 0, 1:] = 1.0
    F = np.maximum.accumulate(np.clip(F, 0.0, 1.0), axis=1)
    edges = np.arange(F.shape[1], dtype=np.float64) - 0.5
    return edges, F


class ExpectedTable:
    """A photon table (``arrivals`` module docstring) as hep-simlib TableResponse objects on the device, per source:

    * ``timed[name]``: yield = arrival probability, delay CDF of the sampled delay (for time histograms);
    * ``mean[name]``: two channels, the arrival probability and probability x mean delay (expected counts and mean
      times, without the delay axis).

    Axes in the table's bin order (``order``, slowest first), so a cell is the sampled chain's flat bin."""

    def __init__(self, L, dtype="float64", order=ORDER):
        from hepsimlib.expected.table import TableResponse
        from hepsimlib.library.axes import Axis
        if L.fiber_decay_time != 0:
            raise NotImplementedError("expected_jax assumes zero fibre decay time")
        self.dtype = dtype = check_dtype(dtype)
        self.L = L
        self.order = {k: tuple(order[k]) for k in TABLES}
        self.const = tuple(float(getattr(L, k)) for k in STRIP_CONSTANTS)
        self.timed, self.mean = {}, {}
        for name in TABLES:
            T = L.tables[name]
            names = self.order[name]
            axes = [Axis(k, UNITS[k], np.asarray(L.edges[k], np.float64), frame="sensor-0 table frame", policy="clip")
                    for k in names]
            shape = tuple(a.nbins for a in axes)
            prob = np.asarray(T.prob, np.float64)
            if prob.size != int(np.prod(shape)):
                raise ValueError(f"table {name}: {prob.size} bins, axes give {shape}")
            de, F = _delay_cdf(T)
            md = np.sum(0.5 * (de[1:] + de[:-1]) * np.diff(F, axis=1), axis=1)               # mean delay per bin
            self.timed[name] = TableResponse.from_arrays(axes, prob.reshape(shape + (1,)), de,
                                                         F.reshape(shape + (1, -1))).to_device(dtype)
            trivial = np.broadcast_to(np.array([0.0, 1.0]), shape + (2, 2))
            self.mean[name] = TableResponse.from_arrays(axes, np.stack([prob, prob * md], -1).reshape(shape + (2,)),
                                                        np.array([0.0, 1.0]), trivial).to_device(dtype)
        self.axes = {k: self.timed[k].axes for k in TABLES}
        # The device arrays a kernel takes as (traced) arguments: the tables are rebuilt from them inside the trace,
        # so they are not compiled in as constants, and the response is differentiable in the table values too.
        self.arrays = dict(
            timed={k: dict(yield_=v._yield, cdf=v._cdf, delay_edges=v.delay_edges) for k, v in self.timed.items()},
            mean={k: dict(yield_=v._yield, cdf=v._cdf, delay_edges=v.delay_edges) for k, v in self.mean.items()},
            edges={k: jnp.asarray(np.asarray(v, np.float64), dtype) for k, v in L.edges.items()})
        self._kernels = {}

    def rebuild(self, arrays):
        """(timed, mean) TableResponse dicts reading ``arrays`` (e.g. traced copies of ``self.arrays``)."""
        from hepsimlib.expected.table import TableResponse

        def one(k, a):
            return TableResponse(self.axes[k], a["yield_"], a["delay_edges"], a["cdf"], name=k, xp=jnp,
                                 dtype=self.dtype, _checked=True)
        return ({k: one(k, a) for k, a in arrays["timed"].items()}, {k: one(k, a) for k, a in arrays["mean"].items()})


def _find_bin(edges, v):
    """``arrivals.find_bin`` on the device (both edges inclusive; -1 outside)."""
    i = jnp.searchsorted(edges, v, side="left")
    i = jnp.where(v == edges[0], 1, i)
    return jnp.where((i >= 1) & (i <= edges.shape[0] - 1), i - 1, -1)


# ------------------------------------------------------------------------------------------------ kernel

def _substeps(rows, ri, frac, hL, const, dtype):
    """Per substep: position, time, membership and the continuous keys of every source (kernel A's geometry)."""
    hT, hW, _, fsep, hrx, hry, frad, crad = const
    p = rows["s"][ri] + rows["d"][ri] * frac[:, None]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    t = rows["t0"][ri] + (rows["t1"][ri] - rows["t0"][ri]) * frac + rows["kdel"][ri] * (z + hL)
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
    # the angle between the in-plane direction and the radius vector (the sampled chain's arccos of their cosine);
    # atan2 keeps the gradient finite where the cosine is +-1 (arccos' derivative is infinite there)
    good = norm > 0
    cross = jnp.where(good, jnp.abs(dx * ry - dy * x), 0.0)
    dot = jnp.where(good, dx * x + dy * ry, 1.0)
    phi = jnp.where(good, jnp.arctan2(cross, dot), 0.0)
    infb = (jnp.abs(z) < hL) & (in0 | in1) & ~insc
    keys = {"x": ax, "y": y, "z": z, "beta": rows["beta"][ri], "theta": rows["theta"][ri], "phi": phi, "r": r}
    member = {"scint": insc, "ckscint": insc, "ckfiber": infb}
    return z, t, keys, member


def _source_positions(tr, names, keys, edges, nearest):
    """Positions [n, d] in the table's axis order and the in-domain mask (every key inside its bin edges); with
    ``nearest`` each key is snapped to its bin's centre (TableResponse's own centre values)."""
    cols, ok = [], True
    for j, k in enumerate(names):
        b = _find_bin(edges[k], keys[k])
        ok = ok & (b >= 0)
        if nearest:
            c = tr.centres[j]
            cols.append(c[jnp.clip(b, 0, c.shape[0] - 1)])
        else:
            cols.append(keys[k])
    return jnp.stack(cols, axis=1), ok


def _cum_at(cum, edges, d):
    """Per step, the cumulative expected arrivals at delays d [n, G] from cum [n, E] on delay edges [E] (linear between
    edges, flat outside: TableResponse's delay model)."""
    E = edges.shape[0]
    dc = jnp.clip(d, edges[0], edges[-1])
    i = jnp.clip(jnp.searchsorted(edges, dc, side="right") - 1, 0, E - 2)
    f = (dc - edges[i]) / (edges[i + 1] - edges[i])
    lo = jnp.take_along_axis(cum, i, axis=1)
    hi = jnp.take_along_axis(cum, i + 1, axis=1)
    return lo + f * (hi - lo)




def _kernel(et, SB, n_slots, chunk, interpolation, with_hist, hist_sources=TABLES):
    """The jitted kernel of one table set and shape (cached on the table): rows, reference times, grid and the table
    arrays are arguments; the axes, strip constants and shapes are fixed."""
    key = (SB, n_slots, chunk, interpolation, with_hist, tuple(hist_sources))
    if key in et._kernels:
        return et._kernels[key]
    from hepsimlib.expected.table import Steps
    dtype, const, order = et.dtype, et.const, et.order
    nearest = interpolation == "nearest"
    hL = const[2]
    nchunks = SB // chunk

    def kernel(rows, t_ref, grid_t0, grid_edges, arrays):
        # times relative to the slot's t_ref in the input precision, then in dtype (sub-ns in float32 at any t)
        t_ref, grid_t0 = jnp.asarray(t_ref), jnp.asarray(grid_t0)
        rows = dict(rows, t0=rows["t0"] - t_ref[rows["slot"]], t1=rows["t1"] - t_ref[rows["slot"]])
        rows = {k: as_float(v, dtype) for k, v in rows.items()}
        grid_t0 = as_float(grid_t0 - t_ref, dtype)
        grid_edges = as_float(jnp.asarray(grid_edges), dtype)
        arrays = jax.tree_util.tree_map(lambda a: as_float(a, dtype), arrays)
        timed, mean = et.rebuild(arrays)
        edges = arrays["edges"]
        R = rows["nsub"].shape[0]
        nsub = rows["nsub"]
        ri_all = jnp.repeat(jnp.arange(R), nsub, total_repeat_length=SB)
        first = jnp.cumsum(nsub) - nsub
        total = jnp.sum(nsub)
        eN = jnp.stack([expected_per_substep(rows["avg"][:, i], jnp.maximum(nsub, 1)) for i in range(len(TABLES))],
                       1)
        G = grid_edges.shape[0] - 1

        def body(carry, c):
            counts, tsum, hist, clamped, by_src = carry
            idx = c * chunk + jnp.arange(chunk)
            ri = ri_all[idx]
            valid = idx < total
            k = idx - first[ri]
            frac = (k.astype(dtype) + 0.5) / jnp.maximum(nsub[ri], 1).astype(dtype)
            frac = jnp.where(valid, frac, 0.5)       # capacity padding: inside its row (finite, zero-weight)
            z, t, keys, member = _substeps(rows, ri, frac, hL, const, dtype)
            slot = rows["slot"][ri]
            trel = t
            base = rows["dev"][ri] * jnp.exp(-rows["mu"][ri] * z)
            for i, name in enumerate(TABLES):
                tm = mean[name]
                pos, ok = _source_positions(tm, order[name], keys, edges, nearest)
                use = valid & member[name] & ok
                safe = jnp.stack([cc[0] for cc in tm.centres])
                pos = as_float(jnp.where(use[:, None], pos, safe[None, :]), dtype)
                w = jnp.where(use, eN[ri, i] * base, 0.0)
                # the table's centres and edges are float64 host values: keep every product in ``dtype``
                y = as_float(tm.interpolate_yield(pos), dtype)                       # [n, 2]: prob, prob x delay
                a = w * y[:, 0]
                counts = counts.at[slot].add(a)
                by_src = by_src.at[i, slot].add(a)
                tsum = tsum.at[slot].add(a * trel + w * y[:, 1])
                clamped = clamped + jnp.sum(use & (y[:, 0] * base > 1.0))
                if with_hist and name in hist_sources:
                    resp = timed[name].expected(Steps(pos, w, t - grid_t0[slot], use))
                    F = _cum_at(as_float(resp.cum[:, 0, :], dtype), as_float(resp.delay_edges, dtype),
                                grid_edges[None, :] - as_float(resp.times, dtype)[:, None])
                    hist = hist.at[slot].add(as_float(jnp.diff(F, axis=1), dtype))
            return (counts, tsum, hist, clamped, by_src), None

        zero = jnp.zeros(n_slots, dtype)
        init = (zero, zero, jnp.zeros((n_slots, G if with_hist else 0), dtype), jnp.zeros((), jnp.int64),
                jnp.zeros((len(TABLES), n_slots), dtype))
        (counts, tsum, hist, clamped, by_src), _ = jax.lax.scan(body, init, jnp.arange(nchunks))
        return counts, tsum, hist, clamped, by_src

    fn = jax.jit(kernel)
    et._kernels[key] = fn
    return fn


def capacity(nsub, chunk=DEFAULT_CHUNK):
    """Substep capacity for rows with these substep counts: a power of two, at least (and a multiple of) ``chunk``."""
    n = int(np.sum(np.asarray(nsub)))
    return max(chunk, 1 << int(np.ceil(np.log2(max(n, 1)))))


ROW_INPUTS = ("s", "d", "t0", "t1", "beta", "theta", "dev", "mu", "kdel", "avg", "nsub", "slot")


def expected_arrivals(et, rows, n_slots, *, t_ref=None, grid=None, interpolation="linear", chunk=DEFAULT_CHUNK,
                      SB=None, arrays=None, hist_sources=TABLES):
    """Expected arrivals of ``rows`` (module docstring) summed per slot. Returns a dict of device arrays:

    ``counts`` [n_slots] expected arrivals; ``mean_time`` [n_slots] their mean time (``t_ref`` where counts is 0);
    ``tsum`` [n_slots] summed expected arrival time relative to ``t_ref``; ``source_counts`` [3, n_slots] the
    expected arrivals per source (``TABLES`` order); ``clamped`` the number of substeps whose
    arrival probability would exceed 1 (there the sampled chain clamps it, this does not); and with
    ``grid = (t0 [n_slots], edges [G + 1])`` ``hist`` [n_slots, G], the expected arrivals per bin of
    ``t0[slot] + edges`` (relative edges, increasing).

    ``et``: :class:`ExpectedTable`; ``interpolation``: "nearest" (the exact sampled mean) or "linear" (module
    docstring); ``SB``: the substep capacity (static, a multiple of ``chunk``; default :func:`capacity` of the rows,
    which needs concrete ``nsub``); ``arrays``: table arrays to read instead of ``et.arrays`` (same structure, e.g.
    traced for gradients in the table values); ``hist_sources``: the sources the histogram holds (default all; the
    time-resolved reads cost ``2^d x delay bins`` per substep, so a caller that needs only the time shape may take
    the scintillation light alone and rescale). Floating row inputs may be traced (this function can be called inside
    ``jax.jit``/``jax.grad`` with concrete ``nsub`` and ``slot`` and a given ``SB``).
    """
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    missing = {"s", "d", "t0", "t1", "beta", "theta", "dev", "avg", "nsub", "slot"} - set(rows)
    if missing:
        raise ValueError(f"rows lack {sorted(missing)}")
    if set(hist_sources) - set(TABLES):
        raise ValueError(f"hist_sources must be among {TABLES}")
    dtype = et.dtype
    SB = capacity(rows["nsub"], chunk) if SB is None else int(SB)
    if SB % chunk:
        raise ValueError("SB must be a multiple of chunk")
    R = len(rows["nsub"])
    r = {k: rows[k] for k in ROW_INPUTS if k in rows}
    r.setdefault("kdel", jnp.zeros(R, dtype))
    r.setdefault("mu", jnp.zeros(R, dtype))
    r = {k: jnp.asarray(v) for k, v in r.items()}
    t_ref = jnp.zeros(n_slots, dtype) if t_ref is None else t_ref
    if grid is None:
        g0, ge, with_hist = jnp.zeros(n_slots, dtype), jnp.zeros(2, dtype), False
    else:
        (g0, ge), with_hist = grid, True
    fn = _kernel(et, SB, int(n_slots), int(chunk), interpolation, with_hist, tuple(hist_sources))
    counts, tsum, hist, clamped, by_src = fn(r, t_ref, g0, ge, et.arrays if arrays is None else arrays)
    t_ref = jnp.asarray(t_ref)          # mean time in t_ref's precision (relative part in dtype)
    mt = t_ref + jnp.where(counts > 0, tsum / jnp.where(counts > 0, counts, 1.0), 0.0).astype(t_ref.dtype)
    out = dict(counts=counts, tsum=tsum, mean_time=mt, clamped=clamped, source_counts=by_src)
    if with_hist:
        out["hist"] = hist
    return out
