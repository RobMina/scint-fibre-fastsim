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
``avg`` (mean photon numbers per source), the segment ends and times. In the segment ends the derivative is that of
the continuous model behind the substep sum, ``nsub x integral_0^1 1[in region] g du``: besides the substeps' own
tangents it holds the boundary (Leibniz) term of every crossing of the segment with the boundary of a source region
(the strip faces, the fibre holes, the rounded corners, the fibre discs, the strip ends), solved analytically and read
from the tables at the crossing. It enters through zero-weight points, so the values are the substep sum, unchanged
(``boundary=False`` drops it: the substeps' membership alone, whose derivative misses the light gained or lost when
the segment moves across the strip). With ``boundary="fractional"`` those points also carry a value: each substep
counts the fraction of its interval inside the region instead of its midpoint's membership (section comment above
``_boundaries``), so the values are continuous in the segment ends and their derivative is the same boundary term (the
values then differ from the sampled chain's substep sum by that quadrature, at most half a substep per crossing).
That sum is continuous but not smooth: a segment that grazes a hole, a rounded corner or a fibre disc loses light like
the square root of its depth, whose derivative is unbounded, a wall a minimiser stops at. ``boundary="soft"`` has no
crossing points: each substep weighs by a smooth membership over a width ``soft_width`` (:func:`_soft_members`), a
blurred-boundary model whose values and derivatives are continuous (bar the kinks noted at :func:`_soft_members`; its
rows must reach a few widths past the strip). Not modelled, so documented differences to the sampled chain: the
``min(1, ...)`` clamp of the arrival probability (``clamped`` counts substeps where ``prob x dev x exp(-mu z)``
exceeds 1, where the two differ), the sensor stage's window cut on arrival times, and fibre emission delays (tables
with a nonzero fibre decay time are refused, as by ``arrivals_jax``).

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

import math
import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, ndtr

from .._device import as_float, check_dtype
from .arrivals import ORDER, STRIP_CONSTANTS, TABLES, strip_constants  # noqa: F401

jax.config.update("jax_enable_x64", True)

INTERPOLATIONS = ("nearest", "linear")
BOUNDARIES = (True, False, "fractional", "soft")
SOFT_WIDTH_MM = 0.15                 # boundary="soft": the default width of the membership's edge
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
        self.const = strip_constants(L)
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
        # where the table's edges stop short of the strip (the boundary terms assume the faces are the boundary). The
        # fibre radius axis may end inside the fibre (e.g. at the core, as the Mu2e tables do): fibre light then stops at
        # that edge, and the fibre boundary term sits on it (``boundary_const``: the strip constants with that radius).
        hT, hW, hL, _, _, _, frad, _ = self.const
        r_max = min(frad, float(L.edges["r"][-1])) if "r" in L.edges else frad
        self.boundary_const = self.const[:6] + (r_max,) + self.const[7:]
        need = {"x": (0.0, hT), "y": (-hW, hW), "z": (-hL, hL), "r": (0.0, r_max)}
        self.edge_gaps = {k: (float(L.edges[k][0]) - lo, hi - float(L.edges[k][-1])) for k, (lo, hi) in need.items()
                          if k in L.edges and (float(L.edges[k][0]) - lo > EDGE_TOL_MM
                                               or hi - float(L.edges[k][-1]) > EDGE_TOL_MM)}

    def rebuild(self, arrays):
        """(timed, mean) TableResponse dicts reading ``arrays`` (e.g. traced copies of ``self.arrays``)."""
        from hepsimlib.expected.table import TableResponse

        def one(k, a):
            return TableResponse(self.axes[k], a["yield_"], a["delay_edges"], a["cdf"], name=k, xp=jnp,
                                 dtype=self.dtype, _checked=True)
        return ({k: one(k, a) for k, a in arrays["timed"].items()}, {k: one(k, a) for k, a in arrays["mean"].items()})

    def tangent(self, source, dlogprob=None, dpmf=None):
        """A tangent of ``self.arrays`` (same structure, device arrays in the table's dtype; zero for the other sources,
        the delay edges and the axis edges) for a change of the ``source`` table given per bin, in the table's bin
        order: ``dlogprob`` [N], the change of the log arrival probability; ``dpmf`` [N, D'], the change of the
        normalised delay distribution on the 1 ns delay bins j = 0 .. D' - 1, e.g. the ``dlog_nall`` and ``dpmf``
        columns of ``core.reweight.table_tangents`` placed at the records' bins, with the ``convention`` the table was
        written in (the Mu2e v6 tables: ``"v6"``). dlogprob is relative and carries over to a table made from another
        sample of the same model; dpmf is absolute (a change of the distribution, applied to this table's).

        The timed yield moves by prob x dlogprob; its delay CDF on the edges j - 1/2 by the cumulative sum of the
        delay-distribution change below each edge, for the edges 1 .. D - 1 of the table's D delay bins (edge 0 stays
        0, the edges from D on stay 1); the mean table's channels by d prob and d (prob x mean delay). The table holds
        its distribution on its D delay bins, renormalised there (``_delay_cdf``: delay weights / their sum), so dpmf is
        cut to those bins and renormalised alike: q - pmf_table x sum(q) (the mass beyond the last stored bin is below
        the stock writers' rounding, 1/510 per bin). The quantised stock weights themselves have no derivative. Bins
        with probability 0 get no tangent."""
        if source not in self.timed:
            raise KeyError(f"unknown source {source!r}; known: {list(self.timed)}")
        T = self.timed[source]
        prob = np.asarray(T._yield, np.float64)[:, 0]                 # [N]
        F = np.asarray(T._cdf, np.float64)[:, 0, :]                   # [N, D + 2]
        de = np.asarray(T.delay_edges, np.float64)
        N, E = F.shape
        D = E - 2
        dp = np.zeros(N) if dlogprob is None else prob * np.asarray(dlogprob, np.float64).reshape(N)
        dF = np.zeros((N, E))
        if dpmf is not None:
            q = np.asarray(dpmf, np.float64)
            if q.ndim != 2 or q.shape[0] != N:
                raise ValueError(f"dpmf must have shape [{N}, D'], got {q.shape}")
            q = np.pad(q, ((0, 0), (0, max(0, D - q.shape[1]))))[:, :D]
            ptab = np.diff(F, axis=1)[:, :D]                          # the table's distribution on its D bins
            q = q - ptab * q.sum(1, keepdims=True)                    # renormalised on those bins: rows sum to 0
            dF[:, 1:D + 1] = np.cumsum(q, axis=1)
            dF[:, D] = 0.0                                            # = the sum of q, up to rounding
        dF[prob == 0] = 0.0
        mid = 0.5 * (de[1:] + de[:-1])
        md = np.sum(mid * np.diff(F, axis=1), axis=1)
        dmd = np.sum(mid * np.diff(dF, axis=1), axis=1)
        dt = self.dtype

        def zeros(tree):
            return jax.tree_util.tree_map(jnp.zeros_like, tree)
        out = dict(timed={k: zeros(v) for k, v in self.arrays["timed"].items()},
                   mean={k: zeros(v) for k, v in self.arrays["mean"].items()},
                   edges=zeros(self.arrays["edges"]))
        out["timed"][source]["yield_"] = jnp.asarray(dp[:, None], dt)
        out["timed"][source]["cdf"] = jnp.asarray(dF[:, None, :], dt)
        out["mean"][source]["yield_"] = jnp.asarray(np.stack([dp, dp * md + prob * dmd], -1), dt)
        return out


def _find_bin(edges, v):
    """``arrivals.find_bin`` on the device (both edges inclusive; -1 outside)."""
    i = jnp.searchsorted(edges, v, side="left")
    i = jnp.where(v == edges[0], 1, i)
    return jnp.where((i >= 1) & (i <= edges.shape[0] - 1), i - 1, -1)


# ------------------------------------------------------------------------------------------------ kernel

def _inside_scint(x, y, z, const):
    """The sampled chain's in-scintillator test (``arrivals.inside_scint``): the rounded rectangle minus the fibre
    holes, inside the length."""
    hT, hW, hL, fsep, hrx, hry, _, crad = const
    ax, ay = jnp.abs(x), jnp.abs(y)
    insc = (ax < hT) & (ay < hW) & (jnp.abs(z) < hL)
    insc &= (ax / hrx) ** 2 + ((ay - fsep / 2) / hry) ** 2 >= 1.0
    cx, cy = hT - crad, hW - crad
    return insc & ~((ax > cx) & (ay > cy) & (jnp.hypot(ax - cx, ay - cy) > crad))


def _fibre_angle(dx, dy, x, ry, r):
    """The angle between the in-plane direction and the radius vector of the fibre (the sampled chain's arccos of
    their cosine); atan2 keeps the gradient finite where the cosine is +-1 (arccos' derivative is infinite there)."""
    norm = jnp.hypot(dx, dy) * r
    good = norm > 0
    cross = jnp.where(good, jnp.abs(dx * ry - dy * x), 0.0)
    dot = jnp.where(good, dx * x + dy * ry, 1.0)
    return jnp.where(good, jnp.arctan2(cross, dot), 0.0)


def _safe_norm(a, b):
    """hypot with a zero derivative (not NaN) at the origin."""
    s2 = a * a + b * b
    return jnp.where(s2 > 0, jnp.sqrt(jnp.where(s2 > 0, s2, 1.0)), 0.0)


def _soft_members(x, y, z, const, w):
    """Soft membership (``boundary="soft"``): per point, the weights in (0, 1) of the scintillator and of the fibre
    discs, products of logistic functions of the signed distance to each boundary (negative inside) over ``w``: the
    rounded rectangle (exact distance), the length, and the holes ((F - 1) / |grad F| for the ellipse F = 1, with a
    constant of half the smallest |grad F| on the ellipse added to it in quadrature, so finite at the centre: the
    hole's edge is a few % wider than ``w``, its zero crossing unmoved); the fibre weight is that of the union of the
    discs (one disc when there is one fibre) less the scintillator's. Continuous with a continuous first derivative
    nearly everywhere: the rectangle's distance has a gradient jump on its medial axis, which reaches the corner arcs'
    centres ``crad`` inside the boundary (a jump of the weight's gradient of about sqrt(2) / w x exp(-crad / w): 6e-5
    per mm at crad = 1.75 mm, w = 0.15 mm; O(1 / w) at the corner itself when crad = 0), and its second derivative
    jumps where an arc meets a flat face; the y medial axis of the fibres lies where their weights are nil. Also the
    radius and the centre offset of the fibre nearer in y (the keys of the fibre source, continuous except at y = 0,
    where that weight is nil)."""
    hT, hW, hL, fsep, hrx, hry, frad, crad = const
    ax, ay = jnp.abs(x), jnp.abs(y)
    qx, qy = ax - (hT - crad), ay - (hW - crad)
    d_rr = _safe_norm(jnp.maximum(qx, 0.0), jnp.maximum(qy, 0.0)) + jnp.minimum(jnp.maximum(qx, qy), 0.0) - crad
    in_len = jax.nn.sigmoid(-(jnp.abs(z) - hL) / w)
    insc = jax.nn.sigmoid(-d_rr / w) * in_len
    if hrx > 0 and hry > 0:
        X, Y = ax / hrx, (ay - fsep / 2) / hry
        g = 2.0 * jnp.sqrt((X / hrx) ** 2 + (Y / hry) ** 2 + (0.5 / max(hrx, hry)) ** 2)
        insc = insc * jax.nn.sigmoid((X * X + Y * Y - 1.0) / (g * w))
    ry = jnp.where(y >= 0, y - fsep / 2, y + fsep / 2)
    r = _safe_norm(x, ry)
    f0 = jax.nn.sigmoid((frad - _safe_norm(x, y + fsep / 2)) / w)
    f1 = jax.nn.sigmoid((frad - _safe_norm(x, y - fsep / 2)) / w)
    infb = in_len * (f0 + f1 - f0 * f1 if fsep > 0 else f0) * (1.0 - insc)   # one fibre: f0 == f1, one disc
    return insc, infb, ry, r


def _substeps(rows, ri, frac, hL, const, dtype, soft=None):
    """Per substep: position, time, membership and the continuous keys of every source (kernel A's geometry);
    ``soft`` (a width in mm): the weights of :func:`_soft_members` as the membership."""
    fsep, frad = const[3], const[6]
    p = rows["s"][ri] + rows["d"][ri] * frac[:, None]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    t = rows["t0"][ri] + (rows["t1"][ri] - rows["t0"][ri]) * frac + rows["kdel"][ri] * (z + hL)
    if soft is not None:
        insc, infb, ry, r = _soft_members(x, y, z, const, soft)
        phi = _fibre_angle(rows["d"][ri, 0], rows["d"][ri, 1], x, ry, r)
        keys = {"x": jnp.abs(x), "y": y, "z": z, "beta": rows["beta"][ri], "theta": rows["theta"][ri], "phi": phi,
                "r": r}
        return z, t, keys, {"scint": insc, "ckscint": insc, "ckfiber": infb}
    insc = _inside_scint(x, y, z, const)
    r0, r1 = jnp.hypot(x, y + fsep / 2), jnp.hypot(x, y - fsep / 2)
    in0, in1 = r0 <= frad, r1 <= frad
    ry = jnp.where(in1, y - fsep / 2, y + fsep / 2)
    r = jnp.where(in1, r1, r0)
    phi = _fibre_angle(rows["d"][ri, 0], rows["d"][ri, 1], x, ry, r)
    infb = (jnp.abs(z) < hL) & (in0 | in1) & ~insc
    keys = {"x": jnp.abs(x), "y": y, "z": z, "beta": rows["beta"][ri], "theta": rows["theta"][ri], "phi": phi,
            "r": r}
    member = {"scint": insc, "ckscint": insc, "ckfiber": infb}
    return z, t, keys, member


# ------------------------------------------------------------------------------------------------ boundary terms
#
# Each substep counts through a boolean membership (in the scintillator, or in a fibre), which has no derivative: when
# the segment moves across the strip, the light gained or lost where it crosses a hole, a rounded corner, a face or a
# fibre edge is missing from the tangent. The continuous model behind the substep sum is
#
#     counts = nsub x integral_0^1 1[s + d u in region] g(s + d u) du,       g = E[photons per substep] x dev x prob ...
#
# whose derivative in any input theta adds, at every crossing u_b of the region's boundary {phi = 0} (phi < 0 inside),
# the Leibniz term nsub x g(u_b) x (+-du_b/dtheta) = -nsub x g(u_b) x (dphi/dtheta at fixed u) / |dphi/du|. The kernel
# adds one zero-weight point per crossing at u_b, weighted by the eN x base factor times
#
#     bterm = -nsub x (phi - stop_gradient(phi)) / |dphi/du|
#
# (value exactly 0, tangent the Leibniz factor), so the value is the substep sum unchanged and jacfwd / grad gain the
# boundary term with the table read at the crossing itself. Crossings are solved analytically (planes, the hole
# ellipses, the corner and fibre circles) on stop-gradient copies of the rows. A crossing on a segment end (within
# EDGE_TOL_MM; e.g. a chord clipped to the strip faces) counts half: there the model has a kink if the segment moves
# without its ends, and half is the symmetric derivative (central differences); a caller that re-clips the segment
# keeps its ends on the faces, so the term vanishes (dphi/dtheta = 0) either way. Near-tangent crossings keep their
# full term, with no cutoff or cap: it grows like 1 / |dphi/du| and is integrable over the segment's position (a first
# derivative stays finite on average), but its square is not, so an ensemble sum of squared derivatives (a Fisher
# information) is set by the sample's closest tangency. Callers that need a bounded variance regularise it themselves,
# e.g. by averaging the response over the track position resolution. An exactly tangent segment (|dphi/du| = 0) has no
# crossing (it touches without entering). The conic roots are solved about the point of closest approach (Lagrange
# identity), and |dphi/du| at a root comes from the same solution: float32 keeps a relative error of about
# eps |X| / dist in it, so a crossing within ~sqrt(eps) of tangency (in cosine) can appear, vanish or carry a
# different term than in float64. The derivatives are first order only: the crossing point and |dphi/du| are stop-gradient, so second
# derivatives in the segment ends (Hessians, Newton steps) miss their variation.
#
# Fractional membership (``boundary="fractional"``). The substep sum is a step function of the segment ends: a substep
# counts in full or not at all as a crossing passes its midpoint, while the tangent above is the continuous model's.
# A minimiser that tests its steps on the value (a line search, a damped Newton step) then sees a function whose
# small-scale changes disagree with its gradient. The fractional mode counts each substep by the fraction of its
# interval [m - 1/2, m + 1/2] / nsub inside the region. The membership changes only at crossings, so that fraction is
# the midpoint's membership plus, per crossing in the interval, ``c = 1/2 + s x - [s x >= 0]`` (x the crossing's
# offset from the midpoint in substeps, s = +1 leaving the region, -1 entering; [s x >= 0] takes a crossing on the
# midpoint as the closed region does). The crossing points carry ``c`` (stop-gradient) plus ``bterm``: the value is the
# fraction sum, continuous (c is 0 at the interval's edges and jumps by 1 where the midpoint's membership flips), and
# its tangent is the boundary term above plus c times the derivative of the table read at the crossing (the
# derivative of the fraction sum). s comes from the root's geometry (a plane's side, a conic root's order), not from
# a derivative at the rounded root, which near tangency can vanish or flip. A crossing point reads the table at the
# crossing, not at the midpoint (a quadrature difference of order the table's slope over a substep). Where a crossing
# lies within rounding of a midpoint, [s x >= 0] and the midpoint test of the substep chain can disagree: a spike of
# one substep's light over a window of order eps of a substep.

_CORNERS = ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))
EDGE_TOL_MM = 1e-3          # a crossing within this of a table's outer edge (rounding) is read at that edge


def _centres(fsep):
    """y of the hole and fibre centres: +-fsep/2, or 0 alone for one central fibre."""
    return (0.0,) if fsep == 0 else (fsep / 2, -fsep / 2)


def _plane_root(s0, d0, axis, sig, h):
    """(u where sig x p[axis] = h, whether the segment is not parallel to the plane, |dphi/du|, sign of dphi/du)
    for phi = sig x p[axis] - h."""
    da = sig * d0[:, axis]
    ok = da != 0
    return [(jnp.where(ok, (h - sig * s0[:, axis]) / jnp.where(ok, da, 1.0), -1.0), ok, jnp.abs(da),
             jnp.where(da > 0, 1.0, -1.0))]


def _conic_roots(s0, d0, y0, a, b):
    """The two u where (x / a)^2 + ((y - y0) / b)^2 = 1, each with its existence, |dphi/du| for
    phi = +-((x / a)^2 + ((y - y0) / b)^2 - 1) and the sign of dphi/du for the + sign (-1 at the first root, where the
    segment enters the ellipse, +1 at the second: from the roots' order, which rounding cannot swap near tangency).
    Solved about the point of closest approach to the centre (in the scaled frame): u = u_c +- sqrt(g) / A with
    g = A - (X x D)^2 (Lagrange identity), |dphi/du| = 2 sqrt(g). The cross product is formed directly, so near
    tangency g keeps a relative error of about eps |X| / dist instead of the eps |X|^2 of B^2 - 4AC."""
    X, Y = s0[:, 0] / a, (s0[:, 1] - y0) / b
    DX, DY = d0[:, 0] / a, d0[:, 1] / b
    A = DX * DX + DY * DY
    okA = A > 0
    Ai = jnp.where(okA, A, 1.0)
    uc = -(X * DX + Y * DY) / Ai
    cr = X * DY - Y * DX
    g = A - cr * cr
    ok = okA & (g > 0)
    sg = jnp.sqrt(jnp.where(ok, g, 1.0))
    hh = sg / Ai
    pu = 2.0 * sg
    return [(jnp.where(ok, uc - hh, -1.0), ok, pu, -1.0), (jnp.where(ok, uc + hh, -1.0), ok, pu, 1.0)]


def _boundaries(rows, const, dtype, fractional=False):
    """Per row, the crossings of its segment with the boundary of each source region, in two groups:
    ``"scint"`` (scintillation and scintillator Cerenkov: the rounded rectangle minus the holes, inside the length)
    and ``"ckfiber"`` (inside a fibre disc, inside the length, not in the scintillator). Per group: ``u`` [R, B] the
    crossing parameters, ``valid`` [R, B], ``bterm`` [R, B] (value 0, or with ``fractional`` the substep fraction
    correction; tangent the Leibniz factor; section comment)
    and for ``"ckfiber"`` ``yc`` [B] the centre of the fibre whose keys a crossing reads. The fibre discs are assumed to lie inside their
    holes (as in every table built by ``core``). Invalid candidates carry u = 1/2 (inside the segment), so nothing
    downstream is evaluated far outside it (a masked exp(-mu z) would overflow and poison reverse mode)."""
    hT, hW, hL, fsep, hrx, hry, frad, crad = const
    s, d = rows["s"], rows["d"]
    s0, d0 = jax.lax.stop_gradient(s), jax.lax.stop_gradient(d)
    nsub = rows["nsub"]
    live = nsub > 0
    dlen = jnp.sqrt(jnp.sum(d0 * d0, axis=1))
    utol = EDGE_TOL_MM / jnp.where(dlen > 0, dlen, 1.0)
    cs = _centres(fsep)
    cx, cy = hT - crad, hW - crad

    def scint_parts(x, y, z):
        """Every constraint of the scintillator region, closed (a crossing lies on the boundary of one of them)."""
        parts = {"x+": x <= hT, "x-": -x <= hT, "y+": y <= hW, "y-": -y <= hW, "z+": z <= hL, "z-": -z <= hL}
        for j, c in enumerate(cs if hrx > 0 and hry > 0 else ()):
            parts[f"h{j}"] = ((x / hrx) ** 2 + ((y - c) / hry) ** 2 >= 1.0) | (c * y < 0)
        if crad > 0:
            for k, (sx, sy) in enumerate(_CORNERS):
                parts[f"c{k}"] = ~((sx * x > cx) & (sy * y > cy) & (jnp.hypot(x - sx * cx, y - sy * cy) > crad))
        return parts

    def finish(cands, others):
        """cands: (name, roots, phi(P), surface condition(P0) or None) -> u, valid, bterm [R, B]; each root carries
        the sign of dphi/du (s: +1 leaving the region phi <= 0)."""
        us, vs, bs = [], [], []
        for name, roots, phi, cond in cands:
            for u0, ok, pu, sdir in roots:
                inside = live & ok & (u0 >= -utol) & (u0 <= 1 + utol)
                ui = jnp.where(inside, u0, 0.5)
                p0 = s0 + d0 * ui[:, None]
                x0, y0, z0 = p0[:, 0], p0[:, 1], p0[:, 2]
                v = inside
                for k, c in others(x0, y0, z0).items():
                    if k != name:
                        v &= c
                if cond is not None:
                    v &= cond(x0, y0, z0)
                uv = jnp.where(v, u0, 0.5)        # a safe point for every masked candidate (finite in reverse mode)
                f = phi(s + d * uv[:, None])
                b = -nsub.astype(dtype) * (f - jax.lax.stop_gradient(f)) / jnp.where(v, pu, 1.0)
                # on a segment end (a segment clipped to the strip): half, the symmetric derivative of the kink
                b = b * jnp.where((uv <= utol) | (uv >= 1 - utol), 0.5, 1.0)
                if fractional:
                    # the fraction of the crossing's substep interval inside the region, less its midpoint's
                    # membership (section comment); a crossing within utol outside the segment counts at its end
                    sb = jnp.asarray(sdir, dtype) * jnp.ones_like(uv)
                    ns = nsub.astype(dtype)
                    uc = jnp.clip(uv, 0.0, 1.0)
                    k = jnp.clip(jnp.floor(uc * ns), 0.0, jnp.maximum(ns - 1.0, 0.0))
                    sx = sb * (uc * ns - (k + 0.5))
                    b = b + jax.lax.stop_gradient(0.5 + sx - (sx >= 0).astype(dtype))
                us.append(uv)
                vs.append(v)
                bs.append(jnp.where(v, b, 0.0))
        return jnp.stack(us, 1), jnp.stack(vs, 1), jnp.stack(bs, 1)

    planes = (("x+", 0, 1.0, hT), ("x-", 0, -1.0, hT), ("y+", 1, 1.0, hW), ("y-", 1, -1.0, hW),
              ("z+", 2, 1.0, hL), ("z-", 2, -1.0, hL))
    cand = [(n, _plane_root(s0, d0, ax, sg, h), (lambda P, ax=ax, sg=sg, h=h: sg * P[:, ax] - h), None)
            for n, ax, sg, h in planes]
    for j, c in enumerate(cs if hrx > 0 and hry > 0 else ()):     # the holes: scintillator outside, phi = 1 - ellipse
        cand.append((f"h{j}", [(u, ok, pu, -sd) for u, ok, pu, sd in _conic_roots(s0, d0, c, hrx, hry)],
                     lambda P, c=c: 1.0 - (P[:, 0] / hrx) ** 2 - ((P[:, 1] - c) / hry) ** 2,
                     lambda x, y, z, c=c: c * y >= 0))
    if crad > 0:                        # the rounded corners: inside the arc within the corner square
        for k, (sx, sy) in enumerate(_CORNERS):
            X, Y = sx * cx, sy * cy
            cand.append((f"c{k}", _conic_roots(s0 - jnp.asarray([X, 0.0, 0.0], dtype), d0, Y, crad, crad),
                         lambda P, X=X, Y=Y: ((P[:, 0] - X) ** 2 + (P[:, 1] - Y) ** 2) / crad ** 2 - 1.0,
                         lambda x, y, z, sx=sx, sy=sy: (sx * x >= cx) & (sy * y >= cy)))
    out = {"scint": finish(cand, scint_parts) + (None,)}

    # fibre Cerenkov: inside a disc (y = yc, radius frad), inside the length, not in the scintillator
    def fibre_parts(x, y, z):
        return {"z+": z <= hL, "z-": -z <= hL}

    fc, yc = [], []
    for c in (cs if frad > 0 else ()):
        others_out = [c2 for c2 in cs if c2 != c]

        def cond(x, y, z, others_out=others_out):
            v = ~_inside_scint(x, y, jnp.zeros_like(z), const)
            for c2 in others_out:
                v &= jnp.hypot(x, y - c2) >= frad
            return v
        fc.append((f"f{c}", _conic_roots(s0, d0, c, frad, frad),
                   lambda P, c=c: (P[:, 0] ** 2 + (P[:, 1] - c) ** 2) / frad ** 2 - 1.0, cond))
        yc += [c, c]

    def in_fibre(x, y, z):
        return (jnp.hypot(x, y + fsep / 2) <= frad) | (jnp.hypot(x, y - fsep / 2) <= frad)

    for n, ax, sg, h in planes[4:]:
        fc.append((n, _plane_root(s0, d0, ax, sg, h), (lambda P, ax=ax, sg=sg, h=h: sg * P[:, ax] - h),
                   lambda x, y, z: in_fibre(x, y, z) & ~_inside_scint(x, y, jnp.zeros_like(z), const)))
        yc.append(np.nan)               # NaN: the disc the substep chain would pick (``_substeps``)
    out["ckfiber"] = finish(fc, fibre_parts) + (np.asarray(yc, np.float64),)
    return out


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




def _clip_edge(v, e):
    """``v`` moved onto the outer edge of ``e`` when within ``EDGE_TOL_MM`` outside it (a crossing on the strip's
    surface, rounded): its table read is the edge's, not out of domain."""
    lo, hi = e[0], e[-1]
    v = jnp.where((v < lo) & (v >= lo - EDGE_TOL_MM), lo, v)
    return jnp.where((v > hi) & (v <= hi + EDGE_TOL_MM), hi, v)


def _kernel(et, SB, n_slots, chunk, interpolation, with_hist, hist_sources=TABLES, boundary=True):
    """The jitted kernel of one table set and shape (cached on the table): rows, reference times, grid and the table
    arrays are arguments; the axes, strip constants and shapes are fixed."""
    key = (SB, n_slots, chunk, interpolation, with_hist, tuple(hist_sources), boundary)
    if key in et._kernels:
        return et._kernels[key]
    from hepsimlib.expected.table import Steps
    dtype, const, order = et.dtype, et.const, et.order
    nearest = interpolation == "nearest"
    hL, fsep, frad = const[2], const[3], const[6]
    nchunks = SB // chunk
    soft = boundary[1] if isinstance(boundary, tuple) else None
    bconst = et.boundary_const          # soft: the fibre discs end where the radius axis does (at the core, if so)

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

        def add(carry, i, name, keys, use, wraw, t, slot, base=None, inside=None):
            """Accumulate one source's expected arrivals of points with weights ``wraw`` where ``use``; ``base`` (the
            probability factor) counts clamped points (only where ``inside``, if given)."""
            counts, tsum, hist, clamped, by_src = carry
            tm = mean[name]
            pos, ok = _source_positions(tm, order[name], keys, edges, nearest)
            use = use & ok
            safe = jnp.stack([cc[0] for cc in tm.centres])
            pos = as_float(jnp.where(use[:, None], pos, safe[None, :]), dtype)
            w = jnp.where(use, wraw, 0.0)
            # the table's centres and edges are float64 host values: keep every product in ``dtype``
            y = as_float(tm.interpolate_yield(pos), dtype)                       # [n, 2]: prob, prob x delay
            a = w * y[:, 0]
            counts = counts.at[slot].add(a)
            by_src = by_src.at[i, slot].add(a)
            tsum = tsum.at[slot].add(a * t + w * y[:, 1])
            if base is not None:
                hit = use & (y[:, 0] * base > 1.0)
                clamped = clamped + jnp.sum(hit if inside is None else hit & inside)
            if with_hist and name in hist_sources:
                resp = timed[name].expected(Steps(pos, w, t - grid_t0[slot], use))
                F = _cum_at(as_float(resp.cum[:, 0, :], dtype), as_float(resp.delay_edges, dtype),
                            grid_edges[None, :] - as_float(resp.times, dtype)[:, None])
                hist = hist.at[slot].add(as_float(jnp.diff(F, axis=1), dtype))
            return counts, tsum, hist, clamped, by_src

        def body(carry, c):
            idx = c * chunk + jnp.arange(chunk)
            ri = ri_all[idx]
            valid = idx < total
            k = idx - first[ri]
            frac = (k.astype(dtype) + 0.5) / jnp.maximum(nsub[ri], 1).astype(dtype)
            frac = jnp.where(valid, frac, 0.5)       # capacity padding: inside its row (finite, zero-weight)
            z, t, keys, member = _substeps(rows, ri, frac, hL, const if soft is None else bconst, dtype, soft)
            slot = rows["slot"][ri]
            base = rows["dev"][ri] * jnp.exp(-rows["mu"][ri] * z)
            if soft is not None:
                # weighted points, outside the strip too: keys held at the table's edges (the light there is the
                # edge's, times a weight that falls off over the soft width)
                for a in ("x", "y", "z", "r") if "r" in edges else ("x", "y", "z"):
                    keys[a] = jnp.clip(keys[a], edges[a][0], edges[a][-1])
                for i, name in enumerate(TABLES):
                    carry = add(carry, i, name, keys, valid, eN[ri, i] * base * member[name], t, slot, base,
                                member[name] > 0.5)   # clamped: points inside the source's region
                return carry, None
            for i, name in enumerate(TABLES):
                carry = add(carry, i, name, keys, valid & member[name], eN[ri, i] * base, t, slot, base)
            return carry, None

        zero = jnp.zeros(n_slots, dtype)
        init = (zero, zero, jnp.zeros((n_slots, G if with_hist else 0), dtype), jnp.zeros((), jnp.int64),
                jnp.zeros((len(TABLES), n_slots), dtype))
        carry, _ = jax.lax.scan(body, init, jnp.arange(nchunks))

        if boundary is True or boundary == "fractional":
            # one point per crossing of a region boundary, carrying the Leibniz term in its tangent (zero weight, or
            # with "fractional" the substep fraction correction)
            groups = _boundaries(rows, et.boundary_const, dtype, fractional=boundary == "fractional")
            for group, (U, V, BT, YC) in groups.items():
                srcs = ("scint", "ckscint") if group == "scint" else ("ckfiber",)
                B = U.shape[1]
                n = R * B
                bc = min(chunk, 1 << int(np.ceil(np.log2(max(n, 1)))))     # few rows: no scan over a full chunk
                nb = -(-n // bc)
                pad = nb * bc - n
                U, V, BT = (jnp.pad(a.reshape(-1), (0, pad)) for a in (U, V, BT))
                RI = jnp.pad(jnp.repeat(jnp.arange(R), B), (0, pad))
                COL = jnp.pad(jnp.tile(jnp.arange(B), R), (0, pad))

                def bbody(carry, c, U=U, V=V, BT=BT, RI=RI, COL=COL, YC=YC, srcs=srcs, bc=bc):
                    idx = c * bc + jnp.arange(bc)
                    ri, u, use, bt = RI[idx], U[idx], V[idx], BT[idx]
                    p = rows["s"][ri] + rows["d"][ri] * u[:, None]
                    x, y, z = p[:, 0], p[:, 1], p[:, 2]
                    t = rows["t0"][ri] + (rows["t1"][ri] - rows["t0"][ri]) * u + rows["kdel"][ri] * (z + hL)
                    slot = rows["slot"][ri]
                    base = rows["dev"][ri] * jnp.exp(-rows["mu"][ri] * z)
                    keys = {"x": _clip_edge(jnp.abs(x), edges["x"]), "y": _clip_edge(y, edges["y"]),
                            "z": _clip_edge(z, edges["z"]), "beta": rows["beta"][ri], "theta": rows["theta"][ri]}
                    if YC is not None:
                        yc = jnp.asarray(YC, dtype)[COL[idx]]
                        pick = jnp.where(jnp.hypot(x, y - fsep / 2) <= frad, fsep / 2, -fsep / 2)
                        ry = y - jnp.where(jnp.isnan(yc), pick, yc)
                        r = jnp.hypot(x, ry)
                        keys["phi"] = _fibre_angle(rows["d"][ri, 0], rows["d"][ri, 1], x, ry, r)
                        keys["r"] = _clip_edge(r, edges["r"])
                    for name in srcs:
                        i = TABLES.index(name)
                        carry = add(carry, i, name, keys, use, eN[ri, i] * base * bt, t, slot)
                    return carry, None

                carry, _ = jax.lax.scan(bbody, carry, jnp.arange(nb))
        return carry

    fn = jax.jit(kernel)
    et._kernels[key] = fn
    return fn


def capacity(nsub, chunk=DEFAULT_CHUNK):
    """Substep capacity for rows with these substep counts: a power of two, at least (and a multiple of) ``chunk``."""
    n = int(np.sum(np.asarray(nsub)))
    return max(chunk, 1 << int(np.ceil(np.log2(max(n, 1)))))


ROW_INPUTS = ("s", "d", "t0", "t1", "beta", "theta", "dev", "mu", "kdel", "avg", "nsub", "slot")


def expected_arrivals(et, rows, n_slots, *, t_ref=None, grid=None, interpolation="linear", chunk=DEFAULT_CHUNK,
                      SB=None, arrays=None, hist_sources=TABLES, boundary=True, soft_width=SOFT_WIDTH_MM):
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
    ``jax.jit``/``jax.grad`` with concrete ``nsub`` and ``slot`` and a given ``SB``). ``boundary`` (default True):
    the boundary term of the derivatives in the segment ends (module docstring); it adds ``6 + 2 x holes + 8``
    (rounded corners) scintillator and ``2 + 2 x fibres`` fibre crossing points per row (zero weight, no change to the
    values). ``boundary="fractional"``: the same points and derivatives, and each substep counts the fraction of its
    interval inside the region (section comment above ``_boundaries``), so the values are continuous in the segment
    ends, as a minimiser that tests its steps on the value needs; they differ from the sampled chain's substep sum
    (True, False) by that quadrature. Their cost is per row: about 6 % on rows of a few hundred substeps, more than the
    substeps themselves on rows of ~10 (short simulation steps), so a caller that needs no position derivatives should
    turn it off. ``boundary="soft"``: no crossing points; each substep weighs by a smooth membership instead
    (:func:`_soft_members`: logistic functions of the signed distances to the strip's faces, rounded corners, holes,
    ends and fibres over ``soft_width`` mm), so values and their first derivatives are continuous in the segment (the
    tables' multilinear kinks, the keys held at the tables' edges outside the strip and the small kinks noted at
    :func:`_soft_members` aside): the boundaries blurred over a few ``soft_width``, a different model from
    the substep sum's (no first-order shift of a plane boundary; curved ones by about ``soft_width^2 / radius``). The
    rows must then reach a few ``soft_width`` past the strip (a segment cut at a face loses the outer half of its
    edge, and its cut point carries no term), and ``soft_width`` should be at least a substep (0.1 mm), so that the
    substep sum resolves the edge.
    It requires table edges that cover the strip (|x| to the face, y across the width, z over the length;
    ``ExpectedTable.edge_gaps`` lists any shortfall), as every table built by ``core`` does. A fibre radius axis that
    ends inside the fibre (at the core) is allowed: the fibre light ends at that edge, and so does its boundary term.
    Near-tangent crossings keep their full term (no cutoff; section comment above ``_boundaries``): a caller that sums
    squared derivatives over an ensemble regularises them itself, e.g. by averaging over the track position resolution.

    The position derivatives are first order only (the crossing points are stop-gradient: Hessians in ``s`` and ``d``
    miss their variation). A crossing on a segment end counts half, the symmetric derivative of the kink a segment
    moved without its ends makes there. That matches a caller that clips the segment on the host and moves the clipped
    segment (central differences of the same rows); a caller that re-clips inside the differentiated code keeps the
    ends on the faces, and the term vanishes there anyway.
    """
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {INTERPOLATIONS}")
    if boundary is None:                # the earlier bool(boundary) reading of None
        boundary = False
    if boundary not in BOUNDARIES:
        raise ValueError(f"boundary must be one of {BOUNDARIES}, not {boundary!r}")
    missing = {"s", "d", "t0", "t1", "beta", "theta", "dev", "avg", "nsub", "slot"} - set(rows)
    if missing:
        raise ValueError(f"rows lack {sorted(missing)}")
    if set(hist_sources) - set(TABLES):
        raise ValueError(f"hist_sources must be among {TABLES}")
    if boundary and et.edge_gaps:
        raise ValueError(f"the table's edges stop short of the strip ({et.edge_gaps}: axis -> (low, high) shortfall "
                         "in mm), so the table edge, not the face, bounds the light and its boundary term is missing; "
                         "use boundary=False")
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
    if boundary == "soft":
        if not (soft_width > 0 and math.isfinite(soft_width)):
            raise ValueError("soft_width must be positive and finite")
        mode = ("soft", float(soft_width))
    else:
        mode = "fractional" if boundary == "fractional" else bool(boundary)
    fn = _kernel(et, SB, int(n_slots), int(chunk), interpolation, with_hist, tuple(hist_sources), mode)
    counts, tsum, hist, clamped, by_src = fn(r, t_ref, g0, ge, et.arrays if arrays is None else arrays)
    t_ref = jnp.asarray(t_ref)          # mean time in t_ref's precision (relative part in dtype)
    mt = t_ref + jnp.where(counts > 0, tsum / jnp.where(counts > 0, counts, 1.0), 0.0).astype(t_ref.dtype)
    out = dict(counts=counts, tsum=tsum, mean_time=mt, clamped=clamped, source_counts=by_src)
    if with_hist:
        out["hist"] = hist
    return out
