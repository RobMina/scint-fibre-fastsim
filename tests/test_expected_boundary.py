"""Expected mode: the derivative in the segment position holds the boundary term of the substep membership (fibre
holes, rounded corners, strip faces and ends, fibre discs), and the values do not change.

The reference is the continuous model behind the substep sum: the same kernel with substeps 10 times finer, differenced
over a large step (central differences at h and h/2, Richardson-extrapolated) and summed over many crossings per
ensemble, so one substep crossing a boundary is a small part of the difference. Each ensemble is skewed about what it
crosses (a hole, a corner, a side face, a strip end), so a transverse move changes the light it collects."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected.table")
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim.response import arrivals as A  # noqa: E402
from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402

DTYPES = ("float32", "float64")
HT, HW, HL = 9.64, 25.42, 1000.0
FSEP, HRX, HRY, FRAD, CRAD = 26.0, 2.0, 1.0, 0.7, 1.75
SUBSTEP_MM = 0.1                    # the Mu2e substep length
REF_FACTOR = 10                     # the reference's substeps are this much finer
H_MM = 0.3                          # the reference's large step (and h / 2)
CHUNK = 1 << 12
AVG = (2.0e5, 5.0e4, 5.0e4)         # photons per row and source: above half a photon per substep in the reference
DIRS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
# what each ensemble's transverse (or, for "end", longitudinal) moves cross
MOVES = {"holes": ("x", "y"), "corners": ("y",), "width": ("x", "y"), "end": ("z",)}
ALONG = {("holes", "x"), ("width", "y")}            # moves along the chords themselves


def smooth_table(n_fibers=2, seed=7):
    """A toy table with smooth arrival probabilities and mean delays (so differences resolve the boundary term rather
    than bin-to-bin noise); the x edges end on the face, as tables built by ``core``."""
    edges = {"x": np.linspace(0, HT, 9), "y": np.linspace(-HW, HW, 27), "z": np.linspace(-HL, HL, 11),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, FRAD, 4)}
    rng = np.random.default_rng(seed)
    j = np.arange(40)

    def tab(names, prob, tau):
        g = np.meshgrid(*[0.5 * (edges[k][1:] + edges[k][:-1]) for k in names], indexing="ij")
        p = prob(*g).ravel()
        t = tau(*g).ravel()
        d = np.rint(30 * np.exp(-j[None, :] / t[:, None]) * rng.uniform(0.9, 1.1, (p.size, 1))).astype(np.uint8)
        e = np.zeros((p.size, 1), np.uint8)
        return A.SourceTable(p.astype(np.float32), d, d.sum(1, dtype=np.int32), e, e.sum(1, dtype=np.int32))

    T = {"scint": tab(A.ORDER["scint"],
                      lambda x, y, z: 4e-3 * (1 + 0.3 * np.cos(y / 7) + 0.2 * x / HT) * np.exp(-(z + HL) / 4000),
                      lambda x, y, z: 4 + np.cos(y / 6) + 0.5 * x / HT + z / 1000),
         "ckscint": tab(A.ORDER["ckscint"], lambda x, y, z, b: 2e-3 * (1 + 0.2 * np.sin(y / 5)) * (0.5 + b),
                        lambda x, y, z, b: 3 + 0.5 * np.sin(y / 8)),
         "ckfiber": tab(A.ORDER["ckfiber"],
                        lambda b, th, ph, r, z: 3e-3 * (1 + 0.3 * np.cos(ph)) * (1 - 0.3 * r / FRAD),
                        lambda b, th, ph, r, z: 2 + 0.5 * np.cos(ph) + z / 2000)}
    return A.PhotonTable(HT, HW, HL, FSEP if n_fibers == 2 else 0.0, HRX, HRY, FRAD, CRAD, edges, T,
                         n_fibers=n_fibers)


def ensembles(n_fibers=2, n=80, seed=11):
    """Rows (table frame, one slot each), the ensemble of each row and its sign in the ensemble's total (the corner
    rows near y < 0 count negative: they mirror those near y > 0, so the totals do not cancel).

    Every crossing stays clear of tangency over the reference's steps (|move| <= H_MM): at a tangent crossing the
    derivative of the light has an integrable 1/sqrt spike, which a sample of tens of crossings resolves at a point
    (the derivative) but not over a step (the difference)."""
    rng = np.random.default_rng(seed)
    cs = (FSEP / 2, -FSEP / 2) if n_fibers == 2 else (0.0,)
    m = H_MM + 0.05                     # margin to a tangent

    def thick(y, dz):           # through the thickness at y (in the middle), ends on the faces (a clipped chord)
        k = len(y)
        d = np.c_[np.full(k, 2 * HT), rng.normal(0, 0.05, k), dz]
        return np.c_[np.full(k, -HT), y - 0.5 * d[:, 1], rng.uniform(-600, 600, k)], d

    # across a hole and its fibre, below their centres
    parts = {"holes": thick(rng.choice(cs, n) + rng.uniform(-(FRAD - m), 0.05, n), rng.normal(0, 4, n))}
    # through both corner arcs of one side (and, below the arcs, ending on the faces)
    side = rng.choice([-1.0, 1.0], n)
    parts["corners"] = thick(side * (HW - CRAD + rng.uniform(-H_MM, CRAD - m, n)), rng.normal(0, 4, n))
    # across the width past both side faces: through a fibre and its hole, a hole only, neither, the corner arcs
    q = n // 4
    x = np.concatenate([rng.uniform(-(FRAD - m), 0.05, q), rng.uniform(FRAD + m, HRX - m, q),
                        rng.uniform(HRX + m, HT - CRAD - m, q), rng.uniform(HT - CRAD + 0.1, HT - m, n - 3 * q)])
    d = np.c_[rng.normal(0, 0.002, n), np.full(n, 2 * HW + 6), rng.normal(0, 5, n)]
    parts["width"] = (np.c_[x - 0.5 * d[:, 0], np.full(n, -HW - 3), rng.uniform(-600, 600, n)], d)
    # through the strip end z = +HL, tilted along the length (between the holes, clear of the corners)
    s, d = thick(rng.uniform(-HW + 4, HW - 4, n), rng.uniform(6, 14, n))
    s[:, 2] = HL - d[:, 2] * rng.uniform(0.2, 0.6, n)
    parts["end"] = (s, d)
    s = np.concatenate([v[0] for v in parts.values()])
    d = np.concatenate([v[1] for v in parts.values()])
    R = len(s)
    t0 = rng.uniform(0, 50, R)
    rows = {"s": s, "d": d, "t0": t0, "t1": t0 + np.linalg.norm(d, axis=1) / 299.79, "beta": np.full(R, 0.99),
            "theta": np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)), "dev": np.ones(R),
            "mu": np.zeros(R), "avg": np.tile(AVG, (R, 1)), "slot": np.arange(R)}
    which = np.repeat(list(parts), [len(v[0]) for v in parts.values()])
    sign = np.ones(R)
    sign[which == "corners"] = side
    return rows, which, sign


def subset(rows, step=8):
    """Every ``step``-th row, slots renumbered."""
    r = {k: v[::step] for k, v in rows.items()}
    r["slot"] = np.arange(len(r["slot"]))
    return r


def nsub_of(rows, factor=1):
    return factor * np.maximum((np.linalg.norm(rows["d"], axis=1) / SUBSTEP_MM).astype(np.int64), 1)


def per_source(et, rows, nsub, shift, boundary=True, chunk=CHUNK):
    """Source counts [3, R] per photon of each row (counts / (E[photons per substep] x nsub)): the continuous model's
    integral, so substep counts of the same segment compare."""
    r = dict(rows, s=jnp.asarray(rows["s"], et.dtype) + shift, nsub=nsub)
    o = EJ.expected_arrivals(et, r, len(nsub), chunk=chunk, SB=EJ.capacity(nsub, chunk), boundary=boundary)
    norm = np.stack([np.asarray(EJ.expected_per_substep(jnp.asarray(rows["avg"][:, i], jnp.float64), nsub))
                     for i in range(3)]) * nsub
    return o["source_counts"] / jnp.asarray(norm, o["source_counts"].dtype)


def totals(src, which):
    """[ensemble, source] signed sums (``which`` = (ensemble, sign) per row)."""
    ens, sign = which
    src = src * jnp.asarray(sign, src.dtype)
    return jnp.stack([src[:, np.asarray(ens == e)].sum(1) for e in MOVES])


@lru_cache(maxsize=None)
def tables(nf):
    """The toy table and its ExpectedTable per dtype, shared by the tests (their compiled kernels are cached on it)."""
    L = smooth_table(nf)
    return L, {dt: EJ.ExpectedTable(L, dt) for dt in DTYPES}


@lru_cache(maxsize=None)
def reference(nf):
    """Table, rows, ensembles and per move the reference derivative [ensemble, source] with its Richardson size."""
    L, ets = tables(nf)
    rows, ens, sign = ensembles(nf)
    which = (ens, sign)
    et = ets["float64"]
    nref = nsub_of(rows, REF_FACTOR)
    ref = {}
    for k, e in DIRS.items():
        e = np.asarray(e)
        v = {h: np.asarray(totals(per_source(et, rows, nref, h * e, chunk=1 << 14), which))
             for h in (H_MM, -H_MM, H_MM / 2, -H_MM / 2)}
        d1 = (v[H_MM] - v[-H_MM]) / (2 * H_MM)
        d2 = (v[H_MM / 2] - v[-H_MM / 2]) / H_MM
        ref[k] = (4 * d2 - d1) / 3, np.abs(d2 - d1)           # Richardson; its size as an error scale
    return L, rows, which, ref


@pytest.fixture(scope="module", params=(2, 1), ids=("two-fibres", "one-fibre"))
def case(request):
    return reference(request.param)


@pytest.fixture(scope="module")
def case2():
    """Two fibres only: the tests whose subject does not depend on the fibre layout."""
    return reference(2)


def jac_totals(L, rows, which, dtype, boundary=True):
    et = tables(L.n_fibers)[1][dtype]
    nsub = nsub_of(rows)
    out = {}
    for k, e in DIRS.items():
        e = jnp.asarray(e, dtype)
        out[k] = np.asarray(jax.jacfwd(lambda a: totals(per_source(et, rows, nsub, a * e, boundary), which))(
            jnp.asarray(0.0, dtype)), np.float64)
    return out


@pytest.mark.parametrize("dtype", DTYPES)
def test_transverse_derivative_matches_the_continuous_model(case, dtype):
    L, rows, which, ref = case
    jac = jac_totals(L, rows, which, dtype)
    old = jac_totals(L, rows, which, dtype, boundary=False)
    for i, ens in enumerate(MOVES):
        for k in MOVES[ens]:
            fd, err = ref[k]
            # a chord moved along itself keeps its fibre light, but the fibre key phi swings by pi over ~|offset|
            # from the fibre axis, which the 0.1 mm substeps' interior (not boundary) derivative does not resolve
            srcs = [s for s in range(3) if not (s == 2 and (ens, k) in ALONG)]
            # the scale of the move: the largest reference derivative or boundary term over the sources, so a source
            # whose entry and exit terms nearly cancel (e.g. Cerenkov light under an odd table) is held to it
            scale = max(max(abs(fd[i, s]), abs(jac[k][i, s] - old[k][i, s])) for s in srcs)
            for s in srcs:
                if max(abs(fd[i, s]), abs(jac[k][i, s] - old[k][i, s])) < 1e-5:    # e.g. a fibre never reached
                    continue
                assert abs(jac[k][i, s] - fd[i, s]) < 0.03 * scale + 3 * err[i, s], (ens, k, s, jac[k][i, s],
                                                                                      fd[i, s], old[k][i, s], scale)
    # the substep membership alone misses the boundary term: through the holes and the corners, at the strip end
    for ens, k in (("holes", "y"), ("corners", "y"), ("end", "z")):
        i = list(MOVES).index(ens)
        fd = ref[k][0][i, 0]
        assert abs(old[k][i, 0] - fd) > 0.5 * abs(fd), (ens, k, old[k][i, 0], fd)


def test_mean_time_derivative_matches_the_continuous_model(case2):
    # scintillation only (the mean time of one source does not depend on the photons per substep)
    L, rows, which, _ = case2
    keep = np.isin(which[0], ("holes", "width"))
    r = subset({k: v[keep] for k, v in rows.items()}, 2)
    r["avg"] = np.c_[r["avg"][:, 0], np.zeros((len(r["slot"]), 2))]
    et = tables(2)[1]["float64"]

    def mt(nsub, a, e, chunk=CHUNK):
        o = EJ.expected_arrivals(et, dict(r, s=jnp.asarray(r["s"]) + a * jnp.asarray(e), nsub=nsub), len(nsub),
                                 chunk=chunk, SB=EJ.capacity(nsub, chunk))
        return jnp.mean(o["mean_time"])

    for k in ("x", "y"):
        e = DIRS[k]
        nref = nsub_of(r, REF_FACTOR)
        v = {h: float(mt(nref, h, e, 1 << 14)) for h in (H_MM, -H_MM, H_MM / 2, -H_MM / 2)}
        d1 = (v[H_MM] - v[-H_MM]) / (2 * H_MM)
        d2 = (v[H_MM / 2] - v[-H_MM / 2]) / H_MM
        fd = (4 * d2 - d1) / 3
        jac = float(jax.jacfwd(lambda a: mt(nsub_of(r), a, e))(0.0))
        assert abs(jac - fd) < 0.03 * abs(fd) + 3 * abs(d2 - d1) + 1e-5, (k, jac, fd, d1, d2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_do_not_change(case2, dtype):
    L, rows, _, _ = case2
    rows = subset(rows, 4)
    et = tables(2)[1][dtype]
    nsub = nsub_of(rows)
    R = len(nsub)
    grid = (jnp.zeros(R), jnp.arange(-5.0, 160.0, 1.0))
    on, off = (EJ.expected_arrivals(et, dict(rows, nsub=nsub), R, grid=grid, chunk=CHUNK, boundary=b)
               for b in (True, False))
    for k in ("counts", "tsum", "mean_time", "hist", "source_counts", "clamped"):
        np.testing.assert_array_equal(np.asarray(on[k]), np.asarray(off[k]), err_msg=k)


def test_histogram_carries_the_boundary_term(case2):
    # with a grid that holds every arrival, the histogram's total has the derivative of the counts
    L, rows, _, _ = case2
    rows = subset(rows, 8)
    et = tables(2)[1]["float64"]
    nsub = nsub_of(rows)
    R = len(nsub)
    grid = (jnp.zeros(R), jnp.arange(-5.0, 200.0, 1.0))

    def f(a):
        o = EJ.expected_arrivals(et, dict(rows, s=jnp.asarray(rows["s"]) + a * jnp.asarray(DIRS["y"]), nsub=nsub),
                                 R, grid=grid, chunk=CHUNK)
        return jnp.stack([o["counts"].sum(), o["hist"].sum()])

    np.testing.assert_allclose(f(0.0)[1], f(0.0)[0], rtol=1e-9)
    j = np.asarray(jax.jacfwd(f)(0.0))
    np.testing.assert_allclose(j[1], j[0], rtol=1e-8)


def test_reverse_mode_matches_forward_mode(case2):
    L, rows, which, _ = case2
    rows, which = subset(rows, 8), (which[0][::8], which[1][::8])
    et = tables(2)[1]["float64"]
    nsub = nsub_of(rows)
    w = np.random.default_rng(2).uniform(0.5, 1.5, (len(MOVES), 3))

    def f(s, d):
        r = dict(rows, s=s, d=d, nsub=nsub)
        o = EJ.expected_arrivals(et, r, len(nsub), chunk=CHUNK, SB=EJ.capacity(nsub, CHUNK))
        return jnp.sum(totals(o["source_counts"], which) * w)

    s, d = jnp.asarray(rows["s"]), jnp.asarray(rows["d"])
    gs, gd = jax.grad(f, argnums=(0, 1))(s, d)
    assert np.isfinite(np.asarray(gs)).all() and np.isfinite(np.asarray(gd)).all()
    for k, e in DIRS.items():
        e = jnp.asarray(e)
        fwd = float(jax.jacfwd(lambda a: f(s + a * e, d))(0.0))
        assert float(jnp.sum(gs * e)) == pytest.approx(fwd, rel=1e-8)
