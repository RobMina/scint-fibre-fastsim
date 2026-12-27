"""Expected mode: the derivative in the segment position holds the boundary term of the substep membership (fibre
holes, rounded corners, strip faces and ends, fibre discs), and the values do not change.

The reference is the continuous model behind the substep sum: the same kernel with substeps 10 times finer and no
boundary term (``boundary=False``: the values only), differenced over a large step (central differences at h and h/2,
Richardson-extrapolated) and summed over many crossings per ensemble, so one substep crossing a boundary is a small part
of the difference. Each ensemble is skewed about what it crosses (a hole, a corner, a side face, a strip end), so a
transverse move changes the light it collects."""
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
# the tilts (moves of the end vector d) each ensemble's check uses: across the hole or corner, across the width,
# through the end
TILTS = {"holes": ("y",), "corners": ("y",), "width": ("x",), "end": ("z",)}
N_PR, N_FULL = 40, 80               # crossings per ensemble: pull-request CI, nightly (slow)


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


def ensembles(n_fibers=2, n=N_FULL, seed=11):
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


def per_source(et, rows, nsub, shift, boundary=True, chunk=CHUNK, tilt=False):
    """Source counts [3, R] per photon of each row (counts / (E[photons per substep] x nsub)): the continuous model's
    integral, so substep counts of the same segment compare. ``shift`` moves the start s (or, with ``tilt``, the end
    vector d)."""
    s, d = jnp.asarray(rows["s"], et.dtype), jnp.asarray(rows["d"], et.dtype)
    r = dict(rows, s=s, d=d + shift, nsub=nsub) if tilt else dict(rows, s=s + shift, d=d, nsub=nsub)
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
def reference(nf, n, tilt=False):
    """Table, rows, ensembles, per direction the reference derivative [ensemble, source] with its Richardson size, and
    the boundary-off float64 Jacobian [ensemble, source, direction] (the substep membership alone). Every direction
    runs on all rows (one shape: one compiled kernel); each check reads only the ensembles that use the direction."""
    L, ets = tables(nf)
    rows, ens, sign = ensembles(nf, n)
    which = (ens, sign)
    et = ets["float64"]
    use = TILTS if tilt else MOVES
    ref = {}
    nref = nsub_of(rows, REF_FACTOR)
    for k, e in DIRS.items():
        if not any(k in use[m] for m in use):
            continue
        e = np.asarray(e)
        v = {h: np.asarray(totals(per_source(et, rows, nref, h * e, boundary=False, chunk=1 << 14, tilt=tilt), which))
             for h in (H_MM, -H_MM, H_MM / 2, -H_MM / 2)}
        d1 = (v[H_MM] - v[-H_MM]) / (2 * H_MM)
        d2 = (v[H_MM / 2] - v[-H_MM / 2]) / H_MM
        ref[k] = (4 * d2 - d1) / 3, np.abs(d2 - d1)           # Richardson; its size as an error scale
    old = jac_totals(L, rows, which, "float64", boundary=False, tilt=tilt)
    return L, rows, which, ref, old


@pytest.fixture(scope="module")
def case2():
    """Two fibres only: the tests whose subject does not depend on the fibre layout."""
    L, rows, which, _, _ = reference(2, N_PR)
    return L, rows, which


def jac_totals(L, rows, which, dtype, boundary=True, tilt=False):
    """d totals / d move [ensemble, source, direction] (one jacfwd over the three directions)."""
    et = tables(L.n_fibers)[1][dtype]
    nsub = nsub_of(rows)
    f = lambda a: totals(per_source(et, rows, nsub, a, boundary, tilt=tilt), which)  # noqa: E731
    return np.asarray(jax.jacfwd(f)(jnp.zeros(3, dtype)), np.float64)


def check_against_reference(jac, old, ref, use, along=frozenset()):
    for i, ens in enumerate(MOVES):
        for k in use[ens]:
            j = "xyz".index(k)
            fd, err = ref[k]
            # a chord moved along itself keeps its fibre light, but the fibre key phi swings by pi over ~|offset|
            # from the fibre axis, which the 0.1 mm substeps' interior (not boundary) derivative does not resolve
            srcs = [s for s in range(3) if not (s == 2 and (ens, k) in along)]
            # the scale of the move: the largest reference derivative or boundary term over the sources, so a source
            # whose entry and exit terms nearly cancel (e.g. Cerenkov light under an odd table) is held to it. A move
            # along the chords (ends on the faces) has a near-zero derivative by symmetry, and the reference's ends
            # cross the faces substep by substep: it is held to the scale of the ensemble's moves.
            bt = jac[:, :, j] - old[:, :, j]
            moves = [(k2, s) for k2 in use[ens] for s in srcs] if (ens, k) in along else [(k, s) for s in srcs]
            scale = max(max(abs(ref[k2][0][i, s]), abs(jac[i, s, "xyz".index(k2)] - old[i, s, "xyz".index(k2)]))
                        for k2, s in moves)
            for s in srcs:
                if max(abs(fd[i, s]), abs(bt[i, s])) < 1e-5:    # e.g. a fibre never reached
                    continue
                assert abs(jac[i, s, j] - fd[i, s]) < 0.03 * scale + 3 * err[i, s], (ens, k, s, jac[i, s, j],
                                                                                    fd[i, s], old[i, s, j], scale)


TRANSVERSE = [pytest.param(2, "float32", N_PR, id="two-fibres-float32"),
              pytest.param(2, "float64", N_PR, id="two-fibres-float64")] + [
    pytest.param(1, dt, N_PR, id=f"one-fibre-{dt}", marks=pytest.mark.slow) for dt in DTYPES] + [
    pytest.param(nf, dt, N_FULL, id=f"{lay}-{dt}-full", marks=pytest.mark.slow)
    for nf, lay in ((2, "two-fibres"), (1, "one-fibre")) for dt in DTYPES]


@pytest.mark.parametrize("nf, dtype, n", TRANSVERSE)
def test_transverse_derivative_matches_the_continuous_model(nf, dtype, n):
    L, rows, which, ref, old = reference(nf, n)
    jac = jac_totals(L, rows, which, dtype)
    check_against_reference(jac, old, ref, MOVES, ALONG)
    # the substep membership alone misses the boundary term: through the holes and the corners, at the strip end
    for ens, k in (("holes", "y"), ("corners", "y"), ("end", "z")):
        i, j = list(MOVES).index(ens), "xyz".index(k)
        fd = ref[k][0][i, 0]
        assert abs(old[i, 0, j] - fd) > 0.5 * abs(fd), (ens, k, old[i, 0, j], fd)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_tilt_derivative_matches_the_continuous_model(dtype):
    # moves of the end vector d (the u x grad phi part of the boundary term): across the hole and the corner, across
    # the width, through the strip end
    L, rows, which, ref, old = reference(2, N_PR, tilt=True)
    check_against_reference(jac_totals(L, rows, which, dtype, tilt=True), old, ref, TILTS)


def test_mean_time_derivative_matches_the_continuous_model(case2):
    # scintillation only (the mean time of one source does not depend on the photons per substep)
    L, rows, which = case2
    keep = np.isin(which[0], ("holes", "width"))
    r = subset({k: v[keep] for k, v in rows.items()}, 2)
    r["avg"] = np.c_[r["avg"][:, 0], np.zeros((len(r["slot"]), 2))]
    et = tables(2)[1]["float64"]

    def mt(nsub, a, e, chunk=CHUNK, boundary=True):
        o = EJ.expected_arrivals(et, dict(r, s=jnp.asarray(r["s"]) + a * jnp.asarray(e), nsub=nsub), len(nsub),
                                 chunk=chunk, SB=EJ.capacity(nsub, chunk), boundary=boundary)
        return jnp.mean(o["mean_time"])

    for k in ("x", "y"):
        e = DIRS[k]
        nref = nsub_of(r, REF_FACTOR)
        v = {h: float(mt(nref, h, e, 1 << 14, False)) for h in (H_MM, -H_MM, H_MM / 2, -H_MM / 2)}
        d1 = (v[H_MM] - v[-H_MM]) / (2 * H_MM)
        d2 = (v[H_MM / 2] - v[-H_MM / 2]) / H_MM
        fd = (4 * d2 - d1) / 3
        jac = float(jax.jacfwd(lambda a: mt(nsub_of(r), a, e))(0.0))
        assert abs(jac - fd) < 0.03 * abs(fd) + 3 * abs(d2 - d1) + 1e-5, (k, jac, fd, d1, d2)


@pytest.mark.parametrize("dtype", DTYPES)
def test_values_do_not_change(case2, dtype):
    L, rows, _ = case2
    rows = subset(rows, 2)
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
    L, rows, _ = case2
    rows = subset(rows, 4)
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


def near_parallel_rows(n=8, seed=5):
    """Chords nearly parallel to the side faces x = +-HT (d_x = +-1e-12 per mm of width), with attenuation of either
    sign: their face crossings lie ~1e13 segment lengths away, where exp(-mu z) overflows."""
    rng = np.random.default_rng(seed)
    d = np.c_[np.where(np.arange(n) % 2, 1e-12, -1e-12), np.full(n, 2 * HW + 6), rng.normal(0, 5, n)]
    s = np.c_[rng.uniform(-HT + 1, HT - 1, n), np.full(n, -HW - 3), rng.uniform(-600, 600, n)]
    t0 = rng.uniform(0, 50, n)
    return {"s": s, "d": d, "t0": t0, "t1": t0 + np.linalg.norm(d, axis=1) / 299.79, "beta": np.full(n, 0.99),
            "theta": np.arccos(d[:, 2] / np.linalg.norm(d, axis=1)), "dev": np.ones(n),
            "mu": np.where(np.arange(n) % 4 < 2, 1e-3, -1e-3), "avg": np.tile(AVG, (n, 1)), "slot": np.arange(n)}


@pytest.mark.parametrize("dtype, interpolation", [("float32", "linear"), ("float64", "linear"),
                                                  pytest.param("float64", "nearest", marks=pytest.mark.slow)])
def test_reverse_mode_is_finite_and_matches_forward_mode(case2, dtype, interpolation):
    # with attenuation (mu != 0) and chords nearly parallel to a face: no masked crossing is read far outside its
    # segment, so the gradient in s, d and mu is finite and agrees with forward mode
    L, rows, which = case2
    rows = subset(rows, 8)
    extra = near_parallel_rows()
    rows = {k: np.concatenate([rows[k], extra[k]]) for k in rows}
    rows["slot"] = np.arange(len(rows["slot"]))
    rows["mu"] = rows["mu"] + np.random.default_rng(3).uniform(-2e-4, 2e-4, len(rows["mu"]))
    et = tables(2)[1][dtype]
    nsub = nsub_of(rows)
    w = jnp.asarray(np.random.default_rng(2).uniform(0.5, 1.5, (3, len(nsub))), dtype)

    def f(s, d, mu):
        r = dict(rows, s=s, d=d, mu=mu, nsub=nsub)
        o = EJ.expected_arrivals(et, r, len(nsub), chunk=CHUNK, SB=EJ.capacity(nsub, CHUNK),
                                 interpolation=interpolation)
        return jnp.sum(o["source_counts"] * w)

    s, d, mu = (jnp.asarray(rows[k], dtype) for k in ("s", "d", "mu"))
    val, (gs, gd, gm) = jax.value_and_grad(f, argnums=(0, 1, 2))(s, d, mu)
    assert np.isfinite(float(val))
    for g in (gs, gd, gm):
        assert np.isfinite(np.asarray(g)).all()
    fwd = np.asarray(jax.jacfwd(lambda a: f(s + a, d, mu))(jnp.zeros(3, dtype)), np.float64)
    rev = np.asarray(gs, np.float64).sum(0)
    np.testing.assert_allclose(rev, fwd, rtol=1e-8 if dtype == "float64" else 1e-3,
                               atol=1e-6 * np.abs(fwd).max())


def grazing_rows(cosines, n_dup=2):
    """Chords across the width (along y) past the x > 0 rounded corners, at offsets from the corner centre where the
    crossing cosine with the arc is ``cosines`` (sqrt(1 - rho^2) for an offset rho x CRAD), each crossing both corner
    arcs (y > 0 and y < 0) and nothing else; ``n_dup`` copies at different z."""
    c = np.repeat(np.asarray(cosines, np.float64), n_dup)
    n = len(c)
    rho = np.sqrt(1 - c ** 2)
    d = np.c_[np.zeros(n), np.full(n, 2 * HW + 6), np.zeros(n)]
    s = np.c_[HT - CRAD + rho * CRAD, np.full(n, -HW - 3), np.linspace(-500, 500, n)]
    t0 = np.zeros(n)
    return {"s": s, "d": d, "t0": t0, "t1": t0 + 0.2, "beta": np.full(n, 0.99), "theta": np.full(n, np.pi / 2),
            "dev": np.ones(n), "mu": np.full(n, 2e-4), "avg": np.tile(AVG, (n, 1)), "slot": np.arange(n)}


def test_near_tangent_crossings_keep_their_full_term_in_every_dtype():
    # no cutoff: across the corner arcs the boundary term is nsub g rho / (|d| cos) (the Leibniz factor 1 / |dphi/du|),
    # so at one z it scales like rho / cos down to cosine 4e-3; finite, and float32 agrees with float64 (roots about the
    # closest approach). The interior part (boundary=False) is taken from float64 alone (one compile fewer).
    cos = np.array([4e-3, 6e-3, 2e-2, 1e-1])
    rows = grazing_rows(cos, n_dup=1)
    rows["s"][:, 2] = 0.0                               # one z: the light read at the crossings is the same for all
    nsub = nsub_of(rows)
    R = len(nsub)

    def jac(dtype, boundary):
        et = tables(2)[1][dtype]

        def run(a):
            return EJ.expected_arrivals(et, dict(rows, s=jnp.asarray(rows["s"], dtype) + a, nsub=nsub), R,
                                        chunk=1 << 10, boundary=boundary)["counts"]
        return np.asarray(jax.jacfwd(run)(jnp.zeros(3, dtype)), np.float64)[:, 0]      # across the arcs (x)

    interior = jac("float64", False)
    part = {}
    for dtype in DTYPES:
        j = jac(dtype, True)
        assert np.isfinite(j).all(), dtype
        part[dtype] = j - interior
    scaled = part["float64"] * cos / np.sqrt(1 - cos ** 2)
    np.testing.assert_allclose(scaled, scaled[-1], rtol=2e-2)
    assert abs(part["float64"][0]) > 20 * abs(part["float64"][-1])
    np.testing.assert_allclose(part["float32"], part["float64"], rtol=5e-2)


def test_segment_end_on_a_face_counts_half():
    # chords from inside (x = 0, y = 0: between the holes) to the face x = +HT, moved along x. The frozen segment's light
    # has a kink there (the end leaves the strip one way, not the other); the half-weight end term gives the symmetric
    # derivative, which central differences of the same rows (finer substeps) measure. Weight 0 or 1 would be off by
    # about g(face) / 2, more than the derivative itself here.
    n = 6
    s = np.c_[np.zeros(n), np.zeros(n), np.linspace(-500, 500, n)]
    d = np.c_[np.full(n, HT), np.zeros(n), np.zeros(n)]
    t0 = np.zeros(n)
    rows = {"s": s, "d": d, "t0": t0, "t1": t0 + HT / 299.79, "beta": np.full(n, 0.99),
            "theta": np.full(n, np.pi / 2), "dev": np.ones(n), "mu": np.zeros(n), "avg": np.tile(AVG, (n, 1)),
            "slot": np.arange(n)}
    et = tables(2)[1]["float64"]
    ex = np.array([1.0, 0.0, 0.0])
    nref = nsub_of(rows, REF_FACTOR)
    v = {h: np.asarray(per_source(et, rows, nref, h * ex, boundary=False, chunk=1 << 14))[:2] for h in (H_MM, -H_MM)}
    fd = (v[H_MM] - v[-H_MM]) / (2 * H_MM)                     # scintillation and scintillator Cerenkov [2, n]
    nsub = nsub_of(rows)

    def jac(boundary):
        f = lambda a: per_source(et, rows, nsub, a * ex, boundary)[:2]  # noqa: E731
        return np.asarray(jax.jacfwd(f)(jnp.zeros((), jnp.float64)), np.float64)

    jb, jn = jac(True), jac(False)
    np.testing.assert_allclose(jb, fd, rtol=0.1)
    assert np.all(np.abs(jb - jn) > 0.3 * np.abs(fd))           # the end term is resolved, not a rounding


def test_one_fibre_layout_runs_in_both_dtypes():
    # the one-fibre paths (a central fibre, fsep = 0) in pull-request CI: values unchanged by the boundary term,
    # position derivatives finite and the same in both dtypes (the slow tier checks them against the reference)
    rows, _, _ = ensembles(1, 8)
    nsub = nsub_of(rows)
    ets = tables(1)[1]
    plain = np.asarray(per_source(ets["float64"], rows, nsub, jnp.zeros(3), boundary=False))
    jac = {}
    for dtype in DTYPES:
        f = lambda a, et=ets[dtype]: (per_source(et, rows, nsub, a),) * 2  # noqa: E731
        j, val = jax.jacfwd(f, has_aux=True)(jnp.zeros(3, dtype))
        np.testing.assert_allclose(np.asarray(val, np.float64), plain, rtol=1e-5 if dtype == "float32" else 1e-12,
                                   atol=1e-7 * np.abs(plain).max())
        jac[dtype] = np.asarray(j, np.float64)
        assert np.isfinite(jac[dtype]).all(), dtype
    np.testing.assert_allclose(jac["float32"], jac["float64"], rtol=2e-2, atol=1e-3 * np.abs(jac["float64"]).max())


def test_tables_that_stop_short_of_the_strip_are_refused():
    L = smooth_table(2)
    L.edges = dict(L.edges, y=np.linspace(-HW + 0.5, HW, 27))
    et = EJ.ExpectedTable(L, "float64")
    assert "y" in et.edge_gaps and "x" not in et.edge_gaps
    rows = grazing_rows([0.5])
    nsub = nsub_of(rows)
    with pytest.raises(ValueError, match="stop short"):
        EJ.expected_arrivals(et, dict(rows, nsub=nsub), len(nsub))
    assert not tables(2)[1]["float64"].edge_gaps
    # a fibre radius axis that ends at the core is no gap: the fibre light (and its boundary term) ends there
    L = smooth_table(2)
    L.edges = dict(L.edges, r=np.linspace(0, R_CORE, 4))
    et = EJ.ExpectedTable(L, "float64")
    assert not et.edge_gaps and et.boundary_const[6] == R_CORE and et.const[6] == FRAD


R_CORE = 0.6                        # a fibre radius axis that ends inside the fibre (the Mu2e tables end at the core)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", DTYPES)
def test_fibre_boundary_sits_on_the_table_core_edge(dtype):
    # fibre light stops at the table's last radius bin edge, so the fibre boundary term is the crossing of that circle:
    # across the fibres (through the thickness, moved in y; across the width, moved in x), against the reference
    L = smooth_table(2)
    L.edges = dict(L.edges, r=np.linspace(0, R_CORE, 4))
    ets = {dt: EJ.ExpectedTable(L, dt) for dt in DTYPES}
    rows, ens, sign = ensembles(2, N_PR)
    off = np.where(ens == "holes", rows["s"][:, 1] + 0.5 * rows["d"][:, 1] - np.sign(rows["s"][:, 1]) * FSEP / 2,
                   rows["s"][:, 0] + 0.5 * rows["d"][:, 0])
    keep = (np.isin(ens, ("holes", "width")) & ((np.abs(off) > FRAD + H_MM + 0.05) | (off > -(R_CORE - H_MM - 0.05))))
    rows = {k: v[keep] for k, v in rows.items()}
    rows["slot"] = np.arange(int(keep.sum()))
    which = (ens[keep], sign[keep])
    nref = nsub_of(rows, REF_FACTOR)
    for i, ens_k, k in ((0, "holes", "y"), (2, "width", "x")):
        e = np.asarray(DIRS[k])
        v = {h: np.asarray(totals(per_source(ets["float64"], rows, nref, h * e, boundary=False, chunk=1 << 14),
                                  which))[i, 2] for h in (H_MM, -H_MM, H_MM / 2, -H_MM / 2)}
        d1 = (v[H_MM] - v[-H_MM]) / (2 * H_MM)
        d2 = (v[H_MM / 2] - v[-H_MM / 2]) / H_MM
        fd, err = (4 * d2 - d1) / 3, abs(d2 - d1)
        nsub = nsub_of(rows)
        jac = float(jax.jacfwd(lambda a: totals(per_source(ets[dtype], rows, nsub, a * jnp.asarray(e, dtype)),
                                                which)[i, 2])(jnp.asarray(0.0, dtype)))
        assert abs(jac - fd) < 0.03 * abs(fd) + 3 * err + 1e-6, (ens_k, k, jac, fd, err)
    assert not tables(2)[1]["float64"].edge_gaps


# ------------------------------------------------------------------------- fractional membership ("fractional")

def _scan(et, rows, nsub, boundary, shifts, direction="y"):
    """Counts [len(shifts), R] and their derivative in a move of the segment start along ``direction``."""
    e = jnp.asarray(DIRS[direction], et.dtype)
    s0 = jnp.asarray(rows["s"], et.dtype)

    def f(a):
        r = dict(rows, s=s0 + a * e, nsub=nsub)
        return EJ.expected_arrivals(et, r, len(nsub), chunk=CHUNK, SB=EJ.capacity(nsub, CHUNK),
                                    boundary=boundary)["counts"]

    jvp = jax.jit(lambda a: jax.jvp(f, (a,), (jnp.ones((), et.dtype),)))
    out = [jvp(jnp.asarray(a, et.dtype)) for a in shifts]
    return (np.stack([np.asarray(v, np.float64) for v, _ in out]),
            np.stack([np.asarray(d, np.float64) for _, d in out]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fractional_values_are_continuous_and_follow_their_derivative(case2, dtype):
    # rows through the holes and the corner arcs, moved across them in steps of 1/40 substep over three substeps: each
    # step changes the fractional value by its derivative times the step (trapezoid), with no jump where a crossing
    # passes a substep midpoint; the substep sum (boundary=True) jumps there by about one substep's light, which a
    # minimiser testing its steps on the value cannot follow
    L, rows, which = case2
    keep = np.isin(which[0], ("holes", "corners"))
    r = subset({k: v[keep] for k, v in rows.items()}, 2)
    et = tables(2)[1][dtype]
    nsub = nsub_of(r)
    step = SUBSTEP_MM / 40
    shifts = step * np.arange(121)
    v, d = _scan(et, r, nsub, "fractional", shifts)
    per_substep = v[0] / nsub                                        # one substep's light, per row
    resid = np.abs(np.diff(v, axis=0) - 0.5 * step * (d[1:] + d[:-1])) / per_substep
    assert resid.max() < 1e-2, (dtype, resid.max(axis=0))
    if dtype == "float64":
        vt, dtt = _scan(et, r, nsub, True, shifts)
        jumps = np.abs(np.diff(vt, axis=0) - 0.5 * step * (dtt[1:] + dtt[:-1])) / per_substep
        assert jumps.max() > 0.3, jumps.max(axis=0)
        # the same derivative: the fraction correction is a value only (up to the table read at the crossing)
        np.testing.assert_allclose(d[0], dtt[0], rtol=2e-2, atol=1e-2 * np.abs(dtt[0]).max())


@pytest.mark.parametrize("dtype", DTYPES)
def test_fractional_quadrature_is_closer_to_the_continuous_model(case2, dtype):
    # per row, the light per photon against substeps 10 times finer (no boundary points): the substep sum errs by up
    # to half a substep per crossing, the fractional sum by much less (the finer reference's own error is a tenth)
    L, rows, which = case2
    keep = np.isin(which[0], ("holes", "corners", "width"))
    r = subset({k: v[keep] for k, v in rows.items()}, 2)
    et = tables(2)[1][dtype]
    ref = np.asarray(per_source(tables(2)[1]["float64"], r, nsub_of(r, REF_FACTOR), 0.0, boundary=False,
                                chunk=1 << 14), np.float64)[0]
    nsub = nsub_of(r)
    mid = np.asarray(per_source(et, r, nsub, 0.0, boundary=True), np.float64)[0]
    frac = np.asarray(per_source(et, r, nsub, 0.0, boundary="fractional"), np.float64)[0]
    e_mid, e_frac = np.abs(mid - ref).mean(), np.abs(frac - ref).mean()
    assert e_frac < 0.35 * e_mid, (dtype, e_frac, e_mid)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fractional_equals_the_substep_sum_without_inner_crossings(dtype):
    # chords through the thickness between the holes, ending on the faces: their only crossings are their ends, where
    # the fraction correction is zero, so values and derivatives are the substep sum's
    rng = np.random.default_rng(17)
    n = 8
    d = np.c_[np.full(n, 2 * HT), rng.normal(0, 0.05, n), rng.normal(0, 4, n)]
    s = np.c_[np.full(n, -HT), rng.uniform(-9.0, 9.0, n) - 0.5 * d[:, 1], rng.uniform(-600, 600, n)]
    t0 = rng.uniform(0, 50, n)
    rows = {"s": s, "d": d, "t0": t0, "t1": t0 + np.linalg.norm(d, axis=1) / 299.79, "beta": np.full(n, 0.99),
            "theta": np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)), "dev": np.ones(n),
            "mu": np.full(n, 2e-4), "avg": np.tile(AVG, (n, 1)), "slot": np.arange(n)}
    et = tables(2)[1][dtype]
    nsub = nsub_of(rows)
    grid = (jnp.zeros(n), jnp.arange(-5.0, 160.0, 1.0))

    def run(boundary, a=0.0):
        r = dict(rows, s=jnp.asarray(rows["s"], dtype) + a, nsub=nsub)
        return EJ.expected_arrivals(et, r, n, grid=grid, chunk=CHUNK, boundary=boundary)

    on, fr = run(True), run("fractional")
    for k in ("counts", "tsum", "hist", "source_counts"):
        np.testing.assert_allclose(np.asarray(fr[k]), np.asarray(on[k]), rtol=1e-12 if dtype == "float64" else 1e-6,
                                   atol=0, err_msg=k)
    jac = {b: np.asarray(jax.jacfwd(lambda a, b=b: run(b, a)["counts"])(jnp.zeros(3, dtype)), np.float64)
           for b in (True, "fractional")}
    np.testing.assert_allclose(jac["fractional"], jac[True], rtol=1e-10 if dtype == "float64" else 1e-5,
                               atol=1e-12 * np.abs(jac[True]).max())
    with pytest.raises(ValueError, match="boundary must be one of"):
        EJ.expected_arrivals(et, dict(rows, nsub=nsub), n, chunk=CHUNK, boundary="frac")
