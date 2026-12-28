"""Expected mode: the expected arrivals and the expected SiPM charge against the sampled NumPy references (means of many
seeds), finite-difference gradient checks (hepsimlib.testing.gradcheck) in float32 and float64, and no recompile when
a parameter value changes."""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected.table")
import jax.numpy as jnp  # noqa: E402
from hepsimlib.testing.gradcheck import check_gradient  # noqa: E402

from scintfibrefastsim.backends import sipm_expected_jax as SE  # noqa: E402
from scintfibrefastsim.backends import sipm_pixel as SP  # noqa: E402
from scintfibrefastsim.response import arrivals as A  # noqa: E402
from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402

DTYPES = ("float32", "float64")


# --------------------------------------------------------------------------------------------- photon numbers

@pytest.mark.parametrize("avg,nsub", [(0.3, 1), (2.5, 3), (7.0, 2), (9.9, 20), (10.5, 7), (45.0, 30), (150.0, 200),
                                      (149.0, 100), (2.0e4, 50), (4.0e5, 3)])
def test_expected_per_substep_is_the_sampled_mean(avg, nsub):
    rng = np.random.default_rng(int(avg * 10) + nsub)
    n = 400_000
    draws = A.per_substep(np.full(n, avg), np.full(n, nsub), rng).astype(float)
    e = float(EJ.expected_per_substep(jnp.asarray(avg, jnp.float64), nsub))
    se = draws.std() / np.sqrt(n) + 1e-12
    assert abs(draws.mean() - e) < 5 * se + 1e-9 * max(1.0, e), (draws.mean(), e, se)


@pytest.mark.parametrize("avg,nsub", [(10.5, 1), (14.0, 1), (19.0, 1), (40.0, 2), (12.0, 3), (5.0e3, 20)])
def test_expected_per_substep_gauss_branch_is_exact(avg, nsub):
    # the Gauss branch against a direct sum of P(Y >= j - 1/2) over every threshold (window and wide forms alike)
    from scipy.special import ndtr
    m, s = avg / nsub, np.sqrt(avg) / nsub
    j = np.arange(1, int(m + 40 * s) + 2)
    ref = float(np.sum(ndtr((m - (j - 0.5)) / s)))
    assert float(EJ.expected_per_substep(jnp.asarray(avg, jnp.float64), nsub)) == pytest.approx(ref, abs=5e-8)


def test_expected_per_substep_keeps_the_rounding():
    # 150 photons over 200 substeps: N / nsub ~ 0.75 +- 0.061 rounds to 1 unless below 0.5 (Phi(-4.08) = 2.2e-5), so
    # the mean is 1 - 2.2e-5, not 0.75
    assert float(EJ.expected_per_substep(jnp.asarray(150.0), 200)) == pytest.approx(1 - 2.25e-5, abs=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_per_substep_gradient(dtype):
    # near-staircase cases (sd of N / nsub well below 1) need a finite-difference step below float32's resolution
    cases = ((4.0, 3), (35.0, 30), (900.0, 40), (5.0e4, 40)) + (((900.0, 400),) if dtype == "float64" else ())
    for avg, nsub in cases:
        f = lambda a: EJ.expected_per_substep(a[0], nsub)  # noqa: E731
        check_gradient(f, np.array([avg]), dtype=dtype).assert_ok()


def test_expected_per_substep_dtypes_agree():
    a = np.array([0.5, 3.0, 9.0, 11.0, 80.0, 1.5e3, 3.0e5])
    ns = np.array([1, 2, 5, 3, 60, 7, 11])
    e64 = np.asarray(EJ.expected_per_substep(jnp.asarray(a, jnp.float64), ns))
    e32 = np.asarray(EJ.expected_per_substep(jnp.asarray(a, jnp.float32), ns), np.float64)
    assert np.allclose(e32, e64, rtol=2e-5, atol=1e-6)


# --------------------------------------------------------------------------------------------- arrivals

def _table(rng):
    edges = {"x": np.linspace(0, 10, 5), "y": np.linspace(-26, 26, 9), "z": np.linspace(-1000, 1000, 11),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}

    def tab(n, D=20):
        d = rng.integers(0, 40, (n, D)).astype(np.uint8)
        e = np.zeros((n, 1), np.uint8)
        return A.SourceTable(rng.uniform(0.001, 0.01, n).astype(np.float32), d, d.sum(1, dtype=np.int32), e,
                             e.sum(1, dtype=np.int32))

    T = {"scint": tab(320), "ckscint": tab(960), "ckfiber": tab(1080)}
    return A.PhotonTable(9.64, 25.42, 1000.0, 26.0, 2.0, 1.0, 0.7, 1.75, edges, T)


def _rows(rng, R=240, nslots=40):
    a = np.c_[rng.uniform(-9, 9, R), rng.uniform(-25, 25, R), rng.uniform(-900, 900, R)]
    d = np.c_[rng.normal(0, 3, R), rng.normal(0, 3, R), rng.normal(0, 10, R)]
    t0 = rng.uniform(0, 50, R)
    nsub = np.maximum((np.linalg.norm(d, axis=1) / 0.1).astype(np.int64), 1)
    return {"s": a, "d": d, "t0": t0, "t1": t0 + 0.05, "nsub": nsub, "beta": rng.uniform(0.6, 1, R),
            "theta": rng.uniform(0, np.pi, R), "dev": rng.uniform(0.8, 1.2, R), "mu": rng.uniform(-2e-4, 2e-4, R),
            # photon numbers away from the Gauss/Poisson switch at 10 (a jump there, in the sampled chain too)
            "avg": np.c_[rng.uniform(20, 4000, R), rng.uniform(0, 8, R), rng.uniform(0, 8, R)],
            "slot": rng.integers(0, nslots, R), "step": np.arange(R)}


def _sampled(L, rows, nslots, reps, seed=0):
    """Per slot: mean arrivals, summed arrival times and their per-rep values over ``reps`` seeds (NumPy reference)."""
    rng = np.random.default_rng(seed)
    cnt = np.zeros((reps, nslots))
    ts = np.zeros((reps, nslots))
    for r in range(reps):
        rr = dict(rows)
        for i, c in enumerate(A.COUNTS):
            rr[c] = A.per_substep(rows["avg"][:, i], rows["nsub"], rng)
        rr["chan"] = rows["slot"]
        _, ch, t = A.substep_photons(L, rr, rng)
        cnt[r] = np.bincount(ch, minlength=nslots)
        ts[r] = np.bincount(ch, t, minlength=nslots)
    return cnt, ts


@pytest.fixture(scope="module")
def closure():
    rng = np.random.default_rng(3)
    L, rows = _table(rng), _rows(rng)
    nslots, reps = 40, 300
    cnt, ts = _sampled(L, rows, nslots, reps)
    return L, rows, nslots, cnt, ts


@pytest.mark.parametrize("dtype", DTYPES)
def test_nearest_expected_arrivals_are_the_sampled_mean(closure, dtype):
    # values only: boundary=False (the boundary term changes derivatives, never values; test_expected_boundary.py)
    L, rows, nslots, cnt, ts = closure
    et = EJ.ExpectedTable(L, dtype)
    out = EJ.expected_arrivals(et, rows, nslots, interpolation="nearest", chunk=1 << 12, boundary=False)
    e = np.asarray(out["counts"], np.float64)
    m, se = cnt.mean(0), cnt.std(0) / np.sqrt(len(cnt)) + 1e-9
    pull = (m - e) / se
    assert np.all(np.abs(pull) < 5), pull
    assert abs(np.mean(pull)) < 4 / np.sqrt(nslots) + 0.2
    rel = (m.sum() - e.sum()) / e.sum()
    assert abs(rel) < 5 * np.sqrt(cnt.sum(1).var() / len(cnt)) / e.sum() + 1e-6
    # mean arrival time: the ratio of summed times to summed counts over all seeds
    mt = np.asarray(out["mean_time"], np.float64)
    tm = ts.sum(0) / np.maximum(cnt.sum(0), 1)
    ok = cnt.sum(0) > 100
    tol = 5 * 10.0 / np.sqrt(np.maximum(cnt.sum(0), 1))      # arrival-time spread < 10 ns per arrival
    assert np.all(np.abs(tm - mt)[ok] < tol[ok]), np.max((np.abs(tm - mt) / tol)[ok])
    assert int(out["clamped"]) == 0


@pytest.mark.filterwarnings("error::FutureWarning")
def test_float32_matches_float64(closure):
    L, rows, nslots, _, _ = closure
    o64, o32 = (EJ.expected_arrivals(EJ.ExpectedTable(L, dt), rows, nslots, interpolation="linear", chunk=1 << 12,
                                     boundary=False) for dt in ("float64", "float32"))
    assert o32["counts"].dtype == jnp.float32
    assert np.allclose(np.asarray(o32["counts"], np.float64), np.asarray(o64["counts"]), rtol=1e-4, atol=1e-6)
    assert np.allclose(np.asarray(o32["mean_time"], np.float64), np.asarray(o64["mean_time"]), atol=1e-3)


def test_linear_differs_little_from_nearest_and_is_smooth(closure):
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, "float64")
    near, lin = (np.asarray(EJ.expected_arrivals(et, rows, nslots, interpolation=i, chunk=1 << 12,
                                                 boundary=False)["counts"]) for i in ("nearest", "linear"))
    assert np.all(np.isfinite(lin)) and np.all(lin >= 0)
    # random per-bin probabilities: interpolation moves a slot by tens of percent at most, the total by less
    assert abs(lin.sum() / near.sum() - 1) < 0.15


def test_histogram_holds_every_arrival(closure):
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, "float64")
    edges = np.arange(-5.0, 120.0, 1.0)
    out = EJ.expected_arrivals(et, rows, nslots, interpolation="nearest", chunk=1 << 12, boundary=False,
                               grid=(jnp.zeros(nslots), jnp.asarray(edges)))
    h = np.asarray(out["hist"])
    assert np.allclose(h.sum(1), np.asarray(out["counts"]), rtol=1e-9, atol=1e-9)
    c = 0.5 * (edges[1:] + edges[:-1])
    mt = (h * c).sum(1) / np.maximum(h.sum(1), 1e-300)
    good = h.sum(1) > 0
    assert np.allclose(mt[good], np.asarray(out["mean_time"])[good], atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_arrivals_gradients(closure, dtype):
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, dtype)
    R = len(rows["nsub"])
    SB = EJ.capacity(rows["nsub"], 1 << 12)
    w = np.random.default_rng(5).uniform(0.5, 1.5, nslots)

    def f(p):
        # p: (yield scale, attenuation shift [1/m], extra delay [ns/m], photon-number scale)
        r = dict(rows, dev=jnp.asarray(rows["dev"]) * p[0], mu=jnp.full(R, 1e-3) * p[1],
                 kdel=jnp.full(R, 1e-3) * p[2], avg=jnp.asarray(rows["avg"]) * p[3])
        # boundary=False: the boundary term adds nothing to the derivatives in these parameters (only in s and d)
        o = EJ.expected_arrivals(et, r, nslots, interpolation="linear", chunk=1 << 12, SB=SB, boundary=False)
        return jnp.sum(jnp.asarray(w, o["counts"].dtype) * (o["counts"] + 0.1 * o["mean_time"]))

    check_gradient(f, np.array([1.0, 0.2, 0.5, 1.0]), dtype=dtype).assert_ok()


def _smooth_source(L, src, dlog, dq, h):
    """``L`` with the ``src`` table's probabilities x (1 + h dlog) and float delay weights pmf0 + h dq (pmf0: the
    stock weights + 1, normalised; bin 3 left without delays)."""
    import dataclasses
    T = L.tables[src]
    w0 = T.delays.astype(np.float64) + 1.0
    w0[3] = 0.0
    S0 = w0.sum(1)
    pmf0 = w0 / np.where(S0 > 0, S0, 1.0)[:, None]
    w = pmf0 + h * dq
    new = A.SourceTable(np.asarray(T.prob, np.float64) * (1.0 + h * dlog), w, w.sum(1), T.emis, T.emis_sum)
    return dataclasses.replace(L, tables={**L.tables, src: new})


@pytest.mark.parametrize("dtype", DTYPES)
def test_table_tangent_is_the_derivative_of_the_table_arrays(dtype):
    """ExpectedTable.tangent against central differences of the device arrays of tables moved along it (exact: the
    arrays are at most quadratic in the step), for one source; zero for the others; dpmf beyond the table's delay
    bins is dropped; and the counts of expected_arrivals move along the tangent as their finite difference."""
    rng = np.random.default_rng(11)
    L = _table(rng)
    src = "ckscint"
    N, D = L.tables[src].delays.shape
    dlog = rng.normal(size=N)
    dq = rng.normal(size=(N, D))
    dq -= dq.mean(1, keepdims=True)
    dq[3] = 0.0
    h = 1e-5                     # keeps every delay weight positive (the arrays are exact in h: no truncation)
    Lp, Lm, L0 = (_smooth_source(L, src, dlog, dq, s) for s in (h, -h, 0.0))
    ap, am = EJ.ExpectedTable(Lp, "float64").arrays, EJ.ExpectedTable(Lm, "float64").arrays
    et = EJ.ExpectedTable(L0, dtype)
    tan = et.tangent(src, dlog, dq)
    fd = jax.tree_util.tree_map(lambda x, y: (np.asarray(x) - np.asarray(y)) / (2 * h), ap, am)
    tol = 1e-7 if dtype == "float64" else 2e-5
    flat_t, tree_t = jax.tree_util.tree_flatten(tan)
    flat_f, tree_f = jax.tree_util.tree_flatten(fd)
    assert tree_t == tree_f
    for a, b in zip(flat_t, flat_f):
        assert np.asarray(a).dtype == np.dtype(dtype)
        np.testing.assert_allclose(np.asarray(a, np.float64), b, rtol=tol, atol=tol * max(1e-12, np.abs(b).max()))
    assert np.abs(np.asarray(tan["timed"][src]["cdf"])).max() > 0
    for k in tan["timed"]:
        if k != src:
            assert not np.any(np.asarray(tan["timed"][k]["yield_"]))
            assert not np.any(np.asarray(tan["mean"][k]["yield_"]))
    longer = et.tangent(src, dlog, np.c_[dq, rng.normal(size=(N, 7))])
    for a, b in zip(jax.tree_util.tree_leaves(longer), flat_t):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # a pmf derivative on more bins than the table (rows not summing to 0 over its D bins): the tangent is that of
    # the table renormalised on its D bins, and the last cdf edge stays at 1
    dr = rng.normal(size=(N, D))
    dr[3] = 0.0
    assert np.abs(dr.sum(1)).max() > 1e-3
    tr = et.tangent(src, dlog, np.c_[dr, rng.normal(size=(N, 5))])
    ap, am = (EJ.ExpectedTable(_smooth_source(L, src, dlog, dr, s_), "float64").arrays for s_ in (h, -h))
    fd = jax.tree_util.tree_map(lambda x, y: (np.asarray(x) - np.asarray(y)) / (2 * h), ap, am)
    for a, b in zip(jax.tree_util.tree_leaves(tr), jax.tree_util.tree_leaves(fd)):
        np.testing.assert_allclose(np.asarray(a, np.float64), b, rtol=tol, atol=tol * max(1e-12, np.abs(b).max()))
    assert not np.any(np.asarray(tr["timed"][src]["cdf"])[..., D])
    # through the forward: d counts / ds of the arrays et.arrays + s tangent, against the tables at +-h
    if dtype == "float64":
        rows = _rows(np.random.default_rng(12))
        nslots = 40
        SB = EJ.capacity(rows["nsub"], 1 << 12)

        def counts(e, arrays=None):
            return EJ.expected_arrivals(e, rows, nslots, interpolation="linear", chunk=1 << 12, SB=SB, arrays=arrays,
                                        boundary=False)["counts"]
        _, jv = jax.jvp(lambda s: counts(et, jax.tree_util.tree_map(lambda a, t: a + s * t, et.arrays, tan)),
                        (jnp.float64(0.0),), (jnp.float64(1.0),))
        # counts are linear in the tables, so the difference is exact up to rounding: |counts| eps / h; a larger
        # step than above (still keeping every delay weight positive) puts that floor below the checked size
        hf = 3e-4
        cp, cm = (np.asarray(counts(EJ.ExpectedTable(_smooth_source(L, src, dlog, dq, s_), "float64")))
                  for s_ in (hf, -hf))
        fdc = (cp - cm) / (2 * hf)
        floor = 1e-14 * np.abs(cp).max() / hf
        np.testing.assert_allclose(np.asarray(jv), fdc, rtol=1e-6, atol=max(floor, 1e-9 * np.abs(fdc).max()))
        assert np.abs(fdc).max() > 0


def test_position_gradient_exists_in_linear_mode(closure):
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, "float64")
    SB = EJ.capacity(rows["nsub"], 1 << 12)

    def f(p):
        r = dict(rows, s=jnp.asarray(rows["s"]) + jnp.asarray([0.0, 0.0, 1.0]) * p[0])
        return jnp.sum(EJ.expected_arrivals(et, r, nslots, interpolation="linear", chunk=1 << 12, SB=SB)["counts"])

    g = jax.grad(f)(jnp.asarray([0.0]))
    assert np.isfinite(float(g[0])) and float(g[0]) != 0.0


def test_float32_geometry_gradients_are_finite(closure):
    # every substep evaluates the fibre angle: its gradient must stay finite where the cosine rounds to +-1 (float32)
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, "float32")
    SB = EJ.capacity(rows["nsub"], 1 << 12)
    rr = dict(rows, avg=np.c_[rows["avg"][:, :2], np.full(len(rows["nsub"]), 50.0)])

    def f(s, d):
        return jnp.sum(EJ.expected_arrivals(et, dict(rr, s=s, d=d), nslots, interpolation="linear", chunk=1 << 12,
                                            SB=SB)["counts"])

    gs, gd = jax.grad(f, argnums=(0, 1))(jnp.asarray(rows["s"], jnp.float32), jnp.asarray(rows["d"], jnp.float32))
    assert np.isfinite(np.asarray(gs)).all() and np.isfinite(np.asarray(gd)).all()
    assert np.any(np.asarray(gs) != 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_capacity_padding_keeps_gradients_finite(closure, dtype):
    # a real last row and a capacity far above the substep total: the padding must not reach exp(-mu z) overflow
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, dtype)
    R = len(rows["nsub"])
    rr = dict(rows, d=np.c_[rows["d"][:, :2], np.full(R, -10.0)], nsub=np.ones(R, np.int64))
    SB = 1 << 16

    def f(v):
        r = dict(rr, dev=jnp.asarray(rows["dev"]) * v[0], mu=jnp.full(R, 1.0) * v[1])
        return jnp.sum(EJ.expected_arrivals(et, r, nslots, chunk=1 << 12, SB=SB)["counts"])

    g = jax.grad(f)(jnp.asarray([1.0, 1e-3], dtype))
    assert np.isfinite(np.asarray(g)).all()


def test_float32_times_far_from_the_origin(closure):
    # times near 1e6 ns with t_ref given in float64: the float32 mean time and histogram match float64
    L, rows, nslots, _, _ = closure
    T0 = 1.0e6
    rr = dict(rows, t0=rows["t0"] + T0, t1=rows["t1"] + T0)
    t_ref = np.full(nslots, T0)
    grid = (t_ref, np.arange(0.0, 129.0))
    out = {dt: EJ.expected_arrivals(EJ.ExpectedTable(L, dt), rr, nslots, t_ref=t_ref, grid=grid, chunk=1 << 12,
                                    boundary=False)
           for dt in DTYPES}
    ok = np.asarray(out["float64"]["counts"]) > 0
    dt_ns = np.asarray(out["float32"]["mean_time"]) - np.asarray(out["float64"]["mean_time"])
    assert np.max(np.abs(dt_ns[ok])) < 2e-3
    np.testing.assert_allclose(np.asarray(out["float32"]["hist"]), np.asarray(out["float64"]["hist"]),
                               rtol=1e-3, atol=1e-3 * float(np.max(out["float64"]["hist"])))


def test_parameter_change_does_not_recompile(closure):
    L, rows, nslots, _, _ = closure
    et = EJ.ExpectedTable(L, "float64")
    SB = EJ.capacity(rows["nsub"], 1 << 12)
    EJ.expected_arrivals(et, rows, nslots, chunk=1 << 12, SB=SB)
    (fn,) = [f for k, f in et._kernels.items() if k[:5] == (SB, nslots, 1 << 12, "linear", False)]
    n0 = fn._cache_size()
    EJ.expected_arrivals(et, dict(rows, dev=rows["dev"] * 1.1, mu=rows["mu"] * 0.5), nslots, chunk=1 << 12, SB=SB)
    assert fn._cache_size() == n0


# --------------------------------------------------------------------------------------------- SiPM

def _spot(nx=40, ny=40, width=7.0):
    x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    return np.exp(-0.5 * ((x - 20) ** 2 + (y - 20) ** 2) / width ** 2)


def _sampled_charge(lam, tau_arr, cfg, pmap, reps, seed):
    """Mean PE per slot of sipm_pixel.simulate for Poisson(lam) photons, exponential arrival times (tau_arr)."""
    rng = np.random.default_rng(seed)
    S = len(lam)
    tot = np.zeros(S)
    tot2 = np.zeros(S)
    for _ in range(reps):
        n = rng.poisson(lam)
        chan = np.repeat(np.arange(S), n)
        t = rng.exponential(tau_arr, n.sum())
        out = SP.simulate(chan, t, np.zeros(len(chan), np.int64), pmap, cfg, rng, t_end=1e5)
        q = np.bincount(out["chan"].astype(np.int64), out["pe"], minlength=S)
        tot += q
        tot2 += q * q
    m = tot / reps
    return m, np.sqrt(np.maximum(tot2 / reps - m * m, 0) / reps)


@pytest.fixture(scope="module")
def sipm_case():
    cfg = SP.SiPMConfig()
    pmap = _spot()
    lam = np.array([2.0, 20.0, 150.0, 600.0, 2000.0])
    tau_arr = 8.0
    m, se = _sampled_charge(lam, tau_arr, cfg, pmap, reps=120, seed=11)
    edges = np.arange(0.0, 160.0, 1.0)
    cdf = 1 - np.exp(-edges / tau_arr)
    hist = lam[:, None] * np.diff(cdf)[None, :]
    outside = lam * np.exp(-edges[-1] / tau_arr)
    return cfg, pmap, lam, m, se, hist, outside


@pytest.mark.parametrize("n_classes", [None, 32])
def test_expected_sipm_charge_matches_the_pixel_model(sipm_case, n_classes):
    cfg, pmap, lam, m, se, hist, outside = sipm_case
    cls = SE.pixel_classes(pmap, cfg, n_classes)
    out = SE.expected_charge(jnp.asarray(hist), 1.0, cls, *SE.sipm_parameters(cfg), outside=jnp.asarray(outside))
    e = np.asarray(out["charge"])
    rel = (e - m) / m
    print("expected SiPM charge vs sampled (rel):", n_classes, np.round(rel, 4), "se", np.round(se / m, 4))
    # mean-field approximation: within 1 % of the pixel model up to heavy saturation, 3 % at 2000 photons
    assert np.all(np.abs(rel[:4]) < 0.01 + 4 * se[:4] / m[:4]), rel
    assert abs(rel[4]) < 0.03 + 4 * se[4] / m[4], rel


def test_linear_limit(sipm_case):
    cfg, pmap, *_ = sipm_case
    cls = SE.pixel_classes(pmap, cfg, None)
    lin = float(SE.linear_charge_per_photon(cls, *[cfg.overvoltage, cfg.p1, cfg.p2], SP.q_crosstalk(cfg)))
    pf = cfg.p_fire(cfg.overvoltage)
    alive_share = 1 - cls.lost
    # cross-talk adds ~cross_talk / (1 - cross_talk) per discharge
    assert lin == pytest.approx(pf * alive_share / (1 - cfg.cross_talk), rel=0.01)
    h = jnp.asarray(np.full((1, 50), 1e-4))
    out = SE.expected_charge(h, 1.0, cls, *SE.sipm_parameters(cfg))
    assert float(out["charge"][0]) == pytest.approx(float(out["linear"][0]), rel=1e-4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_sipm_gradient(sipm_case, dtype):
    cfg, pmap, lam, m, se, hist, outside = sipm_case
    cls = SE.pixel_classes(pmap, cfg, 16)
    h = hist[2:4]

    def f(p):
        q = SE.q_crosstalk_of(0.04 * p[4], 3.0 * p[0], 0.607 * p[2], 2.7 * p[3])
        out = SE.expected_charge(jnp.asarray(h) * p[5], 1.0, cls, 3.0 * p[0], 13.3 * p[1], 0.607 * p[2], 2.7 * p[3],
                                 q, dtype=dtype)
        return jnp.sum(out["charge"])

    check_gradient(f, np.ones(6), dtype=dtype).assert_ok()
