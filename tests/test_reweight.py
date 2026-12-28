"""Path records in the transport and their exact reweighting (core.reweight, route R-W).

CI-sized geometry: a narrow one-fiber strip (5 x 6 mm, 20 mm long), reflector at +z, eight scintillation bins. The
transport runs once per dtype with records on, once with them off (float64) and once at a nearby parameter point
(float64), cached for the module. These tests run in their own CI job (ci.yml: pytest-reweight).
"""
from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim.core import materials, optics  # noqa: E402
from scintfibrefastsim.core import reweight as RW  # noqa: E402
from scintfibrefastsim.core.binning import Binning  # noqa: E402
from scintfibrefastsim.core.counter import Counter  # noqa: E402
from scintfibrefastsim.core.optics import G4Vector  # noqa: E402
from scintfibrefastsim.core.run import generate  # noqa: E402
from scintfibrefastsim.core.transport import NE, NT  # noqa: E402

NPHOT = 12000
MIN_RECORDS = 600
CAP = 1 << 14
DTYPES = ["float64", "float32"]

# the nearby point of the direct rerun (every parameter moved)
NEAR = dict(abs_psppo_scale=0.85, abs_popop_scale=0.85, y11_scale=0.65, y11_short_scale=0.9, tio2_scale=0.85,
            refl_reflector=0.7, refl_mppc=0.12, qy_psppo_scale=0.95, qy_popop_scale=0.9, qy_y11_scale=0.97,
            eff_mppc_scale=0.85, scint_decay=1.6, scint_rise=0.8, tau_psppo=1.2, tau_popop=1.3, tau_y11=7.5)


def ci_counter():
    return Counter(length=20.0, thickness=5.0, width=6.0, fiber_separation=0.0, fiber_diameter=1.4,
                   clad_fraction=0.03, hole_rx=1.0, hole_ry=1.0, coating=0.25, corner_radius=1.0, guide_bar=2.0,
                   sipm_width=2.0, sipm_window=0.1, sipm_length=0.3, air_gap=0.001, reflector=1, n_fibers=1)


def ci_binning(c):
    return Binning({"x": np.linspace(0.0, c.hx, 3), "y": np.linspace(-c.hy, c.hy, 3),
                    "z": np.linspace(-c.half_length, c.half_length, 3)}, {0: ("x", "y", "z")})


@functools.lru_cache(maxsize=None)
def _run(dtype, record, model=None, seed=1):
    c = ci_counter()
    b = ci_binning(c)
    return generate(c, b, 0, np.arange(b.n_bins(0)), NPHOT, dtype=dtype, seed=seed, lanes=1024, chunk_iters=1000,
                    model=model, record=record)


def near_model():
    """The optical model at NEAR, built the way a table at those values would be (not through reweight)."""
    name = "rw-test-near"
    if name in optics.MODELS:
        return name
    q = NEAR
    m = materials.model(name, y11_scale=q["y11_scale"], tio2_scale=q["tio2_scale"], refl_reflector=q["refl_reflector"],
                        refl_mppc=q["refl_mppc"], qy_psppo=tuple(q["qy_psppo_scale"] * v for v in materials._QY_PSPPO),
                        qy_popop=(0.97 * q["qy_popop_scale"],) * 2, scint_decay=q["scint_decay"],
                        scint_rise=q["scint_rise"], tau_psppo=q["tau_psppo"], tau_popop=q["tau_popop"],
                        tau_y11=q["tau_y11"])

    def scaled(v, s):
        return G4Vector(v.e, v.v * s)

    short = np.where(m.abs_y11.e < materials.Y11_LONG_EMAX, 1.0, q["y11_short_scale"])
    m = replace(m, abs_psppo=scaled(m.abs_psppo, q["abs_psppo_scale"]),
                abs_popop=scaled(m.abs_popop, q["abs_popop_scale"]), abs_y11=G4Vector(m.abs_y11.e, m.abs_y11.v * short),
                qy_y11=scaled(m.qy_y11, q["qy_y11_scale"]), eff_mppc=scaled(m.eff_mppc, q["eff_mppc_scale"]))
    optics.register(m)
    return name


def _record(dtype):
    return _run(dtype, CAP)["path_record"]


# ----------------------------------------------------------------------------------------------- transport side
def test_records_leave_the_transport_unchanged():
    """Records off is the old kernel, operation for operation (test_golden pins its output). Records on is another XLA
    program: fusion may change roundings and the transport is chaotic, so its tables agree with records off within
    statistics, not bit for bit (they differ by a few counts in either dtype). The sources are the same photons, so
    the generated counts are identical."""
    off, on = _run("float64", 0), _run("float64", CAP)
    np.testing.assert_array_equal(on["gen"], off["gen"])
    np.testing.assert_array_equal(on["complete"], off["complete"])
    a, b = on["nall"].astype(float), off["nall"].astype(float)
    chi2 = float(np.sum((a - b) ** 2 / np.maximum(a + b, 1)))
    assert chi2 < 26.1, (chi2, a, b)                           # 8 bins, p = 0.001 (independent-run variance)
    assert abs(a.sum() - b.sum()) < 4 * math.sqrt(a.sum() + b.sum())
    ta, tb = on["hta"].sum(0), off["hta"].sum(0)
    x = np.arange(NT)
    ma, mb = (ta * x).sum() / ta.sum(), (tb * x).sum() / tb.sum()
    sd = math.sqrt((tb * (x - mb) ** 2).sum() / tb.sum())
    assert abs(ma - mb) < 4 * sd * math.sqrt(1 / ta.sum() + 1 / tb.sum())
    assert "path_record" not in off and "rec_kept" not in off["stats"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_records_match_the_histograms(dtype, capsys):
    """One record per SiPM-0 arrival: per bin, per time bin and per number of fiber emissions they rebuild the
    transport's own histograms; the stage structure is a scintillation photon followed by WLS conversions."""
    r = _run(dtype, CAP)
    rec = r["path_record"]
    A = rec.arrays
    assert rec.complete and rec.lost == 0 and rec.overflow == 0
    assert rec.n == int(r["nall"].sum()) >= MIN_RECORDS
    assert r["stats"]["rec_kept"] == rec.n and "nrec" not in r["stats"]
    assert 0.0 <= rec.stale_fraction < 1.0
    nb = len(r["bins"])
    np.testing.assert_array_equal(np.bincount(A["lbin"], minlength=nb), r["nall"])
    tns = np.maximum(np.floor(A["t"] + A["t"].dtype.type(0.5)), 0).astype(np.int64)
    hta = np.zeros((nb, NT), np.int64)
    np.add.at(hta, (A["lbin"][tns < NT], tns[tns < NT]), 1)
    np.testing.assert_array_equal(hta, r["hta"])
    hea = np.zeros((nb, NE), np.int64)
    ok = A["nem"] < NE
    np.add.at(hea, (A["lbin"][ok], A["nem"][ok].astype(np.int64)), 1)
    np.testing.assert_array_equal(hea, r["hea"])
    S = A["E"].shape[1]
    cols = np.arange(S)[None, :]
    nst = A["nst"].astype(np.int64)
    valid = cols < nst[:, None]
    last = cols == nst[:, None] - 1
    assert np.all(nst >= 1)
    assert np.all(A["kind"][last] == 0) and np.all(np.isin(A["kind"][valid & ~last], (1, 2, 3)))
    assert np.all(A["kind"][~valid] == 0) and np.all(A["E"][~valid] == 0)
    assert np.mean(A["kind"][np.arange(rec.n), np.maximum(nst - 2, 0)] == 3) > 0.9   # mostly last emitted by Y11
    assert np.all(A["E"][valid] > 0) and np.all(A["lsc"] >= 0) and np.all(A["lco"] >= 0)
    assert np.all(A["dly"][valid] >= 0) and np.all(A["rise"] >= 0)
    # the transport's nem (Y11 emissions since the last other emission) = the trailing Y11 conversions of the record
    trail = np.zeros(rec.n, np.int64)
    for i in range(rec.n):
        j = nst[i] - 2
        while j >= 0 and A["kind"][i, j] == 3:
            trail[i] += 1
            j -= 1
    np.testing.assert_array_equal(trail, A["nem"])
    assert A["nrefl"].sum() > 0 and A["nsipm"].sum() > 0 and A["ntio2"].sum() > 0
    st = rec.bytes_per_photon()
    with capsys.disabled():
        print(f"\n[path-record storage {dtype}] {rec.n} records of {int(r['gen'].sum())} photons: "
              f"dense {st['dense']:.1f} B, packed {st['packed']:.1f} B per record (per photon {st['per_photon']} B "
              f"+ {st['mean_stages']:.2f} stages x {st['per_stage']} B; max stages {st['max_stages']}); "
              f"kinds per stage 1/2/3: {[int(np.sum(A['kind'] == k)) for k in (1, 2, 3)]}; "
              f"stale (inherited lobe flag) {rec.stale_fraction:.3f}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_generating_point_reproduces_the_table(dtype):
    """At theta0 every weight is exactly 1 and the reweighted table is the transport's."""
    r = _run(dtype, CAP)
    d = r["path_record"].device()
    th0 = RW.generating_params(d)
    w = jax.jit(lambda d_: RW.weights(d_, th0))(d)
    np.testing.assert_array_equal(np.asarray(w), 1.0)
    e = jax.jit(lambda d_: RW.expected(d_, th0))(d)
    for k in ("nall", "hta", "hea"):
        np.testing.assert_array_equal(np.asarray(e[k]), r[k].astype(np.float64), err_msg=k)
    assert float(e["ess"]) == pytest.approx(r["nall"].sum(), rel=1e-6)
    np.testing.assert_allclose(np.asarray(e["pe"]), r["nall"] / r["gen"], rtol=1e-6)


def _projection(d, seed=5):
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.normal(size=d.nbins), d.f)
    c = jnp.asarray(rng.normal(size=(d.nbins, NT)), d.f)
    g = d.gen

    def obj(th):
        e = RW.expected(d, th)
        return jnp.sum(a * e["pe"]) + jnp.sum(c * e["hta"] / g[:, None]) + jnp.sum(e["hea"][:, 1] / g)
    return obj


def _fd_check(fun, th, keys, dtype, eps, rtol):
    """Central differences in each of ``keys`` against jax.grad of ``fun`` (a function of the dict ``th``)."""
    ftype = np.float64 if dtype == "float64" else np.float32
    f = jax.jit(fun)
    g = jax.jit(jax.grad(fun))({k: jnp.asarray(v, ftype) for k, v in th.items()})
    ad, fd = [], []
    for k in keys:
        h = eps * abs(th[k])
        hp, hm = float(ftype(th[k] + h)), float(ftype(th[k] - h))
        up, dn = dict(th, **{k: hp}), dict(th, **{k: hm})
        fd.append((float(f(up)) - float(f(dn))) / (hp - hm))
        ad.append(float(g[k]))
    ad, fd = np.array(ad), np.array(fd)
    scale = np.max(np.abs(ad))
    assert scale > 0
    np.testing.assert_allclose(ad, fd, rtol=rtol, atol=rtol * scale, err_msg=str(list(keys)))
    return ad


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradients_match_finite_differences(dtype):
    """Exact gradients of the reweighted table (counts, time bins, emissions) in every parameter, at a point away
    from theta0, against central differences."""
    d = _record(dtype).device()
    th = dict(RW.generating_params(d))
    th.update({k: 0.5 * (th[k] + v) for k, v in NEAR.items()})
    eps, rtol = (1e-5, 1e-6) if dtype == "float64" else (3e-3, 3e-2)
    ad = _fd_check(_projection(d), th, RW.PARAMS, dtype, eps, rtol)
    assert np.all(ad != 0)                                     # every parameter acts on the table


@pytest.mark.parametrize("dtype", DTYPES)
def test_table_tangents_are_the_table_derivatives(dtype):
    """table_tangents: at theta0 the transport's nall and hta, their derivatives those of ``expected`` (forward mode),
    the two record halves adding up to the whole, dlog_nall and dpmf the derivatives of log nall and of the normalised
    hta, and every parameter acting (the weight parameters on the counts, the time parameters on the delays)."""
    r = _run(dtype, CAP)
    d = r["path_record"].device()
    th0 = RW.generating_params(d)
    keys = RW.PARAMS
    tt = RW.table_tangents(d)
    assert tt["keys"] == keys
    np.testing.assert_array_equal(np.asarray(tt["nall"]), r["nall"].astype(np.float64))
    np.testing.assert_array_equal(np.asarray(tt["hta"]), r["hta"].astype(np.float64))

    def tab(v):
        e = RW.expected(d, dict(th0, **dict(zip(keys, v))))
        return e["nall"], e["hta"]
    v0 = jnp.asarray([th0[k] for k in keys], d.f)
    jn, jh = jax.jacfwd(tab)(v0)
    rt = 1e-12 if dtype == "float64" else 1e-5
    for got, ref in ((tt["dnall"], jn), (tt["dhta"], jh)):
        ref = np.asarray(ref, np.float64)
        np.testing.assert_allclose(np.asarray(got, np.float64), ref, rtol=rt, atol=rt * np.abs(ref).max())
    n = d.a["lbin"].shape[0]
    even = np.arange(n) % 2 == 0
    ta, tb = RW.table_tangents(d, select=even), RW.table_tangents(d, select=~even)
    for k in ("nall", "hta", "dnall", "dhta"):
        whole = np.asarray(tt[k], np.float64)
        np.testing.assert_allclose(np.asarray(ta[k], np.float64) + np.asarray(tb[k], np.float64), whole,
                                   rtol=rt, atol=rt * max(1.0, np.abs(whole).max()), err_msg=k)
    assert 0 < float(ta["nall"].sum()) < float(tt["nall"].sum())

    def logs(v):
        nall, hta = tab(v)
        S = jnp.sum(hta, 1)
        return jnp.log(nall), hta / S[:, None]
    jl, jp = jax.jacfwd(logs)(v0)
    full = (np.asarray(tt["nall"]) > 0) & (np.asarray(tt["hta"]).sum(1) > 0)
    assert full.sum() >= 4
    for got, ref in ((tt["dlog_nall"], jl), (tt["dpmf"], jp)):
        ref = np.asarray(ref, np.float64)[full]
        np.testing.assert_allclose(np.asarray(got, np.float64)[full], ref, rtol=10 * rt,
                                   atol=10 * rt * np.abs(ref).max())
    np.testing.assert_allclose(np.asarray(tt["dpmf"], np.float64).sum(1), 0.0, atol=10 * rt)
    np.testing.assert_allclose(np.asarray(tt["pmf"], np.float64)[full].sum(1), 1.0, rtol=10 * rt)
    acts_n = np.abs(np.asarray(tt["dnall"])).max(0) > 0
    acts_t = np.abs(np.asarray(tt["dpmf"])).max((0, 1)) > 0
    for i, k in enumerate(keys):
        if k in RW.WEIGHT_PARAMS:
            assert acts_n[i], k
        else:  # v6 (the default) counts every arrival: the delays cannot move the probability
            assert acts_t[i] and not acts_n[i], k
    with pytest.raises(KeyError):
        RW.table_tangents(d, keys=("abs_psppo_scale", "nope"))
    with pytest.raises(ValueError):
        RW.table_tangents(d, select=np.ones(3, bool))
    with pytest.raises(ValueError):
        RW.table_tangents(d, convention="v7")
    # a partial params dict overrides theta0 in part
    tp = RW.table_tangents(d, params={"y11_scale": th0["y11_scale"]}, keys=("y11_scale", "tau_y11"))
    sub = np.asarray(tt["dnall"], np.float64)[:, [keys.index("y11_scale"), keys.index("tau_y11")]]
    np.testing.assert_allclose(np.asarray(tp["dnall"], np.float64), sub, rtol=rt, atol=rt * np.abs(sub).max())
    assert float(tt["untrusted"].sum()) == float(RW.expected(d, th0)["untrusted"])


@pytest.mark.parametrize("dtype", DTYPES)
def test_table_tangents_current_convention_and_target(dtype):
    """convention "current" counts the arrivals inside both histograms (the transport's ht) for the probability and
    the delays alike, with the derivatives of that count; with a target table the values and derivatives are those of
    the reweighted target table."""
    r = _run(dtype, CAP)
    d = r["path_record"].device()
    th0 = RW.generating_params(d)
    keys = ("abs_psppo_scale", "tio2_scale", "tau_y11")
    tc = RW.table_tangents(d, keys=keys, convention="current")
    assert tc["convention"] == "current"
    ht = r["ht"].astype(np.float64)
    np.testing.assert_array_equal(np.asarray(tc["nall"], np.float64), ht.sum(1))
    np.testing.assert_array_equal(np.asarray(tc["hta"], np.float64), ht)
    a = d.a
    both = (a["tns"] < NT) & (a["nem"] < NE)

    def ref(v):
        p = dict(th0, **dict(zip(keys, v)))
        w = jnp.where(both, RW.weights(d, p, time=False), 0)
        wt = jnp.where(both, RW.weights(d, p, time=True), 0)
        nall = jax.ops.segment_sum(w, a["lbin"], d.nbins)
        hta = jnp.zeros(d.nbins * NT, d.f).at[a["lbin"] * NT + jnp.minimum(a["tns"], NT - 1)].add(wt)
        return nall, hta.reshape(d.nbins, NT)
    jn, jh = jax.jacfwd(ref)(jnp.asarray([th0[k] for k in keys], d.f))
    rt = 1e-12 if dtype == "float64" else 1e-5
    for got, want in ((tc["dnall"], jn), (tc["dhta"], jh)):
        want = np.asarray(want, np.float64)
        np.testing.assert_allclose(np.asarray(got, np.float64), want, rtol=rt, atol=rt * np.abs(want).max())
    dt = _record(dtype).device(target="current_psppo_corrected")
    tt = RW.table_tangents(dt, keys=keys)
    e = RW.expected(dt, th0)
    np.testing.assert_allclose(np.asarray(tt["nall"]), np.asarray(e["nall"]), rtol=rt)

    def tab(v):
        ee = RW.expected(dt, dict(th0, **dict(zip(keys, v))))
        return ee["nall"]
    jt = np.asarray(jax.jacfwd(tab)(jnp.asarray([th0[k] for k in keys], dt.f)), np.float64)
    np.testing.assert_allclose(np.asarray(tt["dnall"], np.float64), jt, rtol=rt, atol=rt * np.abs(jt).max())


def test_reweighting_matches_a_direct_rerun():
    """The table reweighted from theta0 to NEAR agrees, within statistics, with a transport run at NEAR (another
    seed): per-bin expected counts, the mean arrival time (importance weights and the analytic delay kernel) and the
    fiber-emission distribution; and NEAR moves the table by much more than the statistics."""
    rec = _record("float64")
    d = rec.device()
    direct = _run("float64", 0, model=near_model(), seed=2)
    near = dict(RW.generating_params(d), **NEAR)
    e1 = jax.jit(lambda d_: RW.expected(d_, near))(d)
    e0 = jax.jit(lambda d_: RW.expected(d_, RW.generating_params(d)))(d)
    pe_d = direct["nall"] / direct["gen"]
    var_d = direct["nall"] / direct["gen"] ** 2
    pe_r, var_r = np.asarray(e1["pe"]), np.asarray(e1["pe_var"])
    chi2 = float(np.sum((pe_r - pe_d) ** 2 / (var_r + var_d)))
    assert chi2 < 26.1, (chi2, pe_r, pe_d)                     # 8 bins, p = 0.001
    tot_r, tot_d = pe_r.sum(), pe_d.sum()
    z = (tot_r - tot_d) / math.sqrt(var_r.sum() + var_d.sum())
    assert abs(z) < 4, (z, tot_r, tot_d)
    tot0, var0 = float(np.sum(e0["pe"])), float(np.sum(e0["pe_var"]))
    assert abs(tot_r - tot0) > 5 * math.sqrt(var_r.sum() + var0), (tot_r, tot0)
    assert float(e1["ess"]) > 0.3 * rec.n and float(e1["ess_time"]) > 0.2 * rec.n

    # mean arrival time (1 ns bins of the table) and mean number of fiber emissions
    def moments(h):
        h = np.asarray(h).sum(0)
        x = np.arange(len(h))
        m = (h * x).sum() / h.sum()
        return m, ((h * (x - m) ** 2).sum() / h.sum()) / h.sum()
    m_d, v_d = moments(direct["hta"])
    tns = np.asarray(d.a["tns"]).astype(float)
    w = np.where(tns < NT, np.asarray(RW.weights(d, near, time=True)), 0)
    m_r = np.sum(w * tns) / np.sum(w)
    v_r = np.sum(w ** 2 * (tns - m_r) ** 2) / np.sum(w) ** 2
    assert abs(m_r - m_d) < 4 * math.sqrt(v_r + v_d), (m_r, m_d)
    m0 = np.mean(tns[tns < NT])
    assert abs(m_r - m0) > 3 * math.sqrt(v_r), (m_r, m0)      # the time parameters move the mean
    edges = np.arange(NT + 1) - 0.5
    dens, trunc = jax.jit(lambda d_: RW.arrival_density(d_, near, edges))(d)
    assert float(trunc) < 1e-9
    m_k, _ = moments(dens)
    assert abs(m_k - m_d) < 4 * math.sqrt(v_r + v_d), (m_k, m_d)
    me_d, ve_d = moments(direct["hea"])
    me_r, _ = moments(e1["hea"])
    assert abs(me_r - me_d) < 4 * math.sqrt(2 * ve_d), (me_r, me_d)


# ----------------------------------------------------------------------------------------------- delay kernel
@pytest.mark.parametrize("dtype", DTYPES)
def test_delay_survival_closed_forms(dtype):
    """Uniformization against closed forms: one exponential, two equal rates (Erlang), two different rates
    (hypoexponential), three slots with a repeated rate (matrix exponential), a gap-free chain starting at slot 2,
    and no delays (a step at 0)."""
    f = jnp.float64 if dtype == "float64" else jnp.float32
    x = np.linspace(0.05, 30.0, 25)
    l1, l2, l3 = 0.7, 1.9, 0.25

    # Erlang(2, l1) + Exp(l2): P(> x) = e^{-l1 x}(1 + l1 x) + l1^2 e^{-l2 x} (e^{c x}(c x - 1) + 1) / c^2, c = l2 - l1
    c_ = l2 - l1
    ref3 = np.exp(-l1 * x) * (1 + l1 * x) + l1 ** 2 * np.exp(-l2 * x) * (np.exp(c_ * x) * (c_ * x - 1) + 1) / c_ ** 2
    cases = [
        ([l1, 1, 1, 1], [1, 0, 0, 0], np.exp(-l1 * x)),
        ([l1, l1, 1, 1], [1, 1, 0, 0], np.exp(-l1 * x) * (1 + l1 * x)),
        ([l1, l2, 1, 1], [1, 1, 0, 0], (l2 * np.exp(-l1 * x) - l1 * np.exp(-l2 * x)) / (l2 - l1)),
        ([l1, l2, l1, 1], [1, 1, 1, 0], ref3),
        ([1, 1, l3, l2], [0, 0, 1, 1], (l2 * np.exp(-l3 * x) - l3 * np.exp(-l2 * x)) / (l2 - l3)),
        ([1, 1, 1, 1], [0, 0, 0, 0], np.zeros_like(x)),
    ]
    rates = jnp.asarray(np.array([c[0] for c in cases]), f)
    act = jnp.asarray(np.array([c[1] for c in cases], bool))
    xx = jnp.asarray(np.broadcast_to(x, (len(cases), len(x))), f)
    surv, trunc = RW.delay_survival(rates, act, xx)
    assert float(jnp.max(trunc)) < 1e-12
    tol = 1e-6 if dtype == "float64" else 2e-4
    for i, c in enumerate(cases):
        np.testing.assert_allclose(np.asarray(surv[i]), c[2], atol=tol, err_msg=str(i))
    # at and below zero: survival 1 with delays, a step at 0 without
    s0, _ = RW.delay_survival(rates, act, jnp.asarray(np.broadcast_to([-1.0, 0.0], (len(cases), 2)), f))
    np.testing.assert_array_equal(np.asarray(s0[:, 0]), 1.0)
    np.testing.assert_array_equal(np.asarray(s0[:, 1]), [1, 1, 1, 1, 1, 0])


def _subset(rec, n):
    return replace(rec, arrays={k: v[:n] for k, v in rec.arrays.items()})


@pytest.mark.parametrize("dtype", DTYPES)
def test_arrival_density_gradients_and_normalisation(dtype):
    """The analytic-kernel time density: exact gradients in the time and weight parameters against central
    differences; at theta0 its total over all times is the number of records and its mean time agrees with theirs."""
    full = _record(dtype)
    rec = _subset(full, min(400, full.n))
    d = rec.device()
    edges = np.arange(0.0, 61.0, 4.0) - 0.5
    rng = np.random.default_rng(9)
    c = jnp.asarray(rng.normal(size=(d.nbins, len(edges) - 1)), d.f)

    def obj(th):
        dens, _ = RW.arrival_density(d, th, edges)
        return jnp.sum(c * dens) / rec.n
    th = dict(RW.generating_params(d))
    th.update({k: 0.5 * (th[k] + v) for k, v in NEAR.items()})
    keys = RW.TIME_PARAMS + ("tio2_scale", "eff_mppc_scale", "refl_mppc")
    eps, rtol = (1e-5, 1e-6) if dtype == "float64" else (1e-2, 5e-2)
    _fd_check(obj, th, keys, dtype, eps, rtol)
    # at theta0: the total over all times is the number of records, and the mean time is the transit time plus the
    # mean delays (decay + rise time constant of the scintillation, one decay time per WLS emission)
    th0 = RW.generating_params(d)
    tot, trunc = RW.arrival_density(d, th0, np.array([-0.5, 1e3]), terms=4096)
    assert float(trunc) < 1e-9
    assert float(jnp.sum(tot)) == pytest.approx(rec.n, rel=1e-4)
    ns = min(200, rec.n)
    sub = _subset(rec, ns).device()
    grid = np.arange(0.0, 120.5, 0.5)
    dens, trunc = RW.arrival_density(sub, th0, grid)
    assert float(trunc) < 1e-9
    h = np.asarray(dens).sum(0)
    m_k = np.sum(h * 0.5 * (grid[1:] + grid[:-1])) / h.sum()
    A = _subset(rec, ns).arrays
    tau = {1: th0["tau_psppo"], 2: th0["tau_popop"], 3: th0["tau_y11"]}
    tr = 1 / (1 / th0["scint_decay"] + 1 / th0["scint_rise"])
    mean = np.asarray(sub.a["transit"], np.float64) + th0["scint_decay"] + tr
    for i in range(ns):
        mean[i] += sum(tau[int(k)] for k in A["kind"][i, :int(A["nst"][i]) - 1])
    assert m_k == pytest.approx(mean.mean(), rel=2e-3)


# ----------------------------------------------------------------------------------------------- record object
def test_drained_records_own_their_memory():
    """Each call's drained records are copies, not views of the full buffer (a view keeps the buffer alive)."""
    from scintfibrefastsim.core.run import drain
    buf = {"t": jnp.arange(1 << 12, dtype=jnp.float32), "E": jnp.ones((1 << 12, 4), jnp.float32)}
    for n in (1, 5, 8, 1000, 1 << 12):
        out = drain(buf, n)
        for k, v in out.items():
            assert v.shape[0] == n and v.flags.owndata and v.base is None, (k, n)
        np.testing.assert_array_equal(out["t"], np.arange(n))
        assert out["E"].shape == (n, 4)


def test_record_save_load_and_refusals(tmp_path):
    rec = _record("float64")
    p = tmp_path / "rec.npz"
    rec.save(p)
    back = RW.PathRecord.load(p)
    for k, v in rec.arrays.items():
        np.testing.assert_array_equal(back.arrays[k], v)
        assert back.arrays[k].dtype == v.dtype
    assert back.theta0 == rec.theta0 and back.simtype == rec.simtype and back.reflector == rec.reflector
    th = dict(RW.generating_params(rec), **NEAR)
    a = RW.expected(rec.device(), th)["nall"]
    b = RW.expected(back.device(), th)["nall"]
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    with pytest.raises(ValueError, match="incomplete"):
        replace(rec, lost=3, complete=False).device()
    with pytest.raises(KeyError, match="unknown parameters"):
        RW.weights(rec.device(), {"tio2": 0.8})
    assert set(RW.generating_params(rec)) == set(RW.PARAMS)
    assert rec.theta0["y11_scale"] == 0.85 and rec.theta0["tio2_scale"] == 0.75


def test_zero_probabilities_give_zero_weights_not_nan():
    """A reflectivity, quantum yield or absorption scale of 0 at theta is a legal question: photons whose path needs
    the decision get weight 0, the others keep a finite weight, and nothing is NaN."""
    rec = _record("float64")
    d = rec.device()
    A = rec.arrays
    th0 = RW.generating_params(d)
    w = np.asarray(RW.weights(d, dict(th0, refl_reflector=0.0)))
    assert np.all(np.isfinite(w))
    np.testing.assert_array_equal(w[A["nrefl"] > 0], 0.0)
    np.testing.assert_allclose(w[A["nrefl"] == 0], 1.0, rtol=1e-12)
    w = np.asarray(RW.weights(d, dict(th0, refl_mppc=0.0)))
    assert np.all(np.isfinite(w))
    np.testing.assert_array_equal(w[A["nsipm"] > 0], 0.0)
    np.testing.assert_allclose(w[A["nsipm"] == 0], 1.0 / (1.0 - th0["refl_mppc"]), rtol=1e-12)
    w = np.asarray(RW.weights(d, dict(th0, qy_psppo_scale=0.0)))
    assert np.all(np.isfinite(w))
    has = np.any(A["kind"] == 1, 1)
    np.testing.assert_array_equal(w[has], 0.0)
    np.testing.assert_allclose(w[~has], 1.0, rtol=1e-12)
    g = jax.grad(lambda r: jnp.sum(RW.weights(d, dict(th0, refl_reflector=r))))(0.5)
    assert np.isfinite(float(g))


def _absorptions(rec):
    """Per record, the stages ended by a bulk absorption whose generating length is positive (the 1 / lambda density
    factors of the path)."""
    A = rec.arrays
    E = A["E"].astype(np.float64)
    valid = np.arange(E.shape[1])[None, :] < A["nst"][:, None]

    def pos(k):
        e, v = rec.tables[k]
        return np.interp(E, e, v) > 0

    kind = A["kind"]
    return np.sum(valid & (((kind == 1) & pos("abs_psppo")) | ((kind == 2) & pos("abs_popop")) |
                           ((kind == 3) & pos("abs_y11"))), 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_optical_depth_is_the_density_absorption_exponent(dtype):
    """Scaling every absorption length by k changes a record's log density by depth (1 - 1/k) - n_abs log k: the
    optical depth is the exponent the density uses. Every CI record is trusted (depth far below max_depth)."""
    rec = _record(dtype)
    d = rec.device()
    th0 = RW.generating_params(d)
    depth = rec.optical_depth()
    assert np.all(depth >= 0) and float(depth.max()) < 50.0
    assert int(RW.expected(d, th0)["untrusted"]) == 0
    k = 2.0
    th = dict(th0, abs_psppo_scale=k * th0["abs_psppo_scale"], abs_popop_scale=k * th0["abs_popop_scale"],
              y11_scale=k * th0["y11_scale"], y11_short_scale=k * th0["y11_short_scale"])
    dl = np.asarray(RW.log_density(d, th, time=False), np.float64) - \
        np.asarray(RW.log_density(d, th0, time=False), np.float64)
    want = depth * (1 - 1 / k) - _absorptions(rec) * math.log(k)
    tol = 1e-9 if dtype == "float64" else 2e-3
    np.testing.assert_allclose(dl, want, rtol=tol, atol=tol)
    print(f"\n[optical depth {dtype}] {rec.n} records: max {depth.max():.3f}, mean {depth.mean():.4f}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_untrusted_record_keeps_weight_one(dtype):
    """A record with an impossible path (optical depth 5000 at theta0) overflows its weight without the guard; with
    it the record keeps weight 1 at every theta and gets no gradient, and the other records are unchanged."""
    rec = _record(dtype)
    A = {k: v.copy() for k, v in rec.arrays.items()}
    e, v = rec.tables["abs_y11"]
    short = np.flatnonzero((e >= rec.y11_long_emax) & (v > 0))
    j = short[np.argmin(v[short])]                     # a short-component energy with the shortest Y11 length
    i = int(np.argmax(A["nst"]))
    last = int(A["nst"][i]) - 1
    A["E"][i, last] = e[j]
    A["lco"][i, last] = 5000.0 * v[j]
    bad = replace(rec, arrays=A)
    rest = rec.optical_depth()[i]                      # bounds the record's other stages
    assert 5000.0 <= bad.optical_depth()[i] < 5000.0 + rest + 5.0
    d, d_raw = bad.device(), bad.device(max_depth=np.inf)
    th0 = RW.generating_params(d)
    th = dict(th0, y11_short_scale=1.5 * th0["y11_short_scale"])
    w_raw = np.asarray(RW.weights(d_raw, th))
    assert not np.isfinite(w_raw[i])                   # exp(5000 / 3): the overflow the guard prevents
    w = np.asarray(RW.weights(d, th))
    assert w[i] == 1.0 and np.all(np.isfinite(w))
    others = np.arange(rec.n) != i
    np.testing.assert_array_equal(w[others], np.asarray(RW.weights(rec.device(), th))[others])
    e_ = RW.expected(d, th)
    assert int(e_["untrusted"]) == 1 and np.all(np.isfinite(np.asarray(e_["nall"])))
    g = jax.grad(lambda s: RW.weights(d, dict(th0, y11_short_scale=s))[i])(1.5 * th0["y11_short_scale"])
    assert float(g) == 0.0
    np.testing.assert_array_equal(np.asarray(RW.weights(d, th0)), 1.0)


# ----------------------------------------------------------------------------------------------- target tables
def test_corrected_psppo_table():
    """The PS+PPO absorption table with 3.32 eV where CRVStandalone prints 2.32: no duplicate energy, no dip at
    2.28-2.32 eV, 290 mm at 3.32 eV; identical elsewhere and in every other part of the model."""
    s, c = materials.CURRENT, optics.get("current_psppo_corrected")
    assert c is materials.CURRENT_PSPPO_CORRECTED
    assert np.all(np.diff(c.abs_psppo.e) > 0) and np.sum(np.diff(s.abs_psppo.e) == 0) == 1
    assert s.abs_psppo.value(2.30) < 2300.0 and s.abs_psppo.value(2.319) < 400.0     # the dip of the printed table
    assert c.abs_psppo.value(2.30) == pytest.approx(0.5 * (4210.0 + 3960.0))
    assert c.abs_psppo.value(3.32) == pytest.approx(290.0) and s.abs_psppo.value(3.32) == pytest.approx(310.0)
    x = np.linspace(2.0, 15.75, 20001)
    away = ~(((x > 2.28) & (x < 2.32)) | ((x > 3.28) & (x < 3.36)))
    np.testing.assert_array_equal(c.abs_psppo.value(x)[away], s.abs_psppo.value(x)[away])
    for f in dataclasses.fields(s):
        if f.name in ("name", "knobs", "abs_psppo"):
            continue
        a, b = getattr(s, f.name), getattr(c, f.name)
        if isinstance(a, G4Vector):
            np.testing.assert_array_equal(a.e, b.e)
            np.testing.assert_array_equal(a.v, b.v)
        else:
            assert a == b, f.name
    assert c.knob("psppo_abs_corrected", 0.0) == 1.0 and s.knob("psppo_abs_corrected", 0.0) == 0.0


def _psppo_log_ratio(rec, target):
    """Per record, log p_target / p_generating of the PS+PPO absorption decisions (float64, numpy): the only factor
    a target differing in abs_psppo changes."""
    A = rec.arrays
    e, v = rec.tables["abs_psppo"]
    g = G4Vector.__new__(G4Vector)
    g.e, g.v = np.asarray(e, np.float64), np.asarray(v, np.float64)
    E = A["E"].astype(np.float64)
    l0, lt = g.value(E), target.abs_psppo.value(E)
    valid = np.arange(E.shape[1])[None, :] < A["nst"][:, None]
    L = A["lsc"].astype(np.float64)
    term = -L * (1 / lt - 1 / l0) + np.where(A["kind"] == 1, np.log(l0 / lt), 0)
    return np.sum(np.where(valid, term, 0), 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_target_table_weights_are_the_table_ratio(dtype):
    """Reweighting to the corrected PS+PPO table: the weight is exactly the ratio of the PS+PPO absorption
    densities; the generating model as target changes nothing; the parameters still scale the target's table."""
    rec = _record(dtype)
    d0, ds = rec.device(), rec.device(target="current")
    th0 = RW.generating_params(d0)
    near = dict(th0, **NEAR)
    tol = 1e-12 if dtype == "float64" else 1e-6
    np.testing.assert_allclose(np.asarray(RW.weights(ds, near)), np.asarray(RW.weights(d0, near)), rtol=tol)
    dc = rec.device(target="current_psppo_corrected")
    assert dc.target == "current_psppo_corrected" and d0.target is None
    lw = np.log(np.asarray(RW.weights(dc, th0), np.float64))
    want = _psppo_log_ratio(rec, materials.CURRENT_PSPPO_CORRECTED)
    atol = 1e-9 if dtype == "float64" else 1e-3
    np.testing.assert_allclose(lw, want, rtol=0, atol=atol)
    moved = np.abs(want) > 1e-6
    assert moved.sum() >= 20, moved.sum()
    e_c, e_0 = RW.expected(dc, th0), RW.expected(d0, th0)
    assert float(e_c["ess"]) > 0.9 * rec.n
    assert float(np.sum(e_c["nall"])) == pytest.approx(float(np.sum(e_0["nall"])), rel=0.05)
    # the scale applies to the target's table: at abs_psppo_scale k the PS+PPO lengths are k x corrected
    k = 0.8
    lk = np.log(np.asarray(RW.weights(dc, dict(th0, abs_psppo_scale=k), time=False), np.float64))
    lk0 = np.log(np.asarray(RW.weights(d0, dict(th0, abs_psppo_scale=k), time=False), np.float64))
    t = materials.CURRENT_PSPPO_CORRECTED
    scaled = replace(t, abs_psppo=G4Vector(t.abs_psppo.e, k * t.abs_psppo.v))
    np.testing.assert_allclose(lk, _psppo_log_ratio(rec, scaled), rtol=0, atol=10 * atol)
    assert not np.allclose(lk, lk0)
    g = jax.grad(lambda s: jnp.sum(RW.weights(dc, dict(th0, abs_psppo_scale=s), time=False)))(1.0)
    assert np.isfinite(float(g))


def test_target_refusals():
    """A target that differs in what shapes the paths, or in the theta0 knobs, is refused."""
    rec = _record("float64")
    other_em = replace(materials.CURRENT, name="rw-test-em", em_ppo=G4Vector((2.0, 15.75), (1.0, 1.0)))
    with pytest.raises(ValueError, match="em_ppo"):
        rec.device(target=other_em)
    with pytest.raises(ValueError, match="y11_scale"):
        rec.device(target=materials.model("rw-test-y11", y11_scale=0.7))
    with pytest.raises(ValueError, match="refl_mppc"):
        rec.device(target=materials.model("rw-test-mppc", refl_mppc=0.1))
    fiber = materials.model("rw-test-contact", fiber_end="contact")
    with pytest.raises(ValueError, match="fiber_end"):
        rec.device(target=fiber)
    m = materials.CURRENT
    q = G4Vector.__new__(G4Vector)
    q.e, q.v = m.qy_psppo.e.copy(), np.maximum(m.qy_psppo.v, 0.5)       # PS+PPO re-emission below 3.39 eV
    with pytest.raises(ValueError, match="qy_psppo nonzero"):
        rec.device(target=replace(m, name="rw-test-qy-support", qy_psppo=q))
    with pytest.raises(ValueError, match="not registered"):
        replace(rec, model="rw-test-unregistered").device(target="current_psppo_corrected")
    with pytest.raises(ValueError, match="record's generating tables"):
        replace(rec, model=low_psppo_model()).device(target="current_psppo_corrected")
    with pytest.raises(ValueError, match="splits the Y11 table"):
        rec.device(target=replace(m, name="rw-test-y11-split", knobs=tuple(
            (k, 2.6 if k == "y11_long_emax" else v) for k, v in m.knobs)))


@pytest.mark.parametrize("table, lo, hi, length, conv", [("abs_psppo", 3.4, 99.0, "lsc", 1),
                                                       ("abs_y11", 3.0, 3.3, "lco", 3)])
def test_target_zero_length_gives_zero_weight(table, lo, hi, length, conv):
    """A target absorption length of 0 (energies lo-hi) where the generating one is not: a stage there that crossed
    the absorber's medium or ended in it cannot occur (weight 0); one that never entered the medium is untouched;
    nothing is NaN, and the gradient stays finite."""
    rec = _record("float64")
    m = materials.CURRENT
    x = getattr(m, table)
    a = G4Vector.__new__(G4Vector)
    a.e, a.v = x.e.copy(), np.where((x.e >= lo) & (x.e <= hi), 0.0, x.v)
    t = replace(m, name=f"rw-test-zero-{table}", **{table: a})
    d = rec.device(target=t)
    th0 = RW.generating_params(d)
    w = np.asarray(RW.weights(d, th0))
    assert not np.isnan(w).any()
    A = rec.arrays
    valid = np.arange(A["E"].shape[1])[None, :] < A["nst"][:, None]
    E = A["E"].astype(np.float64)
    zero = valid & (a.value(E) == 0)
    hit = np.any(zero & ((A[length] > 0) | (A["kind"] == conv)), 1)
    same = a.value(E) == x.value(E)                    # zeroing the points also changes the neighbouring intervals
    spared = np.any(zero, 1) & ~hit & np.all(~valid | zero | same, 1)
    assert hit.sum() > 0
    np.testing.assert_array_equal(w[hit], 0.0)
    assert np.all(np.isfinite(w[~hit])) and np.all(w[~hit] > 0)
    ref = np.asarray(RW.weights(rec.device(target="current"), th0))
    np.testing.assert_allclose(w[spared], ref[spared], rtol=1e-12)
    print(f"\n[zero {table}] hit {hit.sum()} spared {spared.sum()} of {rec.n}")
    g = jax.grad(lambda s_: jnp.sum(RW.weights(d, dict(th0, abs_psppo_scale=s_), time=False)))(1.0)
    assert np.isfinite(float(g))


def test_target_zero_probability_gradient_is_finite():
    """A target quantum yield or PDE of 0 gives the paths that need it weight 0 and a finite gradient (not NaN)."""
    rec = _record("float64")
    m = materials.CURRENT
    q = G4Vector.__new__(G4Vector)
    q.e, q.v = m.qy_popop.e.copy(), np.zeros_like(m.qy_popop.v)
    t = replace(m, name="rw-test-zero-qy-popop", qy_popop=q)
    d = rec.device(target=t)
    th0 = RW.generating_params(d)
    w = np.asarray(RW.weights(d, th0))
    has = np.any(rec.arrays["kind"] == 2, 1)
    assert has.sum() > 0
    np.testing.assert_array_equal(w[has], 0.0)
    g = jax.grad(lambda s_: jnp.sum(RW.weights(d, dict(th0, qy_popop_scale=s_), time=False)))(1.0)
    assert np.isfinite(float(g))


def low_psppo_model():
    """A table no parameter reaches: PS+PPO absorption lengths x 0.1 below 3.3 eV, unchanged above."""
    name = "rw-test-psppo-low"
    if name not in optics.MODELS:
        m = materials.CURRENT
        v = np.where(m.abs_psppo.e < 3.3, 0.1, 1.0) * m.abs_psppo.v
        a = G4Vector.__new__(G4Vector)
        a.e, a.v = m.abs_psppo.e.copy(), v
        optics.register(replace(m, name=name, abs_psppo=a))
    return name


def test_target_table_matches_a_direct_rerun():
    """Reweighting to a table that no parameter reaches agrees, within statistics, with a transport run with that
    table (another seed), and moves the table by much more than the statistics."""
    rec = _record("float64")
    d = rec.device(target=low_psppo_model())
    direct = _run("float64", 0, model=low_psppo_model(), seed=3)
    th0 = RW.generating_params(d)
    e1 = jax.jit(lambda d_: RW.expected(d_, th0))(d)
    e0 = jax.jit(lambda d_: RW.expected(d_, th0))(rec.device())
    pe_d = direct["nall"] / direct["gen"]
    var_d = direct["nall"] / direct["gen"] ** 2
    pe_r, var_r = np.asarray(e1["pe"]), np.asarray(e1["pe_var"])
    chi2 = float(np.sum((pe_r - pe_d) ** 2 / (var_r + var_d)))
    assert chi2 < 26.1, (chi2, pe_r, pe_d)                     # 8 bins, p = 0.001
    tot_r, tot_d = pe_r.sum(), pe_d.sum()
    assert abs(tot_r - tot_d) < 4 * math.sqrt(var_r.sum() + var_d.sum()), (tot_r, tot_d)
    tot0 = float(np.sum(e0["pe"]))
    w = np.asarray(RW.weights(d, th0, time=False))
    g = np.asarray(rec.gen, np.float64)[np.asarray(rec.arrays["lbin"])]
    var_diff = float(np.sum((1 - w) ** 2 / g ** 2))           # the same records: the variance of the difference
    assert abs(tot_r - tot0) > 5 * math.sqrt(var_diff), (tot_r, tot0, var_diff)
    print(f"\n[target low PS+PPO] pe reweighted {tot_r:.5f} direct {tot_d:.5f} theta0 {tot0:.5f} chi2 {chi2:.1f}"
          f" ess {float(e1['ess']) / rec.n:.3f}")
