"""Single-ended strip expected response: closed-form two-path attenuation, timing limits, NumPy vs JAX in float32
and float64."""
from __future__ import annotations

import math

import numpy as np
import pytest

from scintfibrefastsim.response import strip as S

DTYPES = ("float32", "float64")
RTOL = {"float32": 1e-5, "float64": 1e-12}
# timing: quadrature vs closed-form limits (f64), and float32 vs float64 of the same quadrature
T_RTOL_LIMIT = 1e-9
T_RTOL = {"float32": 1e-4, "float64": 1e-12}

# Illustrative values (no experiment): yield, Birks, attenuation, path factor, split, reflectivity, decays, index
P = S.StripParams(light_yield=40.0, birks_kb=0.1, atten_length=4000.0, path_factor=1.7, frac_short=0.45,
                  far_reflectivity=0.3, tau_scint=2.5, tau_wls=11.0, refractive_index=1.55)


def _closed_form(edep, dedx, d, length, p):
    n0 = p.light_yield * edep / (1.0 + p.birks_kb * dedx)
    ls, ll = p.path_factor * d, p.path_factor * (2.0 * length - d)
    v = S.C_MM_NS / p.refractive_index
    return (n0 * p.frac_short * math.exp(-ls / p.atten_length),
            n0 * (1.0 - p.frac_short) * p.far_reflectivity * math.exp(-ll / p.atten_length), ls / v, ll / v)


def _inputs(rng, n=500):
    length = rng.uniform(500.0, 4000.0, n)
    return rng.uniform(0.01, 5.0, n), rng.uniform(0.0, 10.0, n), rng.uniform(0, 1, n) * length, length


def test_expected_matches_the_closed_form():
    edep, dedx, d, length = _inputs(np.random.default_rng(0))
    out = S.expected(edep, dedx, d, length, P)
    ref = np.array([_closed_form(*x, P) for x in zip(edep, dedx, d, length)]).T
    for got, want in zip(out, ref):
        assert np.allclose(got, want, rtol=RTOL["float64"], atol=0)


def test_attenuation_limits():
    one = S.expected(1.0, 0.0, 0.0, 1000.0, P._replace(far_reflectivity=0.0))
    assert one.pe_short == P.light_yield * P.frac_short and one.pe_long == 0.0 and one.t_short == 0.0
    far = S.expected(1.0, 0.0, 1000.0, 1000.0, P._replace(far_reflectivity=1.0))       # emission at the far end
    assert math.isclose(far.pe_short / far.pe_long, P.frac_short / (1 - P.frac_short), rel_tol=1e-14)
    assert math.isclose(far.t_short, far.t_long, rel_tol=1e-15)
    assert math.isclose(far.t_short, P.path_factor * 1000.0 * P.refractive_index / S.C_MM_NS, rel_tol=1e-15)
    q = S.expected(2.0, 4.0, 0.0, 1000.0, P)
    assert math.isclose(q.pe_short, P.light_yield * 2.0 / (1 + 0.4) * P.frac_short, rel_tol=1e-15)
    # one attenuation length of fibre path costs a factor e
    a = S.expected(1.0, 0.0, 0.0, 1e4, P)
    b = S.expected(1.0, 0.0, P.atten_length / P.path_factor, 1e4, P)
    assert math.isclose(a.pe_short / b.pe_short, math.e, rel_tol=1e-13)


def test_delay_survival_forms():
    x = np.linspace(0.0, 200.0, 4001)
    for p in (P, P._replace(tau_wls=P.tau_scint), P._replace(tau_wls=0.0)):
        s = S.delay_survival(x, p)
        assert s[0] == 1.0 and np.all(np.diff(s) <= 1e-15) and S.delay_survival(-1.0, p) == 1.0
        assert math.isclose(np.trapezoid(s, x) if hasattr(np, "trapezoid") else np.trapz(s, x),
                            p.tau_scint + p.tau_wls, rel_tol=1e-4)            # E[X] = tau_scint + tau_wls
    assert np.allclose(S.delay_survival(x, P._replace(tau_wls=0.0)), np.exp(-x / P.tau_scint), rtol=1e-14)
    tau = P.tau_scint
    assert np.allclose(S.delay_survival(x, P._replace(tau_wls=tau)), (1 + x / tau) * np.exp(-x / tau), rtol=1e-14)


def test_first_photon_time_limits():
    t0 = 7.0
    one = S.first_photon_time(1.0, 0.0, t0, 50.0, P)
    assert math.isclose(one, t0 + P.tau_scint + P.tau_wls, rel_tol=T_RTOL_LIMIT)
    p0 = P._replace(tau_wls=0.0)
    for n in (1.0, 10.0, 300.0):
        assert math.isclose(S.first_photon_time(n, 0.0, t0, 0.0, p0), t0 + P.tau_scint / n, rel_tol=T_RTOL_LIMIT)
    pe = P._replace(tau_wls=P.tau_scint)
    assert math.isclose(S.first_photon_time(1.0, 0.0, t0, 0.0, pe), t0 + 2 * P.tau_scint, rel_tol=T_RTOL_LIMIT)
    # the long path alone, and two paths with one start = one path with all photons
    assert math.isclose(S.first_photon_time(0.0, 1.0, 0.0, t0, P), t0 + P.tau_scint + P.tau_wls,
                        rel_tol=T_RTOL_LIMIT)
    assert math.isclose(S.first_photon_time(3.0, 5.0, t0, t0, P), S.first_photon_time(8.0, 0.0, t0, 0.0, P),
                        rel_tol=1e-13)
    assert np.isnan(S.first_photon_time(0.0, 0.0, t0, t0, P))
    assert S.first_photon_time(2.0, 0.0, t0, 0.0, P._replace(tau_scint=0.0, tau_wls=0.0)) == t0
    # a far later second path changes nothing; more photons arrive earlier
    assert math.isclose(S.first_photon_time(5.0, 5.0, t0, t0 + 1e4, P), S.first_photon_time(5.0, 0.0, t0, 0.0, P),
                        rel_tol=1e-12)
    ts = S.first_photon_time(np.array([1.0, 2.0, 5.0, 20.0, 300.0]), np.zeros(5), t0, 0.0, P)
    assert np.all(np.diff(ts) < 0)
    assert np.isnan(S.first_photon_time(-1.0, 3.0, t0, t0, P)) and np.isnan(S.first_photon_time(3.0, -1.0, t0, t0, P))


def test_first_photon_time_below_one_photon():
    """The integration range stretches as 1 / n: tau / n with tau_wls = 0, and the one-photon mean scaled."""
    t0, p0 = 7.0, P._replace(tau_wls=0.0)
    for n in (0.01, 0.1, 0.5):
        assert math.isclose(S.first_photon_time(n, 0.0, t0, 0.0, p0), t0 + P.tau_scint / n, rel_tol=T_RTOL_LIMIT)
        assert math.isclose(S.first_photon_time(0.0, n, 0.0, t0, p0), t0 + P.tau_scint / n, rel_tol=T_RTOL_LIMIT)
    # few photons on the early path, many on a later one: the early path's count sets the range. Exact:
    # tau / n_s (1 - e^-a) + e^-a tau / (n_s + n_l), a = n_s gap / tau (the kink at the gap limits the quadrature)
    n_s, n_l, gap = 0.05, 50.0, 50.0
    a = n_s * gap / P.tau_scint
    exact = t0 + P.tau_scint / n_s * (1 - math.exp(-a)) + math.exp(-a) * P.tau_scint / (n_s + n_l)
    assert math.isclose(S.first_photon_time(n_s, n_l, t0, t0 + gap, p0), exact, rel_tol=2e-3)


def test_first_photon_time_against_sampling():
    rng = np.random.default_rng(1)
    n_s, n_l, ts, tl, trials = 4, 3, 2.0, 6.0, 200_000
    d = rng.exponential(P.tau_scint, (trials, n_s + n_l)) + rng.exponential(P.tau_wls, (trials, n_s + n_l))
    first = np.minimum((ts + d[:, :n_s]).min(1), (tl + d[:, n_s:]).min(1))
    got = S.first_photon_time(n_s, n_l, ts, tl, P)
    assert abs(first.mean() - got) <= 3 * first.std() / math.sqrt(trials)


def test_quadrature_refuses_even_grids():
    with pytest.raises(ValueError):
        S.quadrature(P, 100)


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_jax_matches_numpy(dtype):
    pytest.importorskip("jax")
    from scintfibrefastsim.response import strip_jax as SJ
    edep, dedx, d, length = _inputs(np.random.default_rng(2))
    ref = S.expected(edep, dedx, d, length, P)
    got = SJ.expected(edep, dedx, d, length, P, dtype=dtype)
    for g, r in zip(got, ref):
        assert np.asarray(g).dtype == np.dtype(dtype)
        assert np.allclose(np.asarray(g, float), r, rtol=RTOL[dtype], atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_first_photon_time_jax_matches_numpy(dtype):
    pytest.importorskip("jax")
    from scintfibrefastsim.response import strip_jax as SJ
    rng = np.random.default_rng(3)
    n = 200
    n_s, n_l = rng.uniform(0.5, 50.0, n), rng.uniform(0.0, 20.0, n)
    t_s, t_l = rng.uniform(0.0, 30.0, n), rng.uniform(10.0, 60.0, n)
    for p in (P, P._replace(tau_wls=P.tau_scint), P._replace(tau_wls=0.0)):
        ref = S.first_photon_time(n_s, n_l, t_s, t_l, p)
        got = np.asarray(SJ.first_photon_time(n_s, n_l, t_s, t_l, p, dtype=dtype))
        assert got.dtype == np.dtype(dtype)
        assert np.allclose(got.astype(float), ref, rtol=T_RTOL[dtype], atol=0)
    assert np.isnan(np.asarray(SJ.first_photon_time(0.0, 0.0, 1.0, 1.0, P, dtype=dtype)))
    assert np.isnan(np.asarray(SJ.first_photon_time(-1.0, 2.0, 1.0, 1.0, P, dtype=dtype)))
    # below one photon, and decay times just apart (the float32 device code switches to the equal-tau form)
    small = rng.uniform(0.01, 1.0, n)
    for p in (P, P._replace(tau_wls=0.0), P._replace(tau_wls=P.tau_scint * (1 + 1e-5))):
        ref = S.first_photon_time(small, np.zeros(n), t_s, t_l, p)
        got = np.asarray(SJ.first_photon_time(small, np.zeros(n), t_s, t_l, p, dtype=dtype))
        assert np.allclose(got.astype(float), ref, rtol=T_RTOL[dtype], atol=0)


def test_jax_is_differentiable_in_the_parameters():
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.response import strip_jax as SJ

    def pe(atten):
        return SJ.expected(1.0, 0.0, 1000.0, 2000.0, P._replace(atten_length=atten)).pe_short

    g = float(jax.grad(pe)(P.atten_length))
    ls = P.path_factor * 1000.0
    want = P.light_yield * P.frac_short * math.exp(-ls / P.atten_length) * ls / P.atten_length ** 2
    assert math.isclose(g, want, rel_tol=1e-10)

    def tfirst(tau):
        return SJ.first_photon_time(1.0, 0.0, 0.0, 0.0, P._replace(tau_wls=tau))

    assert math.isclose(float(jax.grad(tfirst)(P.tau_wls)), 1.0, rel_tol=1e-6)   # d/dtau (tau_s + tau_w)
