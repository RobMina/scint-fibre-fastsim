"""One central fibre in the stochastic photon sampler: table validation, geometry, two-fibre tables unchanged, and the
JAX twin against the NumPy reference (chi^2 on arrival-time and fibre-end histograms, float32 and float64)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from scintfibrefastsim.response import arrivals as A

DTYPES = ("float32", "float64")
P_MIN = 0.001
# a TMS-like strip: 36 x 16 mm, one central 1.4 mm fibre in a 1.6 x 1.6 mm hole (half sizes in mm)
HT, HW, HL, RX, RY, RF, RC = 8.0, 18.0, 1000.0, 1.6, 1.6, 0.7, 1.0


def _edges():
    return {"x": np.linspace(0, HT, 5), "y": np.linspace(-HW, HW, 9), "z": np.linspace(-HL, HL, 11),
            "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
            "r": np.linspace(0, RF, 4)}


def _table(rng, n_fibers=1, sep=0.0):
    def tab(n, D=24):
        d = rng.integers(0, 40, (n, D)).astype(np.uint8)
        return A.SourceTable(rng.uniform(0.0, 0.05, n).astype(np.float32), d, d.sum(1, dtype=np.int32))

    T = {"scint": tab(4 * 8 * 10), "ckscint": tab(4 * 8 * 10 * 3), "ckfiber": tab(3 * 4 * 3 * 3 * 10)}
    return A.PhotonTable(HT, HW, HL, sep, RX, RY, RF, RC, _edges(), T, n_fibers=n_fibers)


def _rows(rng, R=16000):
    """Short segments inside the strip; the second half are the first half mirrored in z, read by channel 1 (the
    other end of the one fibre)."""
    h = R // 2
    s = np.c_[rng.uniform(-HT + 1, HT - 1, h), rng.uniform(-HW + 1, HW - 1, h), rng.uniform(-900, 900, h)]
    s[: h // 4, :2] = rng.uniform(-0.6, 0.6, (h // 4, 2))          # a quarter start near the fibre
    d = np.c_[rng.normal(0, 1.5, h), rng.normal(0, 1.5, h), rng.normal(0, 3.0, h)]
    t0 = rng.uniform(0, 100, h)
    nsub = np.maximum((np.linalg.norm(d, axis=1) / 0.1).astype(np.int64), 1)
    base = {"s": s, "d": d, "t0": t0, "t1": t0 + 0.05, "nsub": nsub, "beta": rng.uniform(0.6, 1, h),
            "theta": rng.uniform(0, np.pi, h), "dev": np.ones(h), "n_scint": rng.integers(0, 30, h),
            "n_ck_s": rng.integers(0, 3, h), "n_ck_f": rng.integers(0, 3, h)}
    mirror = dict(base, s=s * [1, 1, -1], d=d * [1, 1, -1])
    rows = {k: np.concatenate([base[k], mirror[k]]) for k in base}
    rows["step"] = np.arange(R)
    rows["chan"] = np.r_[np.zeros(h, np.int64), np.ones(h, np.int64)]
    return rows


def test_table_validates_the_fibre_layout():
    rng = np.random.default_rng(0)
    assert _table(rng).n_fibers == 1
    with pytest.raises(ValueError, match="fiber_separation must be 0"):
        _table(rng, n_fibers=1, sep=10.0)
    with pytest.raises(ValueError, match="n_fibers"):
        _table(rng, n_fibers=3)
    duck = type("Duck", (), {"fiber_separation": 26.0})()          # duck-typed tables without n_fibers: two fibres
    assert A.fiber_half_separation(duck) == 13.0


def test_one_central_hole_and_fibre():
    L = _table(np.random.default_rng(0))
    x = np.array([0.0, 0.0, 1.7, 0.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0, 13.0, -13.0, 1.7])
    z = np.zeros(6)
    assert A.inside_scint(L, x, y, z).tolist() == [False, False, True, True, True, True]
    fb, r, _ = A.inside_fiber(L, x, y, z, np.ones(6), np.zeros(6))
    assert fb.tolist() == [True, False, False, False, False, False] and r[1] == 1.0
    two = _table(np.random.default_rng(0), n_fibers=2, sep=26.0)
    assert A.inside_scint(two, x, y, z).tolist() == [True, True, True, False, False, True]


def test_two_fibre_tables_are_unchanged():
    two = _table(np.random.default_rng(0), n_fibers=2, sep=26.0)
    assert A.strip_constants(two) == (HT, HW, HL, 26.0, RX, RY, RF, RC)
    assert A.strip_constants(_table(np.random.default_rng(0)))[3] == 0.0
    # an explicit one-fibre table samples exactly as the same table declared with two coincident fibres
    one = _table(np.random.default_rng(1))
    coincident = dataclasses.replace(one, n_fibers=2)
    rows = _rows(np.random.default_rng(2), 2000)
    a = A.substep_photons(one, rows, np.random.default_rng(3))
    b = A.substep_photons(coincident, rows, np.random.default_rng(3))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a[2]) > 0


def _chi2_p(a, b):
    """Two-sample chi^2 test of two histograms (unequal totals); p-value from the chi^2 survival function."""
    from jax.scipy.special import gammaincc
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = (a + b) > 0
    a, b = a[m], b[m]
    A_, B_ = a.sum(), b.sum()
    chi2 = (((a * np.sqrt(B_ / A_) - b * np.sqrt(A_ / B_)) ** 2) / (a + b)).sum()
    dof = len(a) - 1
    return float(gammaincc(dof / 2.0, chi2 / 2.0)), chi2, dof


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twin_matches_numpy_on_one_fibre(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.response import arrivals_jax as AJ
    L = _table(np.random.default_rng(4))
    rows = _rows(np.random.default_rng(5))
    s1, c1, t1 = A.substep_photons(L, rows, np.random.default_rng(6))
    dt = AJ.DeviceTable(L, dtype)
    assert dt.const[3] == 0.0
    s2, c2, t2 = AJ.substep_photons(dt, rows, jax.random.PRNGKey(7))
    assert len(t1) >= 100_000 and len(t2) >= 100_000
    assert np.array_equal(c1, rows["chan"][s1]) and np.array_equal(c2, rows["chan"][s2])
    p_end, *_ = _chi2_p(np.bincount(c1, minlength=2), np.bincount(c2, minlength=2))
    edges = np.arange(0.0, 26.0, 1.0)
    h1, _ = np.histogram(t1 - rows["t0"][s1], edges)
    h2, _ = np.histogram(t2 - rows["t0"][s2], edges)
    p_time, *_ = _chi2_p(h1, h2)
    assert p_end >= P_MIN and p_time >= P_MIN, (p_end, p_time)
