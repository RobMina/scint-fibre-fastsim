"""Stochastic photon arrivals: NumPy reference helpers, and the JAX twin against it in float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.core.binning import Binning
from scintfibrefastsim.response import arrivals as A

DTYPES = ("float32", "float64")


def test_find_bin_has_inclusive_edges():
    e = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([-0.1, 0.0, 0.5, 1.0, 2.999, 3.0, 3.1])
    assert A.find_bin(e, v).tolist() == [-1, 0, 0, 0, 2, 2, -1]


def test_find_bin_jax_matches_numpy():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.response import arrivals_jax as AJ
    e = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([-0.1, 0.0, 0.5, 1.0, 2.999, 3.0, 3.1])
    assert np.asarray(AJ.find_bin(jnp.asarray(e), jnp.asarray(v))).tolist() == A.find_bin(e, v).tolist()


def test_flat_bin_is_the_binning_numbering():
    edges = {k: np.linspace(0, 1, n + 1) for k, n in zip(("beta", "theta", "phi", "r", "z"), (3, 4, 2, 5, 6))}
    b = Binning(edges=edges, order={2: list(A.ORDER["ckfiber"])})
    rng = np.random.default_rng(0)
    idx = {k: rng.integers(0, len(edges[k]) - 1, 50) for k in edges}
    nb = {k: len(v) - 1 for k, v in edges.items()}
    flat = A.flat_bin(idx, nb, A.ORDER["ckfiber"])
    assert np.array_equal(flat, np.ravel_multi_index(tuple(idx[k] for k in A.ORDER["ckfiber"]), b.shape(2)))
    idx["r"][3] = -1
    assert A.flat_bin(idx, nb, A.ORDER["ckfiber"])[3] == -1


def test_counts_and_cerenkov():
    cmap = np.array([[0.5, 0.0], [0.6, 10.0], [1.0, 50.0]])
    assert np.allclose(A.cerenkov_per_mm(np.array([0.25, 0.55, 0.8, 1.2]), np.array([1, 1, -2, 1]), cmap),
                       [0.0, 5.0, 60.0, 50.0])
    b = A.beta_of(np.array([105.66, 0.0]), np.array([105.66, 0.0]), np.array([105.66, 0.0]))
    assert np.isclose(b[0], 1 / np.sqrt(2)) and b[1] == 1.0
    n = A.per_substep(np.full(20000, 400.0), np.full(20000, 10), np.random.default_rng(0))
    assert n.dtype == np.int64 and abs(n.mean() - 40.0) < 0.1


def _table(rng, decay=0.0):
    edges = {"x": np.linspace(0, 10, 5), "y": np.linspace(-26, 26, 9), "z": np.linspace(-1000, 1000, 11),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}

    def tab(n, D=20, E=3):
        d = rng.integers(0, 40, (n, D)).astype(np.uint8)
        e = rng.integers(0, 40, (n, E)).astype(np.uint8)
        return A.SourceTable(rng.uniform(0, 0.01, n).astype(np.float32), d, d.sum(1, dtype=np.int32), e,
                             e.sum(1, dtype=np.int32))

    T = {"scint": tab(320), "ckscint": tab(960), "ckfiber": tab(1080)}
    return A.PhotonTable(9.64, 25.42, 1000.0, 26.0, 2.0, 1.0, 0.7, 1.75, edges, T, fiber_decay_time=decay)


def _rows(rng, R=3000):
    a = np.c_[rng.uniform(-9, 9, R), rng.uniform(-25, 25, R), rng.uniform(-900, 900, R)]
    d = np.c_[rng.normal(0, 5, R), rng.normal(0, 5, R), rng.normal(0, 30, R)]
    t0 = rng.uniform(0, 1e3, R)
    return {"s": a, "d": d, "t0": t0, "t1": t0 + 0.1,
            "nsub": np.maximum((np.linalg.norm(d, axis=1) / 0.1).astype(np.int64), 1),
            "beta": rng.uniform(0.6, 1, R), "theta": rng.uniform(0, np.pi, R), "dev": np.ones(R),
            "step": np.arange(R), "chan": np.arange(R) * 4, "n_scint": rng.integers(0, 30, R),
            "n_ck_s": rng.integers(0, 3, R), "n_ck_f": rng.integers(0, 2, R)}


def test_numpy_reference_is_reproducible_and_bounded():
    rng = np.random.default_rng(0)
    L, rows = _table(rng), _rows(rng)
    s1, c1, t1 = A.substep_photons(L, rows, np.random.default_rng(1))
    s2, c2, t2 = A.substep_photons(L, rows, np.random.default_rng(1))
    assert np.array_equal(t1, t2) and len(t1) > 0
    assert np.all(t1 >= rows["t0"][s1]) and np.array_equal(c1, rows["chan"][s1])
    assert len(t1) <= int(((rows["n_scint"] + rows["n_ck_s"] + rows["n_ck_f"]) * rows["nsub"]).sum())
    Ld = _table(np.random.default_rng(0), decay=7.0)
    _, _, td = A.substep_photons(Ld, rows, np.random.default_rng(1))
    assert np.mean(td - rows["t0"][A.substep_photons(Ld, rows, np.random.default_rng(1))[0]]) > np.mean(
        t1 - rows["t0"][s1])                                     # fibre re-emission delays add time


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twin_matches_numpy_statistically(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.response import arrivals_jax as AJ
    rng = np.random.default_rng(0)
    L, rows = _table(rng), _rows(rng)
    s1, _, t1 = A.substep_photons(L, rows, np.random.default_rng(1))
    dt = AJ.DeviceTable(L, dtype)
    assert dt.prob.dtype == np.dtype(dtype) and dt.edges["z"].dtype == np.dtype(dtype)
    s2, c2, t2 = AJ.substep_photons(dt, rows, jax.random.PRNGKey(1))
    assert t2.dtype == np.float64 and np.array_equal(c2, rows["chan"][s2])
    assert abs(len(t2) / len(t1) - 1) < 5 * np.sqrt(2 / len(t1))          # two independent counts
    d1, d2 = t1 - rows["t0"][s1], t2 - rows["t0"][s2]
    assert abs(d1.mean() - d2.mean()) < 5 * np.sqrt(d1.var() / len(d1) + d2.var() / len(d2))
    s3, _, t3 = AJ.substep_photons(dt, rows, jax.random.PRNGKey(1))
    assert np.array_equal(t2, t3)                                     # same key -> bit-identical


@pytest.mark.parametrize("dtype", DTYPES)
def test_device_photons_fused_and_split_agree(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.response import arrivals_jax as AJ
    rng = np.random.default_rng(4)
    L, rows = _table(rng), _rows(rng, 800)
    dt = AJ.DeviceTable(L, dtype)
    fused = AJ.device_photons(dt, rows, jax.random.PRNGKey(5))
    split = AJ.device_photons(dt, rows, jax.random.PRNGKey(5), split=True)
    assert not bool(fused["overflow"]) and not bool(split["overflow"])
    for k in ("step", "chan", "valid"):                              # same keys: the same photons
        assert np.array_equal(np.asarray(fused[k]), np.asarray(split[k])), k
    v = np.asarray(fused["valid"])                                    # the padded tail holds no arrivals
    tf, ts = np.asarray(fused["time"])[v], np.asarray(split["time"])[v]
    assert np.array_equal(tf, ts) if dtype == "float64" else np.allclose(tf, ts, rtol=1e-6)
    _, _, t_ref = AJ.substep_photons(dt, rows, jax.random.PRNGKey(6))
    assert abs(v.sum() / len(t_ref) - 1) < 5 / np.sqrt(len(t_ref))   # other keys: the same law


def test_float32_and_float64_agree_statistically():
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.response import arrivals_jax as AJ
    rng = np.random.default_rng(2)
    L, rows = _table(rng), _rows(rng)
    out = {d: AJ.substep_photons(AJ.DeviceTable(L, d), rows, jax.random.PRNGKey(3)) for d in DTYPES}
    n64, n32 = len(out["float64"][2]), len(out["float32"][2])
    assert abs(n32 / n64 - 1) < 5 * np.sqrt(2 / n64)


def test_device_table_refuses_fibre_decay():
    pytest.importorskip("jax")
    from scintfibrefastsim.response import arrivals_jax as AJ
    with pytest.raises(NotImplementedError):
        AJ.DeviceTable(_table(np.random.default_rng(0), decay=7.0))
