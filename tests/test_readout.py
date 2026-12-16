"""Generic channel readout: window, dead time (non-paralysable and paralysable), threshold and zero suppression;
analytic dead-time losses and Poisson thresholds; NumPy reference vs JAX twin in float32 and float64."""
from __future__ import annotations

import math

import numpy as np
import pytest

from scintfibrefastsim.backends import readout as R

DTYPES = ("float32", "float64")
RTOL = {"float32": 1e-5, "float64": 1e-12}
TIMES = np.array([0.0, 50.0, 130.0, 200.0, 260.0, 400.0])
CHARGE = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])


def _one_channel(cfg):
    return R.readout(np.zeros(len(TIMES), np.int64), TIMES, CHARGE, cfg)


def test_non_paralysable_window_and_dead_time():
    out = _one_channel(R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0))
    # 0 opens (50 merged), dead to 220: 130, 200 lost; 260 opens (window to 380, dead to 480): 400 lost
    assert out["time"].tolist() == [0.0, 260.0]
    assert out["charge"].tolist() == [3.0, 16.0] and out["n_hits"].tolist() == [2, 1]
    assert out["hit_record"].tolist() == [0, 0, -1, -1, 1, -1]
    assert out["hit_lost"].tolist() == [False, False, True, True, False, True]


def test_paralysable_dead_time_extends_on_lost_hits():
    out = _one_channel(R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0, paralysable=True))
    # dead to 220 -> 230 (hit 130) -> 300 (hit 200) -> 360 (hit 260); 400 opens
    assert out["time"].tolist() == [0.0, 400.0]
    assert out["charge"].tolist() == [3.0, 32.0]
    assert out["hit_lost"].tolist() == [False, False, True, True, True, False]


def test_zero_dead_time_gives_back_to_back_windows():
    for par in (False, True):
        out = _one_channel(R.ReadoutConfig(window=120.0, dead_time=0.0, threshold=0.0, paralysable=par))
        assert out["time"].tolist() == [0.0, 130.0, 260.0, 400.0]
        assert out["charge"].tolist() == [3.0, 12.0, 16.0, 32.0]
        assert not out["hit_lost"].any()


@pytest.mark.parametrize("paralysable", [False, True])
def test_hits_exactly_on_the_window_and_dead_time_edges(paralysable):
    cfg = R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0, paralysable=paralysable)
    times = np.array([0.0, 119.0, 120.0, 220.0])             # merged; at t0+W: lost; at t0+W+D: opens
    outs = [R.readout(np.zeros(4, np.int64), times, np.ones(4), cfg)]
    try:
        from scintfibrefastsim.backends import readout_jax as RJ
        outs.append(RJ.compact(RJ.readout(np.zeros(4, np.int64), times, np.ones(4), cfg)))
    except ImportError:
        pass
    for out in outs:
        assert out["time"].tolist() == [0.0, 220.0] and out["n_hits"].tolist() == [2, 1]
        assert out["hit_lost"].tolist() == [False, False, True, False]
    zero = R.readout(np.zeros(3, np.int64), [5.0, 5.0, 5.0], np.ones(3), R.ReadoutConfig(0.0, 0.0, 0.0))
    assert zero["n_hits"].tolist() == [1, 1, 1]               # window 0: equal times are separate records


def test_threshold_and_zero_suppression():
    cfg = R.ReadoutConfig(window=60.0, dead_time=0.0, threshold=10.0)
    out = _one_channel(cfg)                                   # records 0+50 (3), 130 (4), 200 (8), 260 (16), 400 (32)
    assert out["time"].tolist() == [260.0, 400.0] and out["above"].all()
    assert out["hit_record"].tolist() == [-1, -1, -1, -1, 0, 1] and not out["hit_lost"].any()
    full = _one_channel(R.ReadoutConfig(window=60.0, dead_time=0.0, threshold=10.0, zero_suppress=False))
    assert full["charge"].tolist() == [3.0, 4.0, 8.0, 16.0, 32.0]
    assert full["above"].tolist() == [False, False, False, True, True]
    assert full["hit_record"].tolist() == [0, 0, 1, 2, 3, 4]


def test_channels_are_independent_and_input_order_is_kept():
    rng = np.random.default_rng(3)
    chan = np.r_[np.zeros(6, np.int64), np.ones(6, np.int64)]
    time = np.r_[TIMES, TIMES + 5.0]
    perm = rng.permutation(12)
    cfg = R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0)
    out = R.readout(chan[perm], time[perm], np.r_[CHARGE, CHARGE][perm], cfg)
    assert out["chan"].tolist() == [0, 0, 1, 1] and out["time"].tolist() == [0.0, 260.0, 5.0, 265.0]
    rec = out["hit_record"]
    for h in range(12):
        if rec[h] >= 0:
            assert out["chan"][rec[h]] == chan[perm][h] and out["time"][rec[h]] <= time[perm][h]


def test_config_is_validated():
    with pytest.raises(ValueError):
        R.ReadoutConfig(window=-1.0, dead_time=0.0, threshold=0.0)
    with pytest.raises(ValueError):
        R.ReadoutConfig(window=1.0, dead_time=0.0, threshold=float("nan"))
    with pytest.raises(ValueError):
        R.readout([0], [0.0], [1.0], R.ReadoutConfig(1.0, 0.0, 0.0), dtype="float16")


def _random_hits(rng, n=20000, nchan=64, span=2e5):
    chan = rng.integers(0, nchan, n)
    time = np.round(rng.uniform(0, span, n), 1)                 # ties included
    charge = rng.poisson(3.0, n).astype(float) + rng.uniform(0, 1, n)
    return chan, time, charge


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("paralysable", [False, True])
@pytest.mark.parametrize("zero_suppress", [False, True])
def test_jax_twin_matches_numpy(dtype, paralysable, zero_suppress):
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import readout_jax as RJ
    chan, time, charge = _random_hits(np.random.default_rng(11))
    cfg = R.ReadoutConfig(window=120.0, dead_time=300.0, threshold=6.0, paralysable=paralysable,
                          zero_suppress=zero_suppress)
    ref = R.readout(chan, time, charge, cfg, dtype=dtype)
    got = RJ.compact(RJ.readout(chan, time, charge, cfg, dtype=dtype))
    for k in ("chan", "n_hits", "above", "hit_record", "hit_lost"):
        assert np.array_equal(got[k], ref[k]), k
    assert got["time"].dtype == np.dtype(dtype) and np.array_equal(got["time"], ref["time"])
    assert np.allclose(got["charge"], ref["charge"], rtol=RTOL[dtype], atol=0)
    assert 0 < ref["hit_lost"].mean() < 1 and len(ref["chan"]) > 100


def test_jax_twin_empty_input():
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import readout_jax as RJ
    out = RJ.compact(RJ.readout([], [], [], R.ReadoutConfig(1.0, 0.0, 0.0)))
    assert all(len(v) == 0 for v in out.values())


def _poisson_trains(rng, rate, n_chan, hits_per_chan):
    """Poisson hit trains on n_chan channels, each over [0, T) with T = hits_per_chan / rate."""
    T = hits_per_chan / rate
    n = rng.poisson(hits_per_chan, n_chan)
    chan = np.repeat(np.arange(n_chan), n)
    time = rng.uniform(0, T, n.sum())
    return chan, time, np.ones(len(chan)), T


def _per_channel(values, chan, n_chan):
    return np.bincount(chan, weights=values, minlength=n_chan)


@pytest.mark.parametrize("paralysable", [False, True])
@pytest.mark.parametrize("arm", ["numpy", "float64", "float32"])
def test_dead_time_losses_match_the_analytic_rates(paralysable, arm):
    """1e6 hits on 100 channels: records and lost hits within 3 sigma of the renewal formulas (expected_rates);
    sigma from the spread over channels."""
    n_chan, per = 100, 10_000
    rate = 1.0 / 200.0
    cfg = R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0, paralysable=paralysable)
    chan, time, charge, T = _poisson_trains(np.random.default_rng(5 + paralysable), rate, n_chan, per)
    assert len(chan) > 990_000
    if arm == "numpy":
        out = R.readout(chan, time, charge, cfg)
    else:
        pytest.importorskip("jax")
        from scintfibrefastsim.backends import readout_jax as RJ
        out = RJ.compact(RJ.readout(chan, time, charge, cfg, dtype=arm))
    m, merged, lost = R.expected_rates(rate, cfg)
    recs = np.bincount(out["chan"], minlength=n_chan).astype(float)
    exp_recs = m * T
    assert abs(recs.sum() - n_chan * exp_recs) <= 3 * recs.std(ddof=1) * math.sqrt(n_chan)
    lost_c = _per_channel(out["hit_lost"].astype(float), chan, n_chan)
    hits_c = np.bincount(chan, minlength=n_chan)
    frac = lost_c.sum() / hits_c.sum()
    resid = lost_c - lost * hits_c
    assert abs(frac - lost) * hits_c.sum() <= 3 * resid.std(ddof=1) * math.sqrt(n_chan)
    merged_c = hits_c - lost_c - recs
    assert abs(merged_c.sum() / hits_c.sum() - merged) < 0.01


def test_expected_rates_limits():
    r = 1.0 / 300.0
    for par in (False, True):
        m, merged, lost = R.expected_rates(r, R.ReadoutConfig(window=0.0, dead_time=0.0, threshold=0.0,
                                                             paralysable=par))
        assert math.isclose(m, r) and merged == 0 and lost == 0
    m, _, lost = R.expected_rates(r, R.ReadoutConfig(window=0.0, dead_time=500.0, threshold=0.0, paralysable=True))
    assert math.isclose(m, r * math.exp(-r * 500.0))               # classic paralysable counter
    m, _, _ = R.expected_rates(r, R.ReadoutConfig(window=0.0, dead_time=500.0, threshold=0.0))
    assert math.isclose(m, r / (1 + r * 500.0))                     # classic non-paralysable counter


def test_threshold_probability_is_the_poisson_tail():
    mu = np.array([0.0, 0.5, 2.0, 3.5, 8.0])
    for thr in (0.0, 1.0, 2.5, 3.0, 7.0):
        k = math.ceil(thr)
        exact = [1.0 - sum(math.exp(-m) * m ** j / math.factorial(j) for j in range(k)) for m in mu]
        assert np.allclose(R.threshold_probability(mu, thr), exact, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dtype", DTYPES)
def test_poisson_thresholds_through_the_readout(dtype):
    """Isolated hits with Poisson(mu) PE: the fraction of records above threshold within 3 sigma of
    threshold_probability, for the NumPy reference and the JAX twin."""
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import readout_jax as RJ
    rng = np.random.default_rng(17)
    n, thr = 100_000, 3.0
    cfg = R.ReadoutConfig(window=10.0, dead_time=0.0, threshold=thr, zero_suppress=False)
    for mu in (0.5, 2.0, 3.5, 8.0):
        pe = rng.poisson(mu, n).astype(float)
        chan, time = np.zeros(n, np.int64), np.arange(n) * 100.0      # one hit per window
        p = float(R.threshold_probability(mu, thr))
        sig = math.sqrt(p * (1 - p) / n)
        for out in (R.readout(chan, time, pe, cfg, dtype=dtype),
                    RJ.compact(RJ.readout(chan, time, pe, cfg, dtype=dtype))):
            assert len(out["above"]) == n
            assert abs(out["above"].mean() - p) <= 3 * sig + 1e-12


@pytest.mark.parametrize("dtype", DTYPES)
def test_expected_forms_numpy_vs_jax(dtype):
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import readout_jax as RJ
    mu = np.linspace(0.01, 30.0, 301)
    rate = np.linspace(1e-5, 0.05, 301)
    for thr in (1.0, 3.0, 7.5):
        ref = R.threshold_probability(mu, thr)
        got = np.asarray(RJ.threshold_probability(jnp.asarray(mu, dtype), thr), float)
        # a probability: the difference relative to 1 (1 - CDF cancels where the tail is small)
        assert np.abs(got - ref).max() <= RTOL[dtype]
    for par in (False, True):
        cfg = R.ReadoutConfig(window=120.0, dead_time=100.0, threshold=0.0, paralysable=par)
        ref = R.expected_rates(rate, cfg)
        got = RJ.expected_rates(jnp.asarray(rate, dtype), cfg)
        for a, b in zip(got, ref):
            assert np.asarray(a).dtype == np.dtype(dtype)
            assert np.allclose(np.asarray(a, float), b, rtol=RTOL[dtype], atol=0)
