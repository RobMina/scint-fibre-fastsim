"""Clocked SiPM front end: NumPy reference, and the JAX twin against it in float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.backends import waveform as WF

PERIOD = 12.5


def _template(cfg):
    t = np.linspace(0.0, 110.0, 221)
    v = 0.06 * (t / 8.0) * np.exp(1.0 - t / 8.0)                     # a public toy single-PE pulse, 60 mV peak
    return WF.resample_template(t / cfg.single_pe_stretch, v, cfg.single_pe_precision, cfg.single_pe_stretch,
                                cfg.single_pe_max_time)


def _charges(cfg, seed=4, nchan=60):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(nchan):
        n = rng.integers(1, 60)
        t = np.sort(300.0 + rng.exponential(10.0, n) + (500.0 if c % 5 == 0 else 0.0) * (np.arange(n) > n // 2))
        rows.append((np.full(n, c), t, rng.uniform(0.8, 1.2, n) * cfg.single_pe_reference_charge))
    chan, t, q = (np.concatenate([r[i] for r in rows]) for i in range(3))
    return chan, t, q, rng.random(nchan) * PERIOD


def test_resample_template_is_linear_interpolation():
    out = WF.resample_template(np.array([0.0, 10.0]), np.array([0.0, 1.0]), 0.5, 1.0, 100.0)
    assert np.allclose(out, np.arange(len(out)) * 0.05) and len(out) == 21


def test_clusters_split_on_gaps_and_channels():
    cfg = WF.FrontEndConfig()
    gap = cfg.single_pe_max_time + 4 * PERIOD
    chan = np.array([0, 0, 0, 1, 1])
    time = np.array([0.0, 10.0, 10.0 + gap + 1, 0.0, 5.0])
    assert WF.charge_clusters(chan, time, cfg, period=PERIOD).tolist() == [0, 0, 1, 2, 2]


def test_single_charge_digi_has_the_template_peak():
    cfg = WF.FrontEndConfig()
    tmpl = _template(cfg)
    out = WF.synthesize(np.array([0]), np.array([100.0]), np.array([cfg.single_pe_reference_charge]),
                        np.array([0.0]), cfg, tmpl, period=PERIOD)
    assert len(out["chan"]) == 1 and out["volt"].shape == (1, cfg.samples_zs)
    assert 0.8 * tmpl.max() < out["volt"].max() <= tmpl.max()
    assert out["starttdc"][0] == round((out["start"][0] - out["tdc0"][0]) / PERIOD)
    assert np.all((out["adc"] >= cfg.min_adc) & (out["adc"] <= cfg.max_adc))


def test_below_threshold_cluster_is_skipped():
    cfg = WF.FrontEndConfig(min_voltage=1.0)
    out = WF.synthesize(np.array([0]), np.array([100.0]), np.array([cfg.single_pe_reference_charge]),
                        np.array([0.0]), cfg, _template(cfg), period=PERIOD)
    assert len(out["chan"]) == 0 and not out["cluster_keep"][0]


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_jax_twin_matches_numpy(dtype):
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import waveform_jax as WJ
    cfg = WF.FrontEndConfig()
    tmpl = _template(cfg)
    chan, t, q, tdc0 = _charges(cfg)
    a = WF.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD)
    b = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, dtype=dtype)
    assert len(a["chan"]) == len(b["chan"]) > 0
    assert np.array_equal(a["chan"], b["chan"]) and np.array_equal(a["starttdc"], b["starttdc"])
    if dtype == "float64":
        assert np.array_equal(a["adc"], b["adc"])
        assert np.max(np.abs(a["volt"] - b["volt"])) < 1e-12
    else:
        assert b["volt"].dtype == np.float32
        d = np.abs(a["volt"] - b["volt"])                         # float32 times can move a template index by one
        assert np.max(d) < 0.01 and np.mean(d > 1e-5) < 0.01
        assert np.mean(a["adc"] == b["adc"]) > 0.99


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_noise_is_keyed_and_bounded(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import waveform_jax as WJ
    cfg = WF.FrontEndConfig()
    tmpl = _template(cfg)
    chan, t, q, tdc0 = _charges(cfg, 5, 20)
    quiet = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, dtype=dtype)
    a = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, rng_key=jax.random.PRNGKey(1), dtype=dtype)
    b = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, rng_key=jax.random.PRNGKey(1), dtype=dtype)
    assert np.array_equal(a["volt"], b["volt"])
    if len(a["volt"]) == len(quiet["volt"]) and np.array_equal(a["start"], quiet["start"]):
        d = a["volt"] - quiet["volt"]
        assert 0.5 * cfg.noise < d.std() < 2 * cfg.noise


def test_gather_tw_reproduces_pack():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import waveform_jax as WJ
    cfg = WF.FrontEndConfig()
    chan, t, q, tdc0 = _charges(cfg, 6, 30)
    pk = WJ.pack(chan, t, q, tdc0, cfg, _template(cfg), period=PERIOD)
    cid = WF.charge_clusters(chan, t, cfg, period=PERIOD)
    first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
    T, W = WJ.gather_tw(jnp.asarray(t), jnp.asarray(q / cfg.single_pe_reference_charge), jnp.asarray(first),
                        jnp.asarray(pk["n"]), Q=pk["T"].shape[1])
    assert np.array_equal(np.asarray(T), pk["T"]) and np.array_equal(np.asarray(W), pk["W"])
