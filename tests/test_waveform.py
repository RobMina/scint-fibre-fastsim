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
    assert len(a["volt"]) == len(quiet["volt"]) and np.array_equal(a["start"], quiet["start"])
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


# ---------------------------------------------------------------------------------------------------------------------
# options: template stretched about its peak, lead periods, window prefilter, end cap, lock-step template index

def _lobed_template(precision=0.5, end_time=400.0):
    """A public toy single-PE pulse with a long shallow undershoot, stretched 0.983 about its peak and scaled 1.139."""
    t = np.arange(0.0, 420.5, 0.5)
    v = 0.06 * (t / 8.0) * np.exp(1.0 - t / 8.0) - 0.002 * (1.0 - np.exp(-t / 30.0)) * np.exp(-t / 300.0)
    return WF.resample_template_about_peak(t, v, precision, 0.983, 1.139, end_time)


def _options_cfg(**kw):
    base = dict(single_pe_max_time=400.0, min_voltage=0.15, lead_periods=3, window_prefilter=True,
                end_cap_samples=16, template_lockstep=True)
    base.update(kw)
    return WF.FrontEndConfig(**base)


def _reference_digis(chan, time, charge, tdc0, cfg, tmpl, window, period=PERIOD, gap_periods=4):
    """Pure-Python transcription of the front end with every option on: per channel, per cluster, per charge."""
    import math
    tm = [float(x) for x in tmpl]
    S, vmax, zs = len(tm), max(tm), cfg.samples_zs
    step = round(period / cfg.single_pe_precision)
    lobe = WF.positive_lobe_end(tmpl, cfg.single_pe_precision)
    gap = cfg.single_pe_max_time + gap_periods * period
    out = []
    for c in np.unique(chan):
        sel = chan == c
        clusters = []
        for t, q in zip(time[sel].tolist(), charge[sel].tolist()):
            if not clusters or t - clusters[-1][-1][0] > gap:
                clusters.append([])
            clusters[-1].append((t, q))
        for cl in clusters:
            if len(cl) * vmax < cfg.min_voltage:
                continue
            most, f = 0, 0
            for last in range(len(cl)):
                while cl[last][0] - cl[f][0] > lobe:
                    f += 1
                most = max(most, last - f + 1)
            if most * vmax < cfg.min_voltage:
                continue
            t0 = float(tdc0[c])
            start = math.ceil((cl[0][0] - cfg.lead_periods * period - t0) / period) * period + t0
            end = cl[-1][0] + lobe + cfg.end_cap_samples * period
            maxn = math.floor((end - start) / period) + 1
            est = int((cl[-1][0] - cl[0][0] + cfg.single_pe_max_time) / period)
            wave = [0.0] * min(est, maxn)
            for t, q in cl:
                w = q / cfg.single_pe_reference_charge
                wi = max(math.ceil((t - start) / period), 0)
                si = round((wi * period + start - t) / cfg.single_pe_precision)
                while si < 0:
                    wi, si = wi + 1, si + step
                if si >= S:
                    continue
                lw = min(wi + (S - 1 - si) // step, maxn - 1)
                if lw >= len(wave):
                    wave += [0.0] * (lw + 1 - len(wave))
                while wi <= lw:
                    wave[wi] += tm[si] * w
                    wi, si = wi + 1, si + step
            i = 0
            while i < len(wave):
                if any(wave[j] > cfg.min_voltage for j in range(max(i, 2) - 2, min(i + 3, len(wave)))):
                    ds = start + i * period
                    if window[0] <= ds <= window[1]:
                        out.append((int(c), ds, [wave[i + k] if i + k < len(wave) else 0.0 for k in range(zs)]))
                        i += zs
                        continue
                i += 1
    return sorted(out, key=lambda d: (d[0], d[1]))


def _option_charges(cfg, seed=7, nchan=40):
    """Pulses of many charges (some channels with a second pulse inside the gap) and sparse single charges."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(nchan):
        if c % 4 == 3:                                   # sparse charges: never 8 inside one lobe
            t = np.sort(200.0 + 60.0 * np.arange(rng.integers(5, 12)) + rng.uniform(0, 5))
        else:
            n = rng.integers(3, 60)
            t = np.sort(300.0 + rng.exponential(12.0, n) + (180.0 if c % 5 == 0 else 0.0) * (np.arange(n) > n // 2))
        rows.append((np.full(len(t), c), t, rng.uniform(0.6, 1.0, len(t)) * cfg.single_pe_reference_charge))
    chan, t, q = (np.concatenate([r[i] for r in rows]) for i in range(3))
    return chan, t, q, rng.random(nchan) * PERIOD


def test_defaults_keep_the_original_front_end():
    cfg = WF.FrontEndConfig()
    assert (cfg.lead_periods, cfg.cluster_gap, cfg.window_prefilter, cfg.end_cap_samples, cfg.template_lockstep) == \
        (1, None, False, None, False)
    assert WF.cluster_gap(cfg, PERIOD) == cfg.single_pe_max_time + 4 * PERIOD
    assert WF.cluster_gap(WF.FrontEndConfig(cluster_gap=77.0), PERIOD) == 77.0

    class Old:                                           # a config object without the option fields
        pass
    old = Old()
    for k in ("single_pe_precision", "single_pe_stretch", "single_pe_max_time", "single_pe_reference_charge",
              "min_voltage", "noise", "samples_zs", "adc_conversion", "pedestal", "min_adc", "max_adc"):
        setattr(old, k, getattr(cfg, k))
    tmpl = _template(cfg)
    chan, t, q, tdc0 = _charges(cfg)
    a = WF.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD)
    b = WF.synthesize(chan, t, q, tdc0, old, tmpl, period=PERIOD)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def _pre_options_digis(chan, time, charge, tdc0, cfg, tmpl, window, period=PERIOD, gap_periods=4):
    """Pure-Python transcription of the front end before the options (the default path): per channel, per cluster,
    per charge, the template index rounded at every sample; independent of cluster_layout and _synthesize."""
    import math
    tm = [float(x) for x in tmpl]
    S, vmax, zs = len(tm), max(tm), cfg.samples_zs
    gap = cfg.single_pe_max_time + gap_periods * period
    nreach = math.ceil(cfg.single_pe_max_time / period) + 2
    out = []
    for c in np.unique(chan):
        sel = chan == c
        clusters = []
        for t, q in zip(time[sel].tolist(), charge[sel].tolist()):
            if not clusters or t - clusters[-1][-1][0] > gap:
                clusters.append([])
            clusters[-1].append((t, q))
        for cl in clusters:
            if not len(cl) * vmax >= cfg.min_voltage:
                continue
            t0 = float(tdc0[c])
            start = math.ceil((cl[0][0] - period - t0) / period) * period + t0
            length = int(math.floor((cl[-1][0] - cl[0][0] + cfg.single_pe_max_time) / period))
            wave = {}
            for t, q in cl:
                w = q / cfg.single_pe_reference_charge
                j0 = max(math.ceil((t - start) / period), 0)
                for j in range(j0, j0 + nreach):
                    st = j * period + start - t
                    ti = round(st / cfg.single_pe_precision)
                    if st >= 0 and ti < S:
                        wave[j] = wave.get(j, 0.0) + tm[ti] * w
                        length = max(length, j + 1)
            wave = [wave.get(j, 0.0) for j in range(length)]
            i = 0
            while i < length:
                if any(wave[j] > cfg.min_voltage for j in range(max(i - 2, 0), min(i + 3, length))):
                    ds = start + i * period
                    if window[0] <= ds <= window[1]:
                        out.append((int(c), ds, [wave[i + k] if i + k < length else 0.0 for k in range(zs)]))
                        i += zs
                        continue
                i += 1
    return sorted(out, key=lambda d: (d[0], d[1]))


@pytest.mark.parametrize("backend", ("numpy", "jax_float64", "jax_float32"))
def test_defaults_match_the_pre_options_transcription(backend):
    """The default front end against the transcription of the code before the options, values inside the int16 range
    (where the ADC clamp order does not matter)."""
    cfg = WF.FrontEndConfig()
    tmpl = _template(cfg)
    chan, t, q, tdc0 = _charges(cfg)
    window = (0.0, 1e5)
    ref = _pre_options_digis(chan, t, q, tdc0, cfg, tmpl, window)
    rv = np.array([d[2] for d in ref])
    assert len(ref) > 20 and np.max(np.abs(rv * cfg.adc_conversion + cfg.pedestal)) < 30000
    if backend == "numpy":
        got = WF.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, window=window)
    else:
        pytest.importorskip("jax")
        from scintfibrefastsim.backends import waveform_jax as WJ
        got = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, window=window, dtype=backend[4:])
    assert got["chan"].tolist() == [d[0] for d in ref]
    assert np.allclose(got["start"], [d[1] for d in ref], rtol=0, atol=1e-9 if backend != "jax_float32" else 1e-3)
    if backend == "numpy":
        assert got["start"].tolist() == [d[1] for d in ref]
        assert np.array_equal(got["volt"], rv)                              # same sums, same order
        assert np.array_equal(got["adc"], WF.adc_counts(rv, cfg))
    elif backend == "jax_float64":
        assert np.max(np.abs(got["volt"] - rv)) < 1e-12 and np.array_equal(got["adc"], WF.adc_counts(rv, cfg))
    else:
        assert got["volt"].dtype == np.float32
        d = np.abs(got["volt"] - rv)
        assert np.max(d) < 0.01 and np.mean(d > 1e-5) < 0.02 and np.mean(got["adc"] == WF.adc_counts(rv, cfg)) > 0.98


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_jax_adc_saturates_and_lockstep_checks_the_period(dtype):
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import waveform_jax as WJ
    cfg = WF.FrontEndConfig(min_voltage=0.0)
    tmpl = _template(cfg)
    n = 400                                              # 400 coincident charges: ~24 V, far above max_adc
    chan, t = np.zeros(n, np.int64), np.full(n, 300.0)
    q = np.full(n, cfg.single_pe_reference_charge)
    a = WF.synthesize(chan, t, q, np.zeros(1), cfg, tmpl, period=PERIOD)
    b = WJ.synthesize(chan, t, q, np.zeros(1), cfg, tmpl, period=PERIOD, dtype=dtype)
    assert a["adc"].max() == b["adc"].max() == cfg.max_adc and np.array_equal(a["adc"], b["adc"])
    bad = WF.FrontEndConfig(single_pe_precision=0.3, template_lockstep=True)
    with pytest.raises(ValueError, match="multiple"):
        WJ.synthesize(chan, t, q, np.zeros(1), bad, tmpl, period=PERIOD, dtype=dtype)


def test_resample_about_peak_by_hand():
    out = WF.resample_template_about_peak([0.0, 10.0, 20.0], [0.0, 1.0, 0.0], 1.0, 0.5, 2.0, 30.0)
    # stretched points 5, 10, 15 (peak fixed at 10), values 0, 2, 0; zero before 5; stops at the last point
    ref = [0.0] * 5 + [0.0, 0.4, 0.8, 1.2, 1.6] + [2.0, 1.6, 1.2, 0.8, 0.4]
    assert np.allclose(out, ref) and len(out) == 15
    same = WF.resample_template_about_peak([0.0, 10.0], [0.0, 1.0], 0.5, 1.0, 1.0, 100.0)
    assert np.allclose(same, np.arange(20) * 0.05) and len(same) == 20     # no point at t = 10 itself


def test_positive_lobe_end_excludes_the_last_sample():
    assert WF.positive_lobe_end(np.array([0.0, 1.0, 2.0, -1.0, -2.0, 1.0]), 0.5) == 1.5
    assert WF.positive_lobe_end(np.array([0.0, 1.0, -1.0, 1.0, 0.0]), 0.5) == 2.0
    with pytest.raises(ValueError):
        WF.positive_lobe_end(np.array([0.0, 1.0]), 0.5)


def test_max_charges_within_matches_a_sliding_window():
    rng = np.random.default_rng(11)
    for _ in range(20):
        sizes = rng.integers(1, 40, 6)
        cid = np.repeat(np.arange(len(sizes)), sizes)
        t = np.concatenate([np.sort(rng.exponential(30.0, s).round(1)) for s in sizes])   # ties included
        got = WF.max_charges_within(t, cid, 25.0)
        for c in range(len(sizes)):
            tc = t[cid == c]
            most, f = 0, 0
            for last in range(len(tc)):
                while tc[last] - tc[f] > 25.0:
                    f += 1
                most = max(most, last - f + 1)
            assert got[c] == most


def test_lead_periods_move_the_waveform_start():
    cfg = _options_cfg(window_prefilter=False, end_cap_samples=None, template_lockstep=False)
    tmpl = _lobed_template()
    lay = WF.cluster_layout(np.array([0]), np.array([300.3]), np.array([2.0]), cfg, tmpl, period=PERIOD)
    assert lay["t_start"][0] == np.ceil((300.3 - 3 * PERIOD - 2.0) / PERIOD) * PERIOD + 2.0


def test_prefilter_drops_sparse_clusters_only():
    tmpl = _lobed_template()
    on, off = _options_cfg(), _options_cfg(window_prefilter=False)
    chan, t, q, tdc0 = _option_charges(on)
    a = WF.cluster_layout(chan, t, tdc0, on, tmpl, period=PERIOD)
    b = WF.cluster_layout(chan, t, tdc0, off, tmpl, period=PERIOD)
    assert np.all(a["keep"] <= b["keep"]) and (b["keep"] & ~a["keep"]).any()
    sparse = np.isin(a["chan"], np.arange(3, 40, 4))
    assert not a["keep"][sparse].any()


def test_end_cap_bounds_the_waveform():
    tmpl = _lobed_template()
    cfg = _options_cfg()
    chan, t, q, tdc0 = _option_charges(cfg)
    lay = WF.cluster_layout(chan, t, tdc0, cfg, tmpl, period=PERIOD)
    lobe = WF.positive_lobe_end(tmpl, cfg.single_pe_precision)
    end = t[lay["last"]] + lobe + 16 * PERIOD
    assert np.array_equal(lay["maxn"], np.floor((end - lay["t_start"]) / PERIOD).astype(np.int64) + 1)
    assert np.all(lay["est"] <= lay["maxn"]) and np.all(lay["need"] <= lay["maxn"])
    unc = WF.cluster_layout(chan, t, tdc0, _options_cfg(end_cap_samples=None), tmpl, period=PERIOD)
    assert np.all(unc["maxn"] == WF.NO_CAP) and np.all(unc["need"] >= lay["need"])


def test_options_match_the_transcription():
    tmpl = _lobed_template()
    cfg = _options_cfg()
    chan, t, q, tdc0 = _option_charges(cfg)
    window = (250.0, 700.0)
    got = WF.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, window=window)
    ref = _reference_digis(chan, t, q, tdc0, cfg, tmpl, window)
    assert len(ref) > 10 and len(got["chan"]) == len(ref)
    assert got["chan"].tolist() == [d[0] for d in ref] and got["start"].tolist() == [d[1] for d in ref]
    assert np.array_equal(got["volt"], np.array([d[2] for d in ref]))        # same sums, same order
    assert np.array_equal(got["adc"], WF.adc_counts(np.array([d[2] for d in ref]), cfg))


def test_adc_clamps_before_narrowing():
    cfg = WF.FrontEndConfig()
    v = np.array([-1.0, 0.0, 0.5, 20.0, 1e3])
    assert WF.adc_counts(v, cfg).tolist() == [0, 100, 1250, 4095, 4095]


@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_jax_twin_matches_numpy_with_options(dtype):
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import waveform_jax as WJ
    tmpl = _lobed_template()
    for cfg in (_options_cfg(), _options_cfg(template_lockstep=False), _options_cfg(end_cap_samples=None)):
        chan, t, q, tdc0 = _option_charges(cfg)
        a = WF.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD)
        b = WJ.synthesize(chan, t, q, tdc0, cfg, tmpl, period=PERIOD, dtype=dtype)
        assert len(a["chan"]) == len(b["chan"]) > 0
        assert np.array_equal(a["chan"], b["chan"]) and np.array_equal(a["starttdc"], b["starttdc"])
        if dtype == "float64":
            assert np.array_equal(a["adc"], b["adc"])
            assert np.max(np.abs(a["volt"] - b["volt"])) < 1e-12
        else:
            d = np.abs(a["volt"] - b["volt"])
            assert np.max(d) < 0.01 and np.mean(d > 1e-5) < 0.02
            assert np.mean(a["adc"] == b["adc"]) > 0.98
