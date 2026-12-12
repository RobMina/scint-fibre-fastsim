"""Data-driven noise-pulse model (backends.noise)."""
from __future__ import annotations

import numpy as np

from scintfibrefastsim.backends import noise as N


def _pulses(rng, n_events=4000, nchan_per_bar=4):
    rows = []
    for e in range(n_events):
        b = rng.integers(0, 100)
        rows += [(e, b * nchan_per_bar, 500.0, 30.0), (e, b * nchan_per_bar + 2, 503.0, 28.0)]       # signal pair
        for _ in range(rng.poisson(1.5)):                                                            # lone pulses
            rows.append((e, nchan_per_bar * rng.integers(100, 110) + 1, rng.uniform(0, 1e5), 6.0))
    a = np.array(rows)
    a = a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]
    return {"ev": a[:, 0].astype(np.int64), "chan": a[:, 1].astype(np.int64), "time": a[:, 2], "pe": a[:, 3],
            "beta": np.full(len(a), 14.0), "failed": np.zeros(len(a), bool), "wf": np.arange(len(a))}


def test_partner_flag_and_noise_waveforms():
    P = _pulses(np.random.default_rng(5))
    wi, noise = N.noise_waveforms(P["ev"], P["chan"], P["time"], P["wf"])
    assert not noise[P["pe"] > 20].any() and noise[P["pe"] < 10].all()
    assert len(np.unique(wi)) == len(wi)                               # one pulse per waveform here


def test_partner_flag_window_and_groups():
    ev = np.zeros(4, np.int64)
    chan = np.array([0, 2, 8, 13])            # bars 0, 0, 2, 3
    time = np.array([0.0, 25.0, 100.0, 105.0])
    assert not N.partner_flag(ev, chan, time).any()                    # same bar but outside 20 ns; bars 2, 3 differ
    assert N.partner_flag(ev, chan, time, window=30.0)[:2].all()
    group, layer = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])      # bars 2 and 3: one sector, two layers
    assert N.partner_flag(ev, chan, time, group=group, other=layer).tolist() == [False, False, True, True]


def test_fit_sample_round_trip(tmp_path):
    rng = np.random.default_rng(5)
    P = _pulses(rng)
    m = N.NoiseModel.fit(P, 4000, 2304)
    s = m.sample(4000, rng)
    assert abs(len(s["ev"]) / 4000 - 1.5) < 0.1
    assert set(np.unique(s["chan"])) <= set(range(401, 440, 4))
    assert np.allclose(s["pe"], 6.0) and (s["seq"] == 0).all()
    m.save(tmp_path / "m.npz")
    m2 = N.NoiseModel.load(tmp_path / "m.npz")
    a, b = m.sample(100, np.random.default_rng(1)), m2.sample(100, np.random.default_rng(1))
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_subtract_rate_and_plain_poisson():
    rng = np.random.default_rng(3)
    P = _pulses(rng, 2000)
    m = N.NoiseModel.fit(P, 2000, 2304, subtract_rate=np.full(2304, 1e9))
    assert m.rate.sum() == 0.0
    m = N.NoiseModel.fit(P, 2000, 2304)
    s = m.sample(2000, rng, N.NoiseConfig(rate_scale=2.0, overdispersed=False))
    assert abs(len(s["ev"]) / 2000 - 3.0) < 0.2


def _old_key_flag(ev, chan, time, window, nchan_per_bar, group=None, other=None):
    """partner_flag with the (event, group) key of the original Mu2e module, ev_index * 100000 + group."""
    _, ei = np.unique(ev, return_inverse=True)
    bar = chan // nchan_per_bar
    g = bar if group is None else group[bar]
    key = ei * 100000 + g
    cval = chan if other is None else other[bar]
    o = np.lexsort((time, key))
    ks, ts, cs = key[o], time[o], cval[o]
    out = np.zeros(len(time), bool)
    for d in range(1, len(o)):
        lo = np.arange(len(o) - d)
        same = (ks[lo + d] == ks[lo]) & (ts[lo + d] - ts[lo] <= window)
        if not same.any():
            break
        m = same & (cs[lo + d] != cs[lo])
        out[o[lo[m]]] = True
        out[o[lo[m] + d]] = True
    return out


def test_partner_key_across_events_and_groups():
    # (event e, highest group) and (event e + 1, group 0) at the same time in different layers: no partner
    ev = np.array([3, 4], np.int64)
    chan = np.array([4 * 9, 0])                 # bars 9 and 0
    group = np.zeros(10, np.int64)
    group[9] = 7
    layer = np.arange(10) % 2
    time = np.array([100.0, 100.0])
    assert not N.partner_flag(ev, chan, time, group=group, other=layer).any()
    # many events and groups: the same flags as the original key (bit-identical for non-negative groups)
    rng = np.random.default_rng(11)
    n = 20000
    ev = np.sort(rng.integers(0, 3000, n))
    chan = rng.integers(0, 4 * 50, n)
    time = rng.uniform(0, 2000, n)
    group, layer = rng.integers(0, 8, 50), rng.integers(0, 4, 50)
    for kw in ({}, {"group": group, "other": layer}):
        assert np.array_equal(N.partner_flag(ev, chan, time, 20.0, 4, **kw), _old_key_flag(ev, chan, time, 20.0, 4, **kw))
    # negative group ids (e.g. -1 = unassigned) do not alias groups of the neighbouring event
    gneg = np.array([-1, 3])
    assert not N.partner_flag(np.array([0, 1]), np.array([4, 0]), np.array([5.0, 5.0]), group=gneg,
                              other=np.array([0, 1])).any()


def test_nchan_per_bar_is_used():
    rng = np.random.default_rng(7)
    P = _pulses(rng, 500)                       # signal pairs on channels 4b and 4b + 2
    wi, noise = N.noise_waveforms(P["ev"], P["chan"], P["time"], P["wf"], nchan_per_bar=4)
    assert not noise[P["pe"] > 20].any()        # 4 channels per bar: one bar, a pair
    wi, noise = N.noise_waveforms(P["ev"], P["chan"], P["time"], P["wf"], nchan_per_bar=2)
    assert noise[P["pe"] > 20].all()            # 2 channels per bar: bars 2b and 2b + 1, two lone pulses
    m4 = N.NoiseModel.fit(P, 500, 2304, nchan_per_bar=4)
    m2 = N.NoiseModel.fit(P, 500, 2304, nchan_per_bar=2)
    assert m2.rate.sum() > m4.rate.sum()        # fit forwards nchan_per_bar: the pairs become noise waveforms
