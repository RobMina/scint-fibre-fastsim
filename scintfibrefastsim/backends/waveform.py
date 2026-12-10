"""Clocked SiPM front end (NumPy reference): waveforms from photosensor charges with a single-PE template, Gaussian
noise, zero suppression and ADC conversion. The JAX twin is ``waveform_jax``.

Per channel:

1. charges (time, charge) are split into clusters wherever consecutive charges are more than
   ``template_max_time + gap_periods * period`` apart; a cluster is skipped if
   ``n_charges * max(template) < min_voltage``;
2. the cluster's waveform starts at the first clock tick (``tdc0 + k * period``) after the first charge less one
   period;
3. every charge adds ``charge / reference_charge * template(t_sample - t_charge)`` to the samples it reaches (the
   template sampled every ``single_pe_precision`` ns, nearest sample);
4. Gaussian electronic noise (``noise`` V) on every sample;
5. zero suppression: a ``samples_zs``-sample digi starts at sample i if any of samples i-2..i+2 exceeds
   ``min_voltage``, the start lies inside the digitisation window, and the scan resumes after the digi;
6. ``ADC = int16(V * adc_conversion + pedestal + 0.5)`` clipped to [``min_adc``, ``max_adc``];
   ``starttdc = lrint((start - tdc0) / period)``.

``tdc0`` (the clock phase) is per channel and an input. ``cfg`` is any object with the ``FrontEndConfig`` fields (the
template file and the clock are not among them: the template is an array argument, ``period`` and ``gap_periods``
are keywords). All loops run over the short sample axis or the template, never over charges.

Ported from the public Mu2e/Offline ``CRVResponse`` ``CrvWaveformsGenerator`` (zero-suppressed path) +
``MakeCrvWaveforms`` + ``CrvDigitizer`` / ``MakeCrvDigis`` (see NOTICE).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrontEndConfig:
    """Template sampling and stretch, template length [ns], reference charge of the template [C], zero-suppression
    threshold [V], noise [V], digi length [samples], ADC conversion [counts/V], pedestal and ADC range. Defaults:
    the Mu2e CRV values (Offline ``CRVResponse/fcl/prolog_v12.fcl``)."""
    single_pe_precision: float = 0.5
    single_pe_stretch: float = 1.047
    single_pe_max_time: float = 100.0
    single_pe_reference_charge: float = 2.652e-13
    min_voltage: float = 0.0275
    noise: float = 4.0e-4
    samples_zs: int = 12
    adc_conversion: float = 2300.0
    pedestal: int = 100
    min_adc: int = 0
    max_adc: int = 4095


def resample_template(t, v, precision, stretch, max_time):
    """A single-PE template given at times ``t`` (stretched by ``stretch``) resampled every ``precision`` ns up to
    ``max_time`` by linear interpolation (Offline MakeCrvWaveforms::LoadSinglePEWaveform)."""
    t, v = np.asarray(t, float) * stretch, np.asarray(v, float)
    out = [v[0]]
    idx = 1
    for i in range(1, len(t)):
        tt = idx * precision
        while t[i] >= tt and idx * precision < max_time:
            frac = (tt - t[i - 1]) / (t[i] - t[i - 1])
            out.append((v[i] - v[i - 1]) * frac + v[i - 1])
            idx += 1
            tt = idx * precision
        if idx * precision >= max_time:
            break
    return np.asarray(out)


def charge_clusters(chan, time, cfg, *, period, gap_periods=4):
    """Cluster id per charge (charges sorted by channel, then time)."""
    gap = cfg.single_pe_max_time + gap_periods * period
    new = np.ones(len(time), bool)
    if len(time) > 1:
        new[1:] = (chan[1:] != chan[:-1]) | (time[1:] - time[:-1] > gap)
    return np.cumsum(new) - 1


def synthesize(chan, time, charge, tdc0_of_chan, cfg, template, *, period, gap_periods=4, window=(0.0, 1e5),
               rng=None, max_charges=2_000_000):
    """Zero-suppressed digis from SiPM charges, in batches of whole charge clusters (memory ~ 10 x charges per batch).

    chan [Q] channel id per charge (any int label, charges grouped by chan and time-ordered within it), time [Q] ns,
    charge [Q] C, tdc0_of_chan: callable or array mapping chan -> clock phase [ns]; template: resampled single-PE
    template (``resample_template``). rng None = no noise.
    Returns dict: per-digi 'chan', 'start' (ns), 'tdc0', 'starttdc', 'volt' [D, zs], 'adc' [D, zs]; and per-cluster
    'cluster_*'.
    """
    kw = dict(period=period, gap_periods=gap_periods)
    cid = charge_clusters(chan, time, cfg, **kw)
    if len(cid) <= max_charges:
        return _synthesize(chan, time, charge, tdc0_of_chan, cfg, template, window, rng, **kw)
    starts = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
    cuts = [0]
    for s in starts[np.searchsorted(starts, np.arange(max_charges, len(cid), max_charges))]:
        if s > cuts[-1]:
            cuts.append(int(s))
    cuts.append(len(cid))
    parts = [_synthesize(chan[a:b], time[a:b], charge[a:b], tdc0_of_chan, cfg, template, window, rng, **kw)
             for a, b in zip(cuts[:-1], cuts[1:])]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _synthesize(chan, time, charge, tdc0_of_chan, cfg, tmpl, window, rng, *, period, gap_periods):
    """One batch of synthesize."""
    PERIOD = period
    vmax = tmpl.max()
    cid = charge_clusters(chan, time, cfg, period=period, gap_periods=gap_periods)
    C = int(cid[-1]) + 1 if len(cid) else 0
    first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]]) if C else np.zeros(0, np.int64)
    last = np.r_[first[1:] - 1, len(cid) - 1] if C else np.zeros(0, np.int64)
    nq = np.bincount(cid, minlength=C)
    keep = nq * vmax >= cfg.min_voltage
    cchan = chan[first]
    tdc0 = tdc0_of_chan(cchan) if callable(tdc0_of_chan) else np.asarray(tdc0_of_chan)[cchan]
    t_first = time[first] - PERIOD
    t_start = np.ceil((t_first - tdc0) / PERIOD) * PERIOD + tdc0
    est = np.floor((time[last] - time[first] + cfg.single_pe_max_time) / PERIOD).astype(np.int64)
    # every charge reaches at most ceil(max_time / period) + 1 samples
    nreach = int(np.ceil(cfg.single_pe_max_time / PERIOD)) + 2
    q_ts = t_start[cid]
    j0 = np.maximum(np.ceil((time - q_ts) / PERIOD), 0).astype(np.int64)
    J = j0[:, None] + np.arange(nreach)[None, :]
    st = J * PERIOD + q_ts[:, None] - time[:, None]
    ti = np.rint(st / cfg.single_pe_precision).astype(np.int64)
    ok = (st >= 0) & (ti < len(tmpl)) & keep[cid][:, None]
    used_len = np.zeros(C, np.int64)
    if ok.any():
        np.maximum.at(used_len, np.repeat(cid, nreach)[ok.ravel()], J.ravel()[ok.ravel()] + 1)
    length = np.maximum(est, used_len)
    L = int(length.max()) + cfg.samples_zs if C else 0
    wave = np.zeros((C, L))
    vals = tmpl[np.clip(ti, 0, len(tmpl) - 1)] * (charge / cfg.single_pe_reference_charge)[:, None]
    np.add.at(wave, (np.repeat(cid, nreach)[ok.ravel()], J.ravel()[ok.ravel()]), vals.ravel()[ok.ravel()])
    valid = np.arange(L)[None, :] < length[:, None]
    if rng is not None:
        wave += rng.normal(0.0, cfg.noise, size=wave.shape) * valid
    # zero suppression scan over the sample axis
    above = (wave > cfg.min_voltage) & valid
    win = np.zeros_like(above)
    for d in range(-2, 3):
        sh = np.roll(above, -d, axis=1)
        if d > 0:
            sh[:, L - d:] = False
        elif d < 0:
            sh[:, :-d] = False
        win |= sh
    win &= valid & keep[:, None]
    next_i = np.zeros(C, np.int64)
    starts_r, starts_i = [], []
    for i in range(L):
        cand = win[:, i] & (next_i <= i)
        if not cand.any():
            continue
        tstart = t_start + i * PERIOD
        inwin = cand & (tstart >= window[0]) & (tstart <= window[1])
        r = np.flatnonzero(inwin)
        starts_r.append(r)
        starts_i.append(np.full(len(r), i))
        next_i[r] = i + cfg.samples_zs
    if starts_r:
        r = np.concatenate(starts_r)
        i0 = np.concatenate(starts_i)
    else:
        r = i0 = np.zeros(0, np.int64)
    cols = i0[:, None] + np.arange(cfg.samples_zs)[None, :]
    volt = np.where(cols < length[r, None], wave[r[:, None], np.minimum(cols, L - 1)], 0.0)
    start = t_start[r] + i0 * PERIOD
    adc = np.clip((volt * cfg.adc_conversion + cfg.pedestal + 0.5).astype(np.int16), cfg.min_adc, cfg.max_adc)
    order = np.lexsort((start, cchan[r]))
    return {"chan": cchan[r][order], "start": start[order], "tdc0": tdc0[r][order],
            "starttdc": np.rint((start - tdc0[r]) / PERIOD).astype(np.int64)[order],
            "volt": volt[order], "adc": adc[order], "cluster_chan": cchan, "cluster_tstart": t_start,
            "cluster_keep": keep}
