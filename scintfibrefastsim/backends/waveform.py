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
6. ``ADC = int16(clip(V * adc_conversion + pedestal + 0.5, min_adc, max_adc))`` (clamped before the narrowing);
   ``starttdc = lrint((start - tdc0) / period)``.

``tdc0`` (the clock phase) is per channel and an input. ``cfg`` is any object with the ``FrontEndConfig`` fields (the
template file and the clock are not among them: the template is an array argument, ``period`` and ``gap_periods``
are keywords). All loops run over the short sample axis or the template, never over charges.

Options (``FrontEndConfig``; each default keeps the rules above, and a ``cfg`` without the field uses the default):

- ``lead_periods``: the waveform starts at the first clock tick after the first charge less this many periods (rule 2);
- ``cluster_gap``: the charge-cluster gap in ns (default ``template_max_time + gap_periods * period``, rule 1);
- ``window_prefilter``: a cluster is also skipped when the largest number of its charges within any interval of the
  template's positive lobe (``positive_lobe_end``) times ``max(template)`` stays below ``min_voltage`` (an exact
  sliding-window count, ``max_charges_within``);
- ``end_cap_samples``: the waveform ends at ``end = last charge + positive_lobe_end(template) + end_cap_samples *
  period``: at most ``floor((end - start) / period) + 1`` samples, and no charge adds to a later sample (for a
  template with a long undershoot that cannot start a digi);
- ``template_lockstep``: the template index of a charge is rounded once, at its first sample, and then advances by
  ``period / single_pe_precision`` (an integer) per sample, instead of being rounded at every sample.

``resample_template_about_peak`` resamples a template stretched about its peak time (which stays fixed) and scaled
in height, on the grid 0, precision, ... up to an end time. ADC conversion clamps to [``min_adc``, ``max_adc``]
before narrowing to int16 (the same ADC for every value inside the int16 range).

Ported from the public Mu2e/Offline ``CRVResponse`` ``CrvWaveformsGenerator`` (zero-suppressed path) +
``MakeCrvWaveforms`` + ``CrvDigitizer`` / ``MakeCrvDigis`` (see NOTICE).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._defaults import warn_implicit_defaults

# Fields whose defaults are Mu2e CRV values (required from the next release); the options after them keep defaults.
MU2E_DEFAULT_FIELDS = ("single_pe_precision", "single_pe_stretch", "single_pe_max_time", "single_pe_reference_charge",
                       "min_voltage", "noise", "samples_zs", "adc_conversion", "pedestal", "min_adc", "max_adc")


@warn_implicit_defaults("scintfibrefastsim.presets.MU2E_CRV_FRONTEND", MU2E_DEFAULT_FIELDS)
@dataclass(frozen=True)
class FrontEndConfig:
    """Template sampling and stretch, template length [ns], reference charge of the template [C], zero-suppression
    threshold [V], noise [V], digi length [samples], ADC conversion [counts/V], pedestal and ADC range. Defaults:
    the Mu2e CRV values (Offline ``CRVResponse/fcl/prolog_v12.fcl``), deprecated: start from
    ``presets.MU2E_CRV_FRONTEND``. Then the options of the module docstring (``lead_periods`` ...
    ``template_lockstep``); their defaults keep the original front end and stay optional."""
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
    lead_periods: int = 1
    cluster_gap: float | None = None
    window_prefilter: bool = False
    end_cap_samples: int | None = None
    template_lockstep: bool = False


NO_CAP = np.int64(1) << 62     # sample count of an uncapped waveform (no end time)


def _opt(cfg, name):
    """``cfg``'s value of an option, or the ``FrontEndConfig`` default when ``cfg`` has no such field."""
    return getattr(cfg, name, getattr(FrontEndConfig, name))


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


def resample_template_about_peak(t, v, precision, stretch, scale, end_time):
    """A single-PE template given at times ``t`` stretched by ``stretch`` about the time of its maximum (the peak time
    stays where it is), its values scaled by ``scale``, and resampled by linear interpolation at 0, ``precision``, ...
    (an accumulated sum) while the time is not above ``end_time``. A sample before the first stretched point is 0;
    resampling stops at the last stretched point."""
    t, v = list(np.asarray(t, float)), list(np.asarray(v, float))
    if not t:
        raise ValueError("empty single-PE template")
    peak = t[int(np.argmax(v))]                       # the first maximum
    t = [peak - (peak - x) * stretch for x in t]
    v = [x * scale for x in v]
    out = []
    index = 1
    ct = 0.0
    while ct <= end_time:
        while index < len(t):
            t1, v1, t2, v2 = t[index - 1], v[index - 1], t[index], v[index]
            if ct < t1:                               # before the first point of a squeezed template
                out.append(0.0)
                break
            if t1 <= ct < t2:
                out.append((v2 - v1) * ((ct - t1) / (t2 - t1)) + v1)
                break
            index += 1
        ct += precision
    if not out or max(out) <= 0:
        raise ValueError("the resampled single-PE template has no positive value")
    return np.asarray(out)


def positive_lobe_end(template, precision):
    """Time [ns] at which a template's undershoot starts: (index of its last positive sample, the very last sample
    excluded, + 1) * precision."""
    tm = np.asarray(template)
    pos = np.flatnonzero(tm[:-1] > 0)
    if not len(pos):
        raise ValueError("cannot find the start of the template's undershoot")
    return (int(pos[-1]) + 1) * precision


def max_charges_within(time, cid, window):
    """Per cluster: the largest number of its charges inside any interval [t_f, t_l] with t_l - t_f <= window
    (charges time-ordered within a cluster, clusters contiguous). Exact: for every charge the first charge of its
    interval is found by a binary search on the same comparison (a sliding window over the cluster gives the same)."""
    time = np.asarray(time, float)
    cid = np.asarray(cid)
    n = len(time)
    if not n:
        return np.zeros(0, np.int64)
    C = int(cid[-1]) + 1
    first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
    lo = first[cid].astype(np.int64)
    hi = np.arange(n, dtype=np.int64)                 # the charge itself is always inside (window >= 0)
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) // 2
        inside = (time - time[mid]) <= window
        hi = np.where(act & inside, mid, hi)
        lo = np.where(act & ~inside, mid + 1, lo)
    out = np.zeros(C, np.int64)
    np.maximum.at(out, cid, np.arange(n) - lo + 1)
    return out


def cluster_gap(cfg, period, gap_periods=4):
    """The charge-cluster gap [ns]: ``cfg.cluster_gap``, else ``template_max_time + gap_periods * period``."""
    gap = _opt(cfg, "cluster_gap")
    return cfg.single_pe_max_time + gap_periods * period if gap is None else gap


def cluster_layout(chan, time, tdc0_of_chan, cfg, template, *, period, gap_periods=4):
    """Per-cluster quantities of the front end (host, NumPy): cluster id per charge 'cid'; per cluster its first and
    last charge, charge count 'n', 'keep' (the cluster can reach ``min_voltage``: count, and with
    ``window_prefilter`` the sliding-window count), channel 'chan', clock phase 'tdc0', waveform start 't_start',
    'maxn' (sample count of the end cap; ``NO_CAP`` without one), 'est' (the waveform's minimum length: the estimated
    samples, capped at 'maxn') and 'need' (samples a dense buffer needs to hold the waveform)."""
    cid = charge_clusters(chan, time, cfg, period=period, gap_periods=gap_periods)
    C = int(cid[-1]) + 1 if len(cid) else 0
    first = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]]) if C else np.zeros(0, np.int64)
    last = np.r_[first[1:] - 1, len(cid) - 1] if C else np.zeros(0, np.int64)
    nq = np.bincount(cid, minlength=C)
    tmpl = np.asarray(template)
    vmax = tmpl.max()
    keep = nq * vmax >= cfg.min_voltage
    lobe = None
    if _opt(cfg, "window_prefilter") or _opt(cfg, "end_cap_samples") is not None:
        lobe = positive_lobe_end(tmpl, cfg.single_pe_precision)
    if _opt(cfg, "window_prefilter") and C:
        keep &= max_charges_within(time, cid, lobe) * vmax >= cfg.min_voltage
    cchan = chan[first]
    tdc0 = tdc0_of_chan(cchan) if callable(tdc0_of_chan) else np.asarray(tdc0_of_chan)[cchan]
    t_first = time[first] - _opt(cfg, "lead_periods") * period
    t_start = np.ceil((t_first - tdc0) / period) * period + tdc0
    span = time[last] - time[first] if C else np.zeros(0)
    est = np.floor((span + cfg.single_pe_max_time) / period).astype(np.int64)
    need = (np.ceil(span + cfg.single_pe_max_time) / period).astype(np.int64) + 2 + cfg.samples_zs
    cap = _opt(cfg, "end_cap_samples")
    if cap is not None and C:
        end = time[last] + lobe + cap * period
        maxn = np.floor((end - t_start) / period).astype(np.int64) + 1
        est, need = np.minimum(est, maxn), np.minimum(need, maxn)
    else:
        maxn = np.full(C, NO_CAP, np.int64)
    return dict(cid=cid, first=first, last=last, n=nq, keep=keep, chan=cchan, tdc0=tdc0, t_start=t_start, est=est,
                maxn=maxn, need=need)


def lockstep_step(period, precision):
    """Template points per clock period in ``template_lockstep`` mode; ValueError unless the period is a multiple of
    the template precision."""
    step = int(np.rint(period / precision))
    if step < 1 or abs(step * precision - period) > 1e-6:
        raise ValueError("template_lockstep needs a clock period that is a multiple of single_pe_precision")
    return step


def lockstep_index(time, t_start, period, precision):
    """``template_lockstep`` indexing per charge: (first sample it reaches, template index there, template step per
    sample). time, t_start [Q] (its cluster's start); NumPy float64."""
    step = lockstep_step(period, precision)
    wi = np.rint(np.maximum(np.ceil((time - t_start) / period), 0.0)).astype(np.int64)
    si = np.rint((wi * period + t_start - time) / precision).astype(np.int64)
    k = np.where(si < 0, (-si + step - 1) // step, 0)  # (rounding only) the first sample at or after the charge
    return wi + k, si + k * step, step


def charge_clusters(chan, time, cfg, *, period, gap_periods=4):
    """Cluster id per charge (charges sorted by channel, then time)."""
    gap = cluster_gap(cfg, period, gap_periods)
    new = np.ones(len(time), bool)
    if len(time) > 1:
        new[1:] = (chan[1:] != chan[:-1]) | (time[1:] - time[:-1] > gap)
    return np.cumsum(new) - 1


def adc_counts(volt, cfg):
    """ADC = int16(V * adc_conversion + pedestal + 0.5), clamped to [min_adc, max_adc] before the narrowing."""
    return np.clip(volt * cfg.adc_conversion + cfg.pedestal + 0.5, cfg.min_adc, cfg.max_adc).astype(np.int16)


def synthesize(chan, time, charge, tdc0_of_chan, cfg, template, *, period, gap_periods=4, window=(0.0, 1e5),
               rng=None, max_charges=2_000_000):
    """Zero-suppressed digis from SiPM charges, in batches of whole charge clusters (at most ``max_charges`` charges,
    unless one cluster has more).

    Memory per batch ~ charges x the samples each charge reaches (up to ceil(single_pe_max_time / period) + 2, or the
    end cap) scatter entries, plus clusters x the batch's longest waveform for the dense waveforms: about 10 x charges
    for a 100 ns template, but ~30x more for a 4000 ns one. Callers with long templates scale ``max_charges`` down by
    the reach; the dense term is not bounded by the batching (long chained clusters make long waveforms).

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
    lay = cluster_layout(chan, time, tdc0_of_chan, cfg, tmpl, period=period, gap_periods=gap_periods)
    cid, keep, cchan, tdc0, t_start, est = (lay[k] for k in ("cid", "keep", "chan", "tdc0", "t_start", "est"))
    C = len(keep)
    used_len = np.zeros(C, np.int64)
    if _opt(cfg, "template_lockstep"):
        # each charge adds template[si + step * (j - wi)] to samples j = wi .. its last (template end or end cap)
        wi, si, step = lockstep_index(time, t_start[cid], PERIOD, cfg.single_pe_precision)
        S = len(tmpl)
        ok_q = keep[cid] & (si < S)
        last_q = np.minimum(wi + (S - 1 - np.minimum(si, S - 1)) // step, lay["maxn"][cid] - 1)
        if ok_q.any():
            np.maximum.at(used_len, cid[ok_q], last_q[ok_q] + 1)
        reach = np.where(ok_q, np.maximum(last_q - wi + 1, 0), 0)
        offs = np.arange(int(reach.sum())) - np.repeat(np.cumsum(reach) - reach, reach)
        rows = np.repeat(cid, reach)
        cols = np.repeat(wi, reach) + offs
        vals = tmpl[np.repeat(si, reach) + step * offs] * np.repeat(charge / cfg.single_pe_reference_charge, reach)
        length = np.maximum(est, used_len)
        L = int(length.max()) + cfg.samples_zs if C else 0
        wave = np.zeros((C, L))
        np.add.at(wave, (rows, cols), vals)
    else:
        maxn = lay["maxn"]
        # every charge reaches at most ceil(max_time / period) + 1 samples
        nreach = int(np.ceil(cfg.single_pe_max_time / PERIOD)) + 2
        q_ts = t_start[cid]
        j0 = np.maximum(np.ceil((time - q_ts) / PERIOD), 0).astype(np.int64)
        J = j0[:, None] + np.arange(nreach)[None, :]
        st = J * PERIOD + q_ts[:, None] - time[:, None]
        ti = np.rint(st / cfg.single_pe_precision).astype(np.int64)
        ok = (st >= 0) & (ti < len(tmpl)) & keep[cid][:, None] & (J < maxn[cid][:, None])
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
    adc = adc_counts(volt, cfg)
    order = np.lexsort((start, cchan[r]))
    return {"chan": cchan[r][order], "start": start[order], "tdc0": tdc0[r][order],
            "starttdc": np.rint((start - tdc0[r]) / PERIOD).astype(np.int64)[order],
            "volt": volt[order], "adc": adc[order], "cluster_chan": cchan, "cluster_tstart": t_start,
            "cluster_keep": keep}
