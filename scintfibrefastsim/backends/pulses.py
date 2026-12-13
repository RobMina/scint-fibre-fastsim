"""Pulse finding on digitised photosensor waveforms (NumPy reference): the peak search and fit window of a
rising-edge / plateau / falling-edge finder, the Gumbel pulse shape and std::round, batched over waveforms.

Per waveform y (pedestal-subtracted ADC, ``n`` valid samples), ``find_next_peak`` scans from ``start`` for a rising
edge, an optional plateau and a falling edge whose plateau end exceeds ``min_adc_difference``; the fit window then
takes up to ``samples_before`` / ``samples_after`` monotonic samples around the peak and drops one on each side when
more than one was added. Every step runs over all waveforms at once (arrays [W, L]); loops run over the short sample
axis only. The fit itself (bounded least squares of ``gumbel``) is the caller's. JAX twin: ``pulses_jax``.

Ported from the public Mu2e/Offline ``CRVReco`` ``CrvRecoPulsesFinder::FindNextPeak`` (see NOTICE), through the Mu2e
CRV fast simulation (mu2e-fastsim ``crvfastsim.reco.pulsefit``).
"""
from __future__ import annotations

import numpy as np

__all__ = ["near_threshold_peak", "round_half_away", "gumbel", "gumbel_with_echo", "find_next_peak"]


def near_threshold_peak(y, valid, thr, edge):
    """Per row: a local maximum (y[b] >= y[b-1], y[b] > y[b+1]) whose value is within `edge` of `thr`."""
    yv = np.where(valid, y, -1e9)
    left = np.concatenate([np.full((y.shape[0], 1), -1e9), yv[:, :-1]], 1)
    right = np.concatenate([yv[:, 1:], np.full((y.shape[0], 1), -1e9)], 1)
    peak = valid & (yv >= left) & (yv > right)
    return (peak & (np.abs(yv - thr) <= edge)).any(1)


def round_half_away(x):
    """std::round."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def gumbel(t, A, mu, b):
    """Gumbel pulse A exp(-z - exp(-z)), z = (t - mu) / b."""
    z = (t - mu) / b
    return A * np.exp(-z - np.exp(-z))


def gumbel_with_echo(t, A, mu, b, height_scale, time_shift, beta_scale):
    """A Gumbel pulse plus a delayed copy of it (an echo, e.g. the ringing of a shaping filter) whose parameters follow
    from the primary's: gumbel(A, mu, b) + gumbel(A * height_scale, mu + time_shift, b * beta_scale), summed before
    any rounding. Subtracting round(gumbel_with_echo(...)) removes the pulse and its echo."""
    return gumbel(t, A, mu, b) + gumbel(t, A * height_scale, mu + time_shift, b * beta_scale)


def find_next_peak(y, n, start, active, min_adc_difference, samples_before, samples_after):
    """FindNextPeak for all waveforms. y [W,L] float, n [W] valid lengths, start [W] int, active [W] bool.

    Returns found [W], peak_start, peak_end, fit_start, fit_end [W] int.
    """
    W, L = y.shape
    rows = np.arange(W)
    found = np.zeros(W, bool)
    rising = np.zeros(W, bool)
    done = ~active
    ps = np.zeros(W, np.int64)
    pe = np.zeros(W, np.int64)
    for b in range(1, L):
        live = ~done & (b > start) & (b < n)
        if not live.any():
            continue
        prev, cur = y[:, b - 1], y[:, b]
        up = live & (prev < cur)
        rising |= up
        ps[up] = b
        pe[up] = b
        flat = live & (prev == cur) & rising
        pe[flat] = b
        down = live & (prev > cur) & rising
        hit = down & (y[rows, pe] > min_adc_difference)
        found |= hit
        done |= hit
        rising &= ~(down & ~hit)
    fs = ps - 1
    fe = pe + 1
    go = found.copy()
    for k in range(1, samples_before + 1):
        i = ps - k
        ok = go & (i >= 0) & (i >= ps - samples_before)
        ii = np.clip(i, 0, L - 2)
        cond = ok & (y[rows, ii] <= y[rows, ii + 1])
        fs[cond] = i[cond]
        go = cond & (i != 0)
    go = found.copy()
    for k in range(1, samples_after + 1):
        i = pe + k
        ok = go & (i < n)
        ii = np.clip(i, 1, L - 1)
        cond = ok & (y[rows, ii - 1] >= y[rows, ii])
        fe[cond] = i[cond]
        go = cond
    fs = np.where(found & (ps - fs > 1), fs + 1, fs)
    fe = np.where(found & (fe - pe > 1), fe - 1, fe)
    return found, ps, pe, fs, fe
