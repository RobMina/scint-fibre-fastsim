"""JAX twin of ``waveform.synthesize``: waveforms and zero-suppressed digis from SiPM charges, fixed shapes, one jit.

Host side (cheap, NumPy): charges are grouped into charge clusters (``waveform.charge_clusters``) and packed into a
[C, Q] matrix of (time, charge) per cluster, padded; cluster start times follow the same rule (first clock tick after
the first charge less one period). Device side: every charge adds charge/refCharge * template(t_sample - t_charge)
to the L samples of its cluster (a dense [C, Q, L] gather from the template, summed over Q), optional Gaussian noise,
the zero-suppression window, and ADC conversion. The digi split (zs-sample digis starting where the window opens,
the scan resuming after each digi) is a lax.scan over samples. Outputs are dense [C, L] samples, ADCs and digi-start
flags; ``to_digis`` turns them into ``waveform.synthesize``'s per-digi dict on the host.

Options (``waveform.FrontEndConfig``): the waveform start (``lead_periods``), cluster gap, ``window_prefilter`` and
end cap are host quantities of ``pack`` (``waveform.cluster_layout``); the kernel takes the cap as ``maxn`` (samples
per cluster) and the indexing as ``lockstep`` (``template_lockstep``).

Precision: ``synth_dense`` takes ``dtype`` (float32 or float64, static) for its floating inputs, creators and the
noise draw (``scintfibrefastsim._device``); ``gather_tw`` is a float64 gather. x64 is enabled at import.
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .._device import as_float, check_dtype
from .waveform import _opt, adc_counts, cluster_layout, lockstep_step

jax.config.update("jax_enable_x64", True)

F64 = np.dtype("float64")


def pack(chan, time, charge, tdc0_of_chan, cfg, template, *, period, gap_periods=4, Q=None, L=None):
    """Host packing: clusters -> padded (t, q) matrices, start times and keep flags (``waveform.cluster_layout``).
    Returns a dict of numpy arrays; 'maxn' is the end cap per cluster (``waveform.NO_CAP`` without one)."""
    tmpl = template
    lay = cluster_layout(chan, time, tdc0_of_chan, cfg, tmpl, period=period, gap_periods=gap_periods)
    cid, first, nq = lay["cid"], lay["first"], lay["n"]
    C = len(nq)
    pos = np.arange(len(cid)) - first[cid]
    Qm = int(nq.max()) if C else 1
    Q = Q or Qm
    if Qm > Q:
        raise ValueError(f"cluster with {Qm} charges > Q={Q}")
    L = L or (int(lay["need"].max()) if C else 1)
    T = np.zeros((C, Q))
    W = np.zeros((C, Q))
    T[cid, pos] = time
    W[cid, pos] = charge / cfg.single_pe_reference_charge
    return dict(T=T, W=W, n=nq, t_start=lay["t_start"], tdc0=lay["tdc0"], keep=lay["keep"], chan=lay["chan"],
                est=lay["est"], maxn=lay["maxn"], L=L, tmpl=tmpl)


@partial(jax.jit, static_argnames=("Q",))
def gather_tw(time, w, first, n, Q):
    """pack()'s T and W [C, Q] on the device: cluster c's charges are entries first[c] : first[c] + n[c] of the
    charges in (chan, time) order (rows with n = 0 are padding); w = charge / single_pe_reference_charge, divided on
    the host as pack() does (XLA's float64 division is not NumPy's on every backend). A gather only (float64), so the
    same values; synth_dense casts them to its dtype as it does pack()'s arrays."""
    j = jnp.arange(Q)
    ok = j[None, :] < n[:, None]
    idx = jnp.where(ok, first[:, None] + j[None, :], 0)
    T = jnp.where(ok, time.astype(jnp.float64)[idx], jnp.float64(0))
    W = jnp.where(ok, w.astype(jnp.float64)[idx], jnp.float64(0))
    return T, W


@partial(jax.jit, static_argnames=("L", "zs", "stock_scan", "period", "dtype", "lockstep"))
def synth_dense(T, W, n, t_start, keep, tmpl, key, L, zs, precision, noise, min_voltage, adc_conv, pedestal, adc_lo,
                adc_hi, *, period, window_start=None, window_end=None, stock_scan=False, dtype=F64, maxn=None,
                lockstep=False):
    """Dense waveforms, ADCs and digi starts for C clusters. T, W [C,Q]; n, t_start, keep [C].
    L (samples), zs (digi length), period (clock, ns) and stock_scan are compile-time; other numeric parameters are
    data. key: one PRNG key (noise drawn over [C, L]; it changes when C or L does) or one raw key per cluster [C, 2]
    (cluster c's noise is normal(key[c], (L,)): prefix-stable in L, independent of the other rows).
    Default mode uses an ungated scan. Opt-in stock_scan gates candidate starts inclusively before advancing
    by zs samples. window_start/window_end are scalar times (None = unbounded), used only in stock_scan mode;
    accepted digi tails are not cropped at window_end.
    maxn [C] (None = no cap): a charge adds to no sample at or after maxn of its cluster (``end_cap_samples``).
    lockstep (static): a charge's template index is rounded at its first sample and advances by period / precision
    per sample (``template_lockstep``); otherwise it is rounded at every sample."""
    period = float(period)                                   # a weak scalar, whatever the caller's type
    T, W, t_start, tmpl, precision, noise, min_voltage, adc_conv, window_start, window_end = (
        as_float(a, dtype) for a in (T, W, t_start, tmpl, precision, noise, min_voltage, adc_conv, window_start,
                                     window_end))
    C, Q = T.shape
    qmask = jnp.arange(Q)[None, :] < n[:, None]
    ts = t_start[:, None] + jnp.arange(L, dtype=dtype)[None, :] * period                         # [C, L]
    S = tmpl.shape[0]
    if lockstep:
        tstep = jnp.rint(period / precision).astype(jnp.int64)        # template points per sample
        wi = jnp.maximum(jnp.ceil((T - t_start[:, None]) / period), 0.0).astype(jnp.int64)          # [C, Q]
        si = jnp.rint((wi.astype(dtype) * period + t_start[:, None] - T) / precision).astype(jnp.int64)
        k = jnp.where(si < 0, (-si + tstep - 1) // tstep, 0)
        wi, si = wi + k, si + k * tstep
        kk = jnp.arange(L)[None, None, :] - wi[:, :, None]                                      # [C, Q, L]
        ti = si[:, :, None] + tstep * kk
        ok = (kk >= 0) & (ti < S) & qmask[:, :, None]
    else:
        dt = ts[:, None, :] - T[:, :, None]                                       # [C, Q, L]
        ti = jnp.rint(dt / precision).astype(jnp.int64)
        ok = (dt >= 0) & (ti < S) & qmask[:, :, None]
    if maxn is not None:
        ok = ok & (jnp.arange(L)[None, None, :] < maxn[:, None, None])
    contrib = jnp.where(ok, tmpl[jnp.clip(ti, 0, S - 1)] * W[:, :, None], 0.0)
    wave = contrib.sum(1)
    if lockstep:   # a charge's last sample (template end or cap), even where its template values are zero
        last_q = wi + (S - 1 - jnp.minimum(si, S - 1)) // tstep
        if maxn is not None:
            last_q = jnp.minimum(last_q, maxn[:, None] - 1)
        last = jnp.minimum(jnp.where(qmask & (si < S), last_q + 1, 0).max(1), L)
    else:
        last = jnp.where(ok, jnp.arange(L)[None, None, :] + 1, 0).max((1, 2))
    if key.ndim == 2:   # one key per cluster [C, 2]: a cluster's noise depends on its key only, not on C, Q or L
        z = jax.vmap(lambda k: jax.random.normal(k, (L,), dtype=dtype))(key)
    else:
        z = jax.random.normal(key, wave.shape, dtype=dtype)
    wave = wave + noise * z * (jnp.arange(L)[None, :] < last[:, None])
    valid = jnp.arange(L)[None, :] < last[:, None]
    above = (wave > min_voltage) & valid
    pad = jnp.zeros((C, 2), bool)
    ap = jnp.concatenate([pad, above, pad], 1)
    win = ap[:, 0:L] | ap[:, 1:L + 1] | ap[:, 2:L + 2] | ap[:, 3:L + 3] | ap[:, 4:L + 4]
    win = win & valid & keep[:, None]

    def step(next_i, i):
        start = win[:, i] & (next_i <= i)
        if stock_scan:
            if window_start is not None:
                start = start & (ts[:, i] >= window_start)
            if window_end is not None:
                start = start & (ts[:, i] <= window_end)
        return jnp.where(start, i + zs, next_i), start

    _, starts = lax.scan(step, jnp.zeros(C, jnp.int64), jnp.arange(L))
    starts = starts.T                                                              # [C, L]
    adc = jnp.clip(wave * adc_conv + pedestal + 0.5, adc_lo, adc_hi).astype(jnp.int16)
    return wave, adc, starts, last


def synthesize(chan, time, charge, tdc0_of_chan, cfg, template, *, period, gap_periods=4, window=(0.0, 1e5),
               rng_key=None, Q=None, L=None, stock_scan=False, dtype=F64):
    """Same contract as waveform.synthesize (noise from a JAX key; None = no noise).
    stock_scan opts into the start gate inside the window and the nested-loop advance; default output is unchanged.
    """
    dtype = check_dtype(dtype)
    if _opt(cfg, "template_lockstep"):
        lockstep_step(period, cfg.single_pe_precision)       # the NumPy reference's check: the period is a multiple
    pk = pack(chan, time, charge, tdc0_of_chan, cfg, template, period=period, gap_periods=gap_periods, Q=Q, L=L)
    key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
    wave, adc, starts, last = synth_dense(pk["T"], pk["W"], pk["n"], pk["t_start"], pk["keep"], pk["tmpl"], key,
                                          pk["L"], cfg.samples_zs, cfg.single_pe_precision,
                                          cfg.noise if rng_key is not None else 0.0, cfg.min_voltage,
                                          cfg.adc_conversion, cfg.pedestal, cfg.min_adc, cfg.max_adc,
                                          period=period,
                                          window_start=window[0] if stock_scan else None,
                                          window_end=window[1] if stock_scan else None, stock_scan=stock_scan,
                                          dtype=dtype, **dense_options(pk, cfg))
    return to_digis(pk, np.asarray(wave), np.asarray(adc), np.asarray(starts), np.asarray(last), cfg, window,
                    period=period)


def dense_options(pk, cfg):
    """The ``synth_dense`` keywords of ``cfg``'s options for a ``pack`` result (empty for the default front end)."""
    out = {}
    if _opt(cfg, "end_cap_samples") is not None:
        out["maxn"] = pk["maxn"]
    if _opt(cfg, "template_lockstep"):
        out["lockstep"] = True
    return out


def to_digis(pk, wave, adc, starts, last, cfg, window, *, period):
    """Dense device outputs -> per-digi dict (host), digis outside the digitisation window dropped."""
    r, i0 = np.nonzero(starts)
    tstart = pk["t_start"][r] + i0 * period
    inwin = (tstart >= window[0]) & (tstart <= window[1])
    r, i0, tstart = r[inwin], i0[inwin], tstart[inwin]
    L = wave.shape[1]
    length = np.maximum(pk["est"], last)
    cols = i0[:, None] + np.arange(cfg.samples_zs)[None, :]
    ok = cols < np.minimum(length[r, None], L)
    volt = np.where(ok, wave[r[:, None], np.minimum(cols, L - 1)], 0.0)
    adcd = adc_counts(volt, cfg)
    tdc0 = pk["tdc0"][r]
    order = np.lexsort((tstart, pk["chan"][r]))
    return {"chan": pk["chan"][r][order], "start": tstart[order], "tdc0": tdc0[order],
            "starttdc": np.rint((tstart - tdc0) / period).astype(np.int64)[order], "volt": volt[order],
            "adc": adcd[order]}
