# Add or use a photosensor backend

1. Implement `PhotosensorBackend` from `scintfibrefastsim.backends.base`
   (`detect(arrivals, *, seed=1) -> dict` with at least `n_pe` and `backend`).
2. Keep fibre transport in `scintfibrefastsim.core`; do not fork the photon loop
   per sensor.
3. Register experiment table formats in the experiment package, not here.

## Mu2e SiPM

Core `Arrival` values are optical (pre-PDE). `sipm_pixel.simulate` draws pixel
firing itself; do not apply a separate PDE scale in `detect`.

```python
from dataclasses import replace
from scintfibrefastsim.backends import bind_sipm_pixel
from scintfibrefastsim.presets import MU2E_CRV_SIPM

backend = bind_sipm_pixel()                                  # flat photon map, the MU2E_CRV_SIPM preset
backend = bind_sipm_pixel(photon_map=pmap, config=replace(MU2E_CRV_SIPM, cross_talk=0.05, pixel_id="truncate"))
```

Experiment values are named presets (`scintfibrefastsim.presets`: `MU2E_CRV_SIPM`, `MU2E_CRV_FRONTEND`,
`NOVA_ND_APD`, `NOVA_ND_READOUT`, `NOVA_TDR_CELL`, `NOVA_CELL_OPTICS`). `SiPMConfig()` and `FrontEndConfig()` with
the Mu2e values left implicit still work for one release and warn (`DeprecationWarning`); start from a preset with
`dataclasses.replace`. The crvfastsim binders move to mu2e-fastsim (`crvfastsim.response.sipm`).

## Stochastic chain: arrivals, SiPM, waveform

Event-level fast simulation draws photons from a table, then the SiPM and the front end. Each step is a NumPy
reference with a JAX twin that takes `dtype` (float32 or float64; host times, charges and PE counts are float64, waveform voltages stay in `dtype`):

```python
import jax, numpy as np
from scintfibrefastsim.response import arrivals, arrivals_jax
from scintfibrefastsim import presets
from scintfibrefastsim.backends import sipm_pixel_jax, waveform_jax

step, chan, t = arrivals_jax.substep_photons(arrivals_jax.DeviceTable(table, "float32"), rows, jax.random.PRNGKey(0))
q = sipm_pixel_jax.simulate(chan, t, step, pmap, presets.MU2E_CRV_SIPM, np.random.default_rng(0),
                            jax.random.PRNGKey(1), dtype="float32")
digis = waveform_jax.synthesize(q["chan"], q["time"], q["charge"], tdc0, presets.MU2E_CRV_FRONTEND, template,
                                period=12.5, rng_key=jax.random.PRNGKey(2), dtype="float32")
```

`table` is any object with the fields `arrivals` lists (`arrivals.PhotonTable` is a minimal container); `rows` are
the per-(deposit, sensor) segments with their photon numbers (`arrivals` module docstring). Table formats, mirroring
to a strip's sensors, channel numbering and status masks stay in the experiment package. The twins refuse what they
do not cover: SiPM trap afterpulses, and tables with a nonzero fibre decay time.

## NOvA APD + front end

Three forms share `APDParams` (QE, ADC per photoelectron, excess noise, noise, threshold, shaping, clock phase,
time resolution) and a static `Readout` (samples, tick, DCS lag):

```python
from scintfibrefastsim.backends import NOVA_APD, NOVA_ND_READOUT, NovaAPDBackend, nova_apd

adc, p_hit = nova_apd.expected(pe, time, NOVA_APD, NOVA_ND_READOUT)     # NumPy or JAX; differentiable in JAX
q, adc, t, hit = nova_apd.sample(key, pe, time, NOVA_APD, NOVA_ND_READOUT)   # JAX draw around it
out = NovaAPDBackend(n_channels=32).detect(arrivals, seed=1)            # PhotosensorBackend over Arrival lists
```

`nova_apd.sample_live(key, pe, time, p, ro, capacity=C)` returns the same draw bit for bit, plus an overflow count.
It draws the photoelectron counts for the lit channels only (at most C with `pe != 0`; the overflow must be 0). The
gain, per-sample noise, time and ceiling draws stay dense, so unlit channels still get their noise hits. The exact
Poisson loops over the whole array until its slowest element finishes, so with mostly unlit channels this is cheaper.
It needs jax >= 0.12.1 (`live_poisson_jax.live_poisson_supported()`, a one-time check against the dense draw on the
backend in use). CI checks the bit-for-bit equality on CPU; on another backend, compare once before relying on it.

`nova_apd.timing_crb(pe, p, ro)` is the Cramér–Rao bound on the hit time of a joint charge-and-time fit to the
DCS samples of this front end, with no free parameter.
- Against public NOvA data ([validation/nova_cell](../../validation/nova_cell/README.md)), the bound reproduces
  the measured resolution at 12.5 PE in both detectors, and is about a factor 2 low between 60 and 200 PE.

The sampler and the backend draw hit times with `nova_apd.time_resolution(pe, p, ro)`:
sqrt(timing_crb^2 + (`time_kappa` x `tau_rise`)^2 / pe + `time_floor`^2).
- The defaults (`time_kappa` 0.449, `time_floor` 6.09 ns) are fitted to public Near Detector data, within about
  25 % of it from 12 to 400 PE.
- The same form does not transfer to the Far Detector front end (study T2 in the validation): it is an ND
  description, not a validated front-end model.
- This replaces `time_res`, which is removed.

The recorded DCS peak can saturate (no ceiling by default):
- `adc_max` is the ADC ceiling of the DCS peak (digitiser range less the pedestal) and `adc_max_sigma` its
  hit-to-hit spread. `sample` and the backend cap the ADC; the threshold decision uses the uncapped peak.
- A saturated pulse's charge estimate is `q_ceiling (1 + sat_recovery ln(peak / ceiling))`, where `q_ceiling` is the
  charge at which the drawn pulse reaches the ceiling. `sat_recovery = 0` is a hard cap; a positive value is what a
  pulse fit to the unsaturated samples recovers. `sample` returns this estimate as its charge.
- `expected` gives `E[min(adc, M)]` with M normal (`nova_apd.expected_adc`), differentiable in both ceiling
  parameters.
- The values are an experiment's: they are not fitted to public data here.

Channels that share an APD and front-end board can couple (off by default):
- pass `groups` (an integer group id per channel, same shape as `pe`) to `expected` or `sample`; each channel's
  charge is then reduced by `crosstalk` times the summed charge of the other channels in its group, floored at 0
  (`nova_apd.coupled`, `nova_apd.group_others`). Small hits next to a busy board fall below threshold and the
  surviving ones read less charge.
- Pulses in a group are treated as simultaneous; `expected` takes the charge fluctuation around the coupled charge.
- The backend over arrivals does not group channels.

Upstream of the APD, `scintfibrefastsim.response.light(edep, dedx, distance, cell, optics, table=None)` gives
expected photons at the pixel and their delay for a `Cell` (`geometry.nova_cell_tdr()`), analytic or from a
`CellTable`. A detector simulation multiplies by `apd.qe` and hands the per-channel sums to `nova_apd`.

## Single-ended strip and channel readout

A strip read out at one end by one fibre (`response.strip`, JAX twin `strip_jax`): every value is a parameter.

```python
from scintfibrefastsim.response import strip
from scintfibrefastsim.backends import readout

p = strip.StripParams(light_yield=..., birks_kb=..., atten_length=..., path_factor=..., frac_short=...,
                      far_reflectivity=..., tau_scint=..., tau_wls=..., refractive_index=...)
r = strip.expected(edep, dedx, d, length, p)       # pe_short, pe_long, t_short, t_long (d from the readout end)
t1 = strip.first_photon_time(r.pe_short, r.pe_long, r.t_short, r.t_long, p)

cfg = readout.ReadoutConfig(window=..., dead_time=..., threshold=..., paralysable=False, zero_suppress=True)
records = readout.readout(chan, time, pe, cfg)     # per channel: window, dead time, threshold
```

`readout` merges hits within the window opened by the first hit on a live channel, then holds the channel dead
(non-paralysable or paralysable); `expected_rates` and `threshold_probability` are the expected-mode companions.
For one central fibre in a photon table, set `PhotonTable(..., fiber_separation=0.0, n_fibers=1)`.
