# API sketch (0.1.7)

## `scintfibrefastsim.core`

| Module | Role |
|---|---|
| `counter.Counter` | Parametric strip: rectangular (two WLS fibres) or triangular / sharp-cornered polygon profile (`profile`, `n_fibers`; one fibre at the triangle's centroid) |
| `binning.Binning` | Photon-source bins |
| `optics` / `materials` | Geant4-matched optical building blocks; `current` model; `current_psppo_corrected` (the PS+PPO absorption table with 3.32 eV where CRVStandalone prints 2.32; `model(psppo_abs_corrected=True)`) |
| `transport` / `run` | JAX device transport and host driver (`stats` includes `package_version`); opt-in per-photon path records (`Config.record_capacity`, `generate(record=...)` returns `path_record`) |
| `reweight` | Route R-W: `PathRecord` (`save`, `load`, `device` with `target=` another model's decision tables, `bytes_per_photon`, `optical_depth`), `weights`, `expected` (the reweighted table: `nall`, `hta`, `hea`, `pe`, `pe_var`, `ess`, `untrusted`), `table_tangents` (the table's derivatives as a table consumer takes them: d log nall and d of the normalised delay distribution, in the table writer's `convention` (`CONVENTIONS`), optionally per record half), `arrival_density` (delays integrated analytically), `delay_survival`, `PARAMS` / `WEIGHT_PARAMS` / `TIME_PARAMS`; exact and differentiable in JAX ([explanation](../explanation/reweighting.md)) |

## `scintfibrefastsim.backends`

- `Arrival` (pre-PDE optical arrival), `PhotosensorBackend`
- `Mu2eSiPMBackend` (over `sipm_pixel.simulate`; config defaults to a copy of `presets.MU2E_CRV_SIPM`), `bind_sipm_pixel`, `uniform_photon_map`; `SiPMConfigView` (now an alias of `SiPMConfig`); `bind_crvfastsim_sipm`, `bind_crvfastsim_sipm_synthetic` (deprecated: moving to `crvfastsim.response.sipm`, removed in the next release)
- `sipm_pixel`: `SiPMConfig` (Mu2e defaults deprecated: start from `presets.MU2E_CRV_SIPM`), `simulate`, `draw_pixels`, `neighbours`, `q_crosstalk`, `npix_of`, `check_map` (NumPy); `sipm_pixel_jax`: `simulate`, `device_sipm`, `run_device_sipm`, `device_buckets`, `long_buckets`, `dead_mask`, `photon_cdf` (JAX, `dtype=` float32 or float64)
- `waveform`: `FrontEndConfig` (Mu2e defaults deprecated: start from `presets.MU2E_CRV_FRONTEND`; options `lead_periods`, `cluster_gap`, `window_prefilter`, `end_cap_samples`, `template_lockstep`; defaults keep the original front end), `resample_template`, `resample_template_about_peak`, `positive_lobe_end`, `max_charges_within`, `cluster_gap`, `cluster_layout`, `lockstep_index`, `charge_clusters`, `adc_counts`, `synthesize` (NumPy); `waveform_jax`: `pack`, `gather_tw`, `synth_dense` (`maxn=`, `lockstep=`), `dense_options`, `synthesize`, `to_digis` (JAX, `dtype=`)
- `noise`: data-driven noise pulses (NumPy): `partner_flag`, `noise_waveforms`, `NoiseConfig`, `NoiseModel` (`fit`, `sample`, `save`, `load`)
- `pulses`: `find_next_peak`, `near_threshold_peak`, `gumbel`, `gumbel_with_echo`, `round_half_away` (NumPy); `pulses_jax`: `find_peak`, `fit_window`, `near_peak`, `gumbel`, `gumbel_with_echo`, `round_half_away` (JAX, traceable, dtype of the waveform): peak search and fit window on digitised waveforms
- `NovaAPDBackend`, `APDParams`, `Readout`, `NOVA_APD`, `NOVA_ND_READOUT`; `nova_apd.expected`, `nova_apd.sample`, `nova_apd.sample_live` (the same draw with the photoelectron counts drawn for the lit channels only; capacity overflow reported), `nova_apd.pulse`, `nova_apd.pulse_slope`, `nova_apd.timing_crb` (Cramér–Rao bound on the hit time from the DCS samples), `nova_apd.time_resolution` (the sampler's hit-time model; `APDParams.time_kappa`, `time_floor` replace `time_res`), `nova_apd.saturate` and `nova_apd.expected_adc` (ADC ceiling: `APDParams.adc_max`, `adc_max_sigma`, `sat_recovery`), `nova_apd.coupled` and `nova_apd.group_others` (board crosstalk: `APDParams.crosstalk`, `groups=` on `expected` and `sample`)
- `readout`: `ReadoutConfig` (window, dead time, threshold, `paralysable`, `zero_suppress`; no defaults for the values), `readout` (per-channel records: window, non-paralysable or paralysable dead time, threshold, zero suppression), `expected_rates` (record rate, merged and lost fractions for Poisson hits), `threshold_probability` (Poisson tail) (NumPy); `readout_jax`: `readout`, `compact`, `expected_rates`, `threshold_probability` (JAX, `dtype=`)

## `scintfibrefastsim.presets`

- `MU2E_CRV_SIPM`, `MU2E_CRV_FRONTEND` (public Offline CRVResponse values), `NOVA_ND_APD`, `NOVA_ND_READOUT`, `NOVA_TDR_CELL`, `NOVA_CELL_OPTICS`: exactly the former class defaults; copy with `dataclasses.replace` / `_replace`

## `scintfibrefastsim.geometry`

- `strip_family()`, `cell_tdr_caricature()`, `toy_strip()`
- `Cell`, `nova_cell_tdr()` (looped-fibre liquid-scintillator cell, mm)

## `scintfibrefastsim.response`

- `CellOptics` (yield, Birks, two-exponential attenuation, fibre speed, decay), `NOVA_CELL_OPTICS`
- `birks`, `attenuation`, `fibre_transport`, `light`; `CellTable`, `tabulate`, `lookup` (NumPy or JAX)
- `arrivals`: `PhotonTable` (`n_fibers` 2, or 1 for one central fibre), `SourceTable`, `substep_photons`, `fiber_half_separation`, `strip_constants`, `find_bin`, `flat_bin`, `beta_of`, `cerenkov_per_mm`, `draw_counts`, `per_substep` (NumPy); `arrivals_jax`: `DeviceTable(L, dtype)`, `substep_photons`, `device_photons`, `kernel_a` (`binomial="jax"` default, or `"stable"`), `kernel_b` (JAX); `draws_jax`: `stable_binomial`, `stable_poisson` (opt-in draws that do not depend on the array size; JAX), `live_poisson` and `live_poisson_supported` (re-exported from `live_poisson_jax`: `jax.random.poisson` bit for bit, computed for the nonzero rates only; jax >= 0.12.1; leaves `jax_enable_x64` as it is, where `draws_jax` turns it on at import)
- `strip`: `StripParams` (all required), `expected` (short/long-path PE and propagation times), `delay_survival`, `log_delay_survival`, `first_photon_survival`, `first_photon_time` (range stretched below one photon), `quadrature`, `unit_grid`, `first_path_count` (NumPy); `strip_jax`: `expected`, `first_photon_time` (JAX, `dtype=`, differentiable in the parameters)
- `optics`: `OpticsConfig`, `TableModel`, `delay_stats`, `capture_factor`, `expected_pe`, `expected_pe_native`, `arrival_moments`, `light_yield_profile`, `light_yield_profile_native`, `native_yield`, `check_native_table` (NumPy): expected PE per strip end along chords from a photon-arrival lookup table, scaled from another cross-section or the strip's own; stopping power, coating, PE per arrival and fibre diameters are arguments
- `optics_jax`: `DeviceTables(tables)`, `scaled_rows`, `native_rows`, `concat_rows`, `light(tables, rows, n_samples, times, dtype)`, `expected_pe`, `expected_pe_native` (JAX): the `optics` reference on the device, any number of tables, modes and strips in one call; rows may carry their own photon number (per-deposit callers); float32 or float64, agreeing with the reference to rounding

## `scintfibrefastsim.validation`

- `G4ComparePlan`, `CompareReceipt`
- `compare_plan_crvstandalone()`, `compare_plan_toy()`
- `run_toy_selfcheck(...)`, `run_compare(..., mode=...)` — modes `auto` / `selfcheck` / `oracle`
