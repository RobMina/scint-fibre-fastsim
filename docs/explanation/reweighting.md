# Reweighting recorded photon paths (route R-W)

A lookup table is the photon transport for one fixed optical model. To fit the physics parameters a table bakes in,
the table has to be a differentiable function of them. For the parameters that change only the probabilities of a
photon's decisions, not its paths, `core.reweight` does this exactly from one recorded transport run.

## What a record holds

`run.generate(..., record=capacity)` (or `transport.Config(record_capacity=...)`) records every photon scored at
SiPM 0. A photon's chain is split into stages, the photon between two emissions. Per stage the record keeps the
energy, the path length in the scintillator and in the fiber core, the number of TiO2 reflections, the conversion that
ended it (PS+PPO, POPOP, Y11, or scored) and the emission delay that started it (for the scintillation photon, the
decay and rise draws). Per photon it keeps the arrival time, the bin, the reflector and SiPM-face reflections. With
records off the kernel is traced without any of this, so the tables are unchanged (`tests/test_golden.py`). With records
on the kernel is a different XLA program: its tables are a valid transport run that agrees with the records-off run
within statistics, but not bit for bit (in float32 fusion changes roundings, and the transport is chaotic). Each record
set rebuilds exactly the tables of the run that made it (`tests/test_reweight.py`).

## The weight

At parameters theta, a recorded photon gets w = p_theta(path) / p_theta0(path). The factors that depend on the
parameters are:

| Decision | Factor |
|---|---|
| flight through a material with absorber k | exp(-L / lambda_k(E)) per stage |
| bulk absorption by k ending a stage | 1 / lambda_k(E) |
| re-emission | quantum yield qy_k(E) |
| TiO2, reflector, SiPM-face reflection | R(E) per reflection |
| scoring | (1 - R_SiPM) x PDE(E) |
| emission delays | exponential densities of the recorded draws |

The sum of w over a bin's records, divided by the photons generated in it, is an unbiased estimate of the table entry
at theta; photons that died at theta0 contribute nothing at any theta, so they need no record. `reweight.expected`
returns the reweighted table and its effective sample size; `jax.grad` through it is exact. Path-changing parameters
(refractive indices, geometry, surface finish) are out of scope: they need new transport.

The same factors reweight to another table: `PathRecord.device(target=model)` puts the target model's decision
tables (absorption lengths, quantum yields, TiO2 reflectivity, PDE) in the numerator, w = p_target,theta(path) /
p_theta0(path), and theta still scales them. The target must match the generating model in everything that shapes
the paths and in the theta0 knobs, and may not make a decision possible that was impossible at theta0 (a table
nonzero where the generating one is 0); the call refuses one that does not, and needs the record's generating model
registered. A target value 0 gives weight 0 to the paths that need that decision. At theta0 the weights are then the
table change, not 1. Example: records of the `current` model reweighted to `current_psppo_corrected`, the PS+PPO
absorption table with 3.32 eV where CRVStandalone prints 2.32 (`materials` docstring).

## Arrival times

`expected` weights each photon's recorded time (importance weights on its delays). `arrival_density` instead
integrates the delays: the arrival time is the transit time plus a sum of exponential delays, whose distribution is
computed exactly by uniformization (equal decay times included). That costs no effective sample size in the time
parameters but O(records x edges x terms) work and memory.

## Table tangents

`table_tangents(drec, keys=...)` gives the derivatives of the reweighted table in each parameter, per bin: of the log
arrival count (`dlog_nall`, the log arrival probability, since the generated count is fixed) and of the normalised
delay distribution on the 1 ns bins (`dpmf`). These are what a consumer of the table needs to chain the optical
parameters through its own forward model, for example a Fisher matrix in the optical parameters.
`response.expected_jax.ExpectedTable.tangent(source, dlogprob, dpmf)` turns them, placed at the record's bins, into a
tangent of the table's device arrays, which `expected_arrivals(..., arrays=et.arrays + s x tangent)` takes. Relative
derivatives carry over from the records to a table made from another sample of the same model; `dpmf` is absolute.

What counts as an arrival follows the table's writer (`convention=`). `"v6"` (the default; the released Mu2e tables)
counts every arrival for the probability and the arrivals with a delay below `NT` for the delay distribution, so the
emission-time parameters move only the delays. `"current"` (CRVStandalone's encoding) counts only the arrivals inside
both histograms (delay below `NT` and fewer than `NE` fibre emissions) for both, so the time parameters also move the
probability a little. A tangent must be applied to a table written in the same convention.

The table stores its delay distribution on its own `D` bins, renormalised there; `tangent` cuts `dpmf` to those bins
and renormalises it alike, and gives no tangent to bins whose probability is 0. Records deeper than the trust limit
keep weight 1 and so carry no derivative: `untrusted` gives their number per bin.

A tangent estimated from records carries their sampling noise, and a Fisher matrix built from one estimate is biased
upward by that noise. `select=` takes a record mask: with the even and the odd records the two halves are independent
estimates, and their cross products carry no such bias.

## Limits

- Every probability must stay in [0, 1] at theta: nothing clips a quantum yield or efficiency scaled above 1.
- With the transport's rough_reflection "stale" (the Geant4 behaviour), a photon's rough fiber/air reflections can use
  the lobe flag left by the previous photon in its lane, whose fate depends on the parameters. The weights are exact
  given that flag; `PathRecord.stale_fraction` gives the fraction of records whose path used it. With "lobe" or
  "lambert" they are exact.
- A decision with probability 0 at theta0 cannot be reweighted (a counter without a reflector cannot learn its
  reflectivity).
- A record whose path has optical depth above `max_depth` at theta0 (`PathRecord.optical_depth`: the sum over its
  stages of L / lambda for every absorber; default 50) is one the density says cannot occur. Lengthening its absorbers by a factor k
  multiplies its weight by about exp(depth (1 - 1/k)), which overflows (above about 88 in float32, 709 in float64)
  for a large depth, so its importance weight is held at 1 at every theta (`expected` reports the count as
  `untrusted`; in `arrival_density` its delays still follow the time parameters). Float32 transport before the
  fix of its uniforms could make such records (a uniform of exactly 1, once in 2^24 draws, for a process that is off
  in the lane's region made a free path NaN, and the step skipped its absorption); records made since should have
  none, and the guard stays as protection.
- The effective sample size falls away from theta0. Regenerate at the fitted point when it drops below the fraction the
  fit sets, then refit.
