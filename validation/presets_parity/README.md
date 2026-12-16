# Presets parity (0.1.7)

Checks for the change that moved the Mu2e and NOvA defaults of the generic classes into
`scintfibrefastsim.presets` and added the single-ended strip response (`response.strip`), the generic channel readout
(`backends.readout`) and one-fibre photon tables (`response.arrivals`).

`criteria.json` was fixed before any run. The new-piece checks are unit tests in `tests/` (`test_presets.py`,
`test_readout.py`, `test_strip.py`, `test_arrivals_onefibre.py`). The parity runs compare the package before and
after the change, with the Mu2e consumer (mu2e-fastsim) switched to the presets, on the same seeds in float32 and
float64. The pull request records the summary.
