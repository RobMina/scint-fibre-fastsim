"""Named experiment presets: the values that used to be defaults of the generic classes.

Generic classes take every experiment number as a parameter. The Mu2e and NOvA values live here, by name, so an
experiment layer states which detector it simulates (``dataclasses.replace(MU2E_CRV_SIPM, thermal_rate=1e-4)``;
``NamedTuple`` presets: ``NOVA_ND_APD._replace(...)``). Each preset holds exactly the values that were the class
defaults up to version 0.1.6, with its source. A preset is shared: do not mutate it (``SiPMConfig`` is a mutable
dataclass), copy it with ``dataclasses.replace``.

Mu2e Cosmic Ray Veto (public Mu2e/Offline ``CRVResponse``, Apache-2.0; see NOTICE):

- ``MU2E_CRV_SIPM``: SiPM pixel model (``backends.sipm_pixel.SiPMConfig``), the ``MakeCrvSiPMCharges`` /
  ``CrvSiPMChargeGenerator`` parameters: 40 x 40 pixels, 3 V overvoltage, 13.3 ns recovery, 8.84e-14 F pixel
  capacitance, firing curve 0.607 (1 - exp(-v / 2.7)), 4 % cross-talk, the 4 x 4 dead pixels 18-21 at the centre
  and the ``lrint`` pixel id (Offline releases before v13_40_00). Thermal noise and trap afterpulses off.
- ``MU2E_CRV_FRONTEND``: clocked front end (``backends.waveform.FrontEndConfig``), Offline
  ``CRVResponse/fcl/prolog_v12.fcl`` (``MakeCrvWaveforms`` / ``MakeCrvDigis``); the options keep the original
  front end.

NOvA (public papers; ``validation/nova_cell`` holds the sources and the fits):

- ``NOVA_ND_APD``: APD and front end (``backends.nova_apd.APDParams``), public-paper scales (QE 0.85, excess
  noise factor 2, 1.5 PE noise per sample, 10 PE DCS threshold, ND CR-RC 140 / 4500 ns) and the hit-time spread
  fitted to the ND timing histograms (``validation/nova_cell/timing_criteria.json``). No ADC ceiling, no coupling.
- ``NOVA_ND_READOUT``: ND sampling (``backends.nova_apd.Readout``): 8 samples of 125 ns, DCS lag 3.
- ``NOVA_TDR_CELL``: the ND cell caricature (``geometry.cell.Cell``), dimensions cited in the TDR
  (arXiv:1807.02665): 39 x 66 mm interior, 3.3 mm wall, 3.9 m long, 0.7 mm looped fibre.
- ``NOVA_CELL_OPTICS``: expected cell optics (``response.cell.CellOptics``), the ``NOVA_CELL_OPTICS`` values
  (yield, Birks, two-exponential fibre attenuation, signal speed, decay).
"""
from __future__ import annotations

from .backends.nova_apd import APDParams, Readout
from .backends.sipm_pixel import SiPMConfig
from .backends.waveform import FrontEndConfig
from .geometry.cell import Cell
from .response.cell import CellOptics

MU2E_CRV_SIPM = SiPMConfig(
    n_pixels_x=40,
    n_pixels_y=40,
    overvoltage=3.0,             # V
    time_constant=13.3,          # ns, pixel recovery
    capacitance=8.84e-14,        # F
    p1=0.607,
    p2=2.7,                      # V
    cross_talk=0.04,
    thermal_rate=0.0,            # 1/ns, off
    trap0_prob=0.0,              # off
    trap1_prob=0.0,              # off
    trap0_lifetime=5.0,          # ns
    trap1_lifetime=50.0,         # ns
    inactive=tuple((x, y) for x in range(18, 22) for y in range(18, 22)),
    pixel_id="lrint",
)

MU2E_CRV_FRONTEND = FrontEndConfig(
    single_pe_precision=0.5,             # ns
    single_pe_stretch=1.047,
    single_pe_max_time=100.0,            # ns
    single_pe_reference_charge=2.652e-13,  # C
    min_voltage=0.0275,                  # V, zero-suppression threshold
    noise=4.0e-4,                        # V
    samples_zs=12,
    adc_conversion=2300.0,               # counts / V
    pedestal=100,
    min_adc=0,
    max_adc=4095,
)

NOVA_ND_APD = APDParams(
    qe=0.85,
    adc_per_pe=1.0,
    excess_noise=2.0,
    noise_pe=1.5,
    threshold_pe=10.0,
    tau_rise=140.0,              # ns
    tau_fall=4500.0,             # ns
    clock_phase=0.0,             # ns
    time_kappa=0.449,
    time_floor=6.09,             # ns
    adc_max=float("inf"),
    adc_max_sigma=0.0,
    sat_recovery=0.0,
    crosstalk=0.0,
)

NOVA_ND_READOUT = Readout(n_samples=8, tick=125.0, dcs_lag=3)

NOVA_TDR_CELL = Cell(width=39.0, depth=66.0, length=3900.0, wall=3.3, fibre_diameter=0.7, looped=True,
                     loop_extra=0.0)

NOVA_CELL_OPTICS = CellOptics(
    yield_per_mev=11.76,
    birks_kb=0.125,              # mm / MeV
    birks_kc=0.0,
    frac_short=0.35,
    atten_short=1000.0,          # mm
    atten_long=7000.0,           # mm
    speed=170.0,                 # mm / ns
    decay=10.0,                  # ns
)

__all__ = ["MU2E_CRV_SIPM", "MU2E_CRV_FRONTEND", "NOVA_ND_APD", "NOVA_ND_READOUT", "NOVA_TDR_CELL",
           "NOVA_CELL_OPTICS"]
