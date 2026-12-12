"""Experiment photosensor backends over the shared fibre/WLS core.

The core transport scores arrivals at fibre-end faces. Backends turn those
arrivals into experiment digi (Mu2e SiPM pixel response, NOvA APD + FEB). Offline
table formats stay in the experiment adapters that depend on this package.

Stochastic SiPM chain (NumPy references here; JAX twins in ``sipm_pixel_jax`` and ``waveform_jax``, imported on
demand): ``sipm_pixel`` (pixelated SiPM: recovery, cross-talk, thermal noise, afterpulses) and ``waveform``
(single-PE-template waveforms, noise, zero suppression, ADC). ``noise``: a data-driven model of noise pulses
(dark counts, cross-talk, electronics) fitted on reco pulses and resampled per event (NumPy). Pulse finding on the
digitised waveforms: ``pulses`` (peak search, fit window, Gumbel shape; JAX twin ``pulses_jax``).
"""

from .base import Arrival, PhotosensorBackend
from .mu2e_sipm import (
    Mu2eSiPMBackend,
    SiPMConfigView,
    bind_crvfastsim_sipm,
    bind_crvfastsim_sipm_synthetic,
    bind_sipm_pixel,
    uniform_photon_map,
)
from .sipm_pixel import SiPMConfig
from .waveform import FrontEndConfig
from .nova_apd import NOVA_APD, NOVA_ND_READOUT, APDParams, NovaAPDBackend, Readout

__all__ = [
    "Arrival",
    "PhotosensorBackend",
    "Mu2eSiPMBackend",
    "SiPMConfigView",
    "bind_crvfastsim_sipm",
    "bind_crvfastsim_sipm_synthetic",
    "bind_sipm_pixel",
    "SiPMConfig",
    "FrontEndConfig",
    "uniform_photon_map",
    "NovaAPDBackend",
    "APDParams",
    "Readout",
    "NOVA_APD",
    "NOVA_ND_READOUT",
]
