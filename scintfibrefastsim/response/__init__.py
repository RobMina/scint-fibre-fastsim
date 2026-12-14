"""Optical response for fast simulation, from energy deposits to photons at the photodetector: expected
(deterministic, differentiable; ``cell``; expected PE along chords from a photon-arrival lookup table: ``optics``,
JAX twin ``optics_jax`` imported on demand) and
stochastic (photon arrivals drawn from tabulated strip transport;
``arrivals``, JAX twin ``arrivals_jax`` imported on demand). Photosensors are in ``scintfibrefastsim.backends``.
"""

from .cell import (
    NOVA_CELL_OPTICS,
    CellOptics,
    CellTable,
    attenuation,
    birks,
    fibre_transport,
    light,
    lookup,
    tabulate,
)
from .arrivals import PhotonTable, SourceTable

__all__ = [
    "NOVA_CELL_OPTICS", "CellOptics", "CellTable", "attenuation", "birks", "fibre_transport", "light", "lookup",
    "tabulate", "PhotonTable", "SourceTable",
]
