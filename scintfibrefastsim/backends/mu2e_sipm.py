"""Mu2e CRV SiPM backend over the pixel model of ``sipm_pixel`` (moved here from ``crvfastsim.response.sipm``).

The configuration defaults to the named preset ``presets.MU2E_CRV_SIPM`` (a copy). The crvfastsim binders
(``bind_crvfastsim_sipm``, ``bind_crvfastsim_sipm_synthetic``) are deprecated: they move to the experiment layer
(``crvfastsim.response.sipm`` in mu2e-fastsim) and are removed here in the next release.

By default ``detect`` runs ``sipm_pixel.simulate`` with a photon map you pass; an injected ``simulate`` with the same
signature (for example a mu2e-fastsim build of it) still works.

Core fibre-end ``Arrival`` values are *optical* arrivals (after transport, before
photosensor PDE). ``detect`` does not apply a separate ``pde_peak`` scale: the
injected ``simulate`` (stock MakeCrvSiPMCharges) already draws per-pixel firing.
``Arrival.energy_eV`` is carried for provenance only; stock simulate does not use it.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Callable

import numpy as np

from . import sipm_pixel
from .base import Arrival
from .sipm_pixel import SiPMConfig

# Signature of sipm_pixel.simulate
SimulateFn = Callable[..., dict]

# Former stand-in for crvfastsim's SiPMConfig: now the pixel model's own configuration.
SiPMConfigView = SiPMConfig


class Mu2eSiPMBackend:
    """SiPM pixel response for Mu2e CRV.

    Construct with a ``photon_map`` (``[nx, ny]`` weights; ``uniform_photon_map()`` for a flat one) to run
    ``sipm_pixel.simulate``, or inject another ``simulate`` with that signature.

    ``config`` must be a full config (default: a copy of ``presets.MU2E_CRV_SIPM``).
    """

    name = "mu2e_sipm"
    sensor_kind = "sipm"

    def __init__(
        self,
        *,
        simulate: SimulateFn | None = None,
        photon_map: Any = None,
        config: Any = None,
        t_end: float = 1e5,
    ):
        injected = simulate is not None
        self._simulate = simulate if injected else sipm_pixel.simulate
        self._photon_map = photon_map
        if config is None:
            from ..presets import MU2E_CRV_SIPM
            config = dataclasses.replace(MU2E_CRV_SIPM)
        self._config = config
        self.t_end = float(t_end)
        self._require_simulate_config_fields()

    def _require_simulate_config_fields(self) -> None:
        """Fail closed if simulate would see a truncated config."""
        required = (
            "inactive", "trap0_prob", "trap1_prob", "trap0_lifetime", "trap1_lifetime",
            "overvoltage", "time_constant", "capacitance", "cross_talk", "thermal_rate",
            "n_pixels_x", "n_pixels_y", "pixel_id", "p_fire",
        )
        missing = [k for k in required if not hasattr(self._config, k)]
        if missing:
            raise TypeError(
                "SiPM config is missing fields required by sipm_pixel.simulate: "
                + ", ".join(missing)
            )

    @property
    def bound(self) -> bool:
        return self._simulate is not None and self._photon_map is not None

    def detect(self, arrivals: list[Arrival], *, seed: int = 1) -> dict:
        if not self.bound:
            raise NotImplementedError(
                "Mu2e SiPM backend is unbound: pass photon_map= (e.g. uniform_photon_map()), "
                "or call bind_sipm_pixel() / bind_crvfastsim_sipm()"
            )
        if not arrivals:
            return {"n_pe": 0.0, "backend": self.name, "n_charges": 0}
        chan = np.asarray([a.channel for a in arrivals], dtype=np.int64)
        time = np.asarray([a.time_ns for a in arrivals], dtype=float)
        # carried id into sipm.simulate's photon column (not a physics index)
        photon = np.arange(len(arrivals), dtype=np.int64)
        rng = np.random.default_rng(int(seed))
        out = self._simulate(
            chan, time, photon, self._photon_map, self._config, rng, t_end=self.t_end,
        )
        pe = np.asarray(out["pe"], dtype=float)
        return {
            "n_pe": float(pe.sum()),
            "backend": self.name,
            "n_charges": int(pe.size),
            "chan": out["chan"],
            "time": out["time"],
            "pe": pe,
            "charge": out["charge"],
        }


def bind_sipm_pixel(photon_map=None, config=None, **kwargs: Any) -> Mu2eSiPMBackend:
    """The backend over this package's pixel model; ``photon_map`` defaults to ``uniform_photon_map()``."""
    pmap = uniform_photon_map() if photon_map is None else photon_map
    return Mu2eSiPMBackend(photon_map=pmap, config=config, **kwargs)


def _deprecated_binder(name: str) -> None:
    warnings.warn(
        f"scintfibrefastsim.backends.{name} is deprecated and will be removed in the next release; "
        f"use crvfastsim.response.sipm.{name} (mu2e-fastsim), or bind_sipm_pixel(photon_map, config) here.",
        DeprecationWarning, stacklevel=3)


def bind_crvfastsim_sipm(
    *,
    sipm_module: Any = None,
    photon_map: Any = None,
    config: Any = None,
    **kwargs: Any,
) -> Mu2eSiPMBackend:
    """Bind ``crvfastsim.response.sipm`` into a ``Mu2eSiPMBackend``. Deprecated (moves to the experiment layer).

    Imports crvfastsim only when ``sipm_module`` is omitted. ``photon_map`` defaults
    to ``sipm_module.photon_map()`` (needs ``$CRVFS_LOOKUP_DIR`` / Mu2e inputs).
    Pass ``photon_map=uniform_photon_map()`` for a public synthetic map (no Mu2e inputs).
    """
    _deprecated_binder("bind_crvfastsim_sipm")
    return _bind_crvfastsim_sipm(sipm_module=sipm_module, photon_map=photon_map, config=config, **kwargs)


def _bind_crvfastsim_sipm(*, sipm_module=None, photon_map=None, config=None, **kwargs):
    if sipm_module is None:
        from crvfastsim.response import sipm as sipm_module  # type: ignore
    if config is None:
        config = sipm_module.SiPMConfig()
    if photon_map is None:
        photon_map = sipm_module.photon_map()
    return Mu2eSiPMBackend(
        simulate=sipm_module.simulate,
        photon_map=photon_map,
        config=config,
        **kwargs,
    )


def uniform_photon_map(n: int = 40) -> np.ndarray:
    """Public synthetic fibre photon map (flat); for bind smokes without Mu2e inputs."""
    return np.ones((int(n), int(n)), dtype=float)


def bind_crvfastsim_sipm_synthetic(
    *,
    sipm_module: Any = None,
    n: int = 40,
    **kwargs: Any,
) -> Mu2eSiPMBackend:
    """Bind real ``sipm.simulate`` with a uniform public photon map (no CRVFS_LOOKUP_DIR). Deprecated (moves to the
    experiment layer)."""
    _deprecated_binder("bind_crvfastsim_sipm_synthetic")
    if sipm_module is None:
        from crvfastsim.response import sipm as sipm_module  # type: ignore
    cfg = kwargs.pop("config", None)
    if cfg is None:
        cfg = sipm_module.SiPMConfig(
            pixel_id="truncate", thermal_rate=0.0, trap0_prob=0.0, trap1_prob=0.0,
        )
    return _bind_crvfastsim_sipm(
        sipm_module=sipm_module,
        photon_map=uniform_photon_map(n),
        config=cfg,
        **kwargs,
    )
