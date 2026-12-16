"""Named presets hold exactly the former class defaults; implicit Mu2e defaults warn; the crvfastsim binders are
deprecated re-exports."""
from __future__ import annotations

import dataclasses
import math
import types
import warnings

import numpy as np
import pytest

from scintfibrefastsim import presets
from scintfibrefastsim.backends import nova_apd, sipm_pixel, waveform
from scintfibrefastsim.backends import mu2e_sipm
from scintfibrefastsim.geometry import cell as geocell
from scintfibrefastsim.response import cell as respcell

# The class defaults of scint-fibre-fastsim 0.1.6 (ce0429d0), written out: each preset must equal these, field by field.
OLD_SIPM = dict(n_pixels_x=40, n_pixels_y=40, overvoltage=3.0, time_constant=13.3, capacitance=8.84e-14, p1=0.607,
                p2=2.7, cross_talk=0.04, thermal_rate=0.0, trap0_prob=0.0, trap1_prob=0.0, trap0_lifetime=5.0,
                trap1_lifetime=50.0, inactive=tuple((x, y) for x in range(18, 22) for y in range(18, 22)),
                pixel_id="lrint")
OLD_FRONTEND = dict(single_pe_precision=0.5, single_pe_stretch=1.047, single_pe_max_time=100.0,
                    single_pe_reference_charge=2.652e-13, min_voltage=0.0275, noise=4.0e-4, samples_zs=12,
                    adc_conversion=2300.0, pedestal=100, min_adc=0, max_adc=4095, lead_periods=1, cluster_gap=None,
                    window_prefilter=False, end_cap_samples=None, template_lockstep=False)
OLD_APD = dict(qe=0.85, adc_per_pe=1.0, excess_noise=2.0, noise_pe=1.5, threshold_pe=10.0, tau_rise=140.0,
               tau_fall=4500.0, clock_phase=0.0, time_kappa=0.449, time_floor=6.09, adc_max=math.inf,
               adc_max_sigma=0.0, sat_recovery=0.0, crosstalk=0.0)
OLD_READOUT = dict(n_samples=8, tick=125.0, dcs_lag=3)
OLD_CELL = dict(width=39.0, depth=66.0, length=3900.0, wall=3.3, fibre_diameter=0.7, looped=True, loop_extra=0.0)
OLD_OPTICS = dict(yield_per_mev=11.76, birks_kb=0.125, birks_kc=0.0, frac_short=0.35, atten_short=1000.0,
                  atten_long=7000.0, speed=170.0, decay=10.0)


def _fields(obj):
    return obj._asdict() if hasattr(obj, "_asdict") else dataclasses.asdict(obj)


def _same(a, b):
    """Equal values of the same type (no int/float or tuple/list coercion)."""
    return type(a) is type(b) and a == b


CASES = [
    ("MU2E_CRV_SIPM", OLD_SIPM, sipm_pixel.SiPMConfig),
    ("MU2E_CRV_FRONTEND", OLD_FRONTEND, waveform.FrontEndConfig),
    ("NOVA_ND_APD", OLD_APD, nova_apd.APDParams),
    ("NOVA_ND_READOUT", OLD_READOUT, nova_apd.Readout),
    ("NOVA_TDR_CELL", OLD_CELL, geocell.Cell),
    ("NOVA_CELL_OPTICS", OLD_OPTICS, respcell.CellOptics),
]


@pytest.mark.parametrize("name,old,cls", CASES, ids=[c[0] for c in CASES])
def test_preset_equals_old_defaults_field_by_field(name, old, cls):
    p = getattr(presets, name)
    assert isinstance(p, cls)
    got = _fields(p)
    assert list(got) == list(old), "field set or order changed"
    for k, v in old.items():
        assert _same(got[k], v), (name, k, got[k], v)


@pytest.mark.parametrize("name,old,cls", CASES, ids=[c[0] for c in CASES])
def test_preset_equals_the_class_defaults(name, old, cls):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        default = cls()
    assert getattr(presets, name) == default
    for k, v in _fields(default).items():
        assert _same(_fields(getattr(presets, name))[k], v), (name, k)


def test_former_module_constants_are_unchanged():
    assert presets.NOVA_ND_APD == nova_apd.NOVA_APD
    assert presets.NOVA_ND_READOUT == nova_apd.NOVA_ND_READOUT
    assert presets.NOVA_CELL_OPTICS == respcell.NOVA_CELL_OPTICS
    assert presets.NOVA_TDR_CELL == geocell.nova_cell_tdr()


@pytest.mark.parametrize("cls,preset", [(sipm_pixel.SiPMConfig, "MU2E_CRV_SIPM"),
                                        (waveform.FrontEndConfig, "MU2E_CRV_FRONTEND")])
def test_implicit_mu2e_defaults_warn_and_name_the_preset(cls, preset):
    with pytest.warns(DeprecationWarning, match=preset):
        cls()
    first = cls.__deprecated_default_fields__[0]
    with pytest.warns(DeprecationWarning, match="implicit experiment defaults"):
        cls(**{first: _fields(getattr(presets, preset))[first]})


@pytest.mark.parametrize("preset", ["MU2E_CRV_SIPM", "MU2E_CRV_FRONTEND"])
def test_copy_and_pickle_do_not_warn(preset):
    import copy
    import pickle
    p = getattr(presets, preset)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert copy.copy(p) == copy.deepcopy(p) == pickle.loads(pickle.dumps(p)) == p


@pytest.mark.parametrize("cls,preset", [(sipm_pixel.SiPMConfig, "MU2E_CRV_SIPM"),
                                        (waveform.FrontEndConfig, "MU2E_CRV_FRONTEND")])
def test_named_or_full_construction_does_not_warn(cls, preset):
    p = getattr(presets, preset)
    full = {k: v for k, v in _fields(p).items() if k in cls.__deprecated_default_fields__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = cls(**full)                                   # every experiment-valued field given; options default
        b = dataclasses.replace(p)
        c = dataclasses.replace(p, **{cls.__deprecated_default_fields__[1]: full[cls.__deprecated_default_fields__[1]]})
        positional = cls(*[_fields(p)[f.name] for f in dataclasses.fields(cls)])
    assert a == b == c == positional == p


def test_replace_of_a_preset_changes_only_the_named_field():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = dataclasses.replace(presets.MU2E_CRV_SIPM, thermal_rate=1e-4)
    assert cfg.thermal_rate == 1e-4 and presets.MU2E_CRV_SIPM.thermal_rate == 0.0
    assert {k: v for k, v in dataclasses.asdict(cfg).items() if k != "thermal_rate"} == \
        {k: v for k, v in OLD_SIPM.items() if k != "thermal_rate"}


def test_mu2e_backend_defaults_to_a_copy_of_the_preset_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        be = mu2e_sipm.Mu2eSiPMBackend(photon_map=mu2e_sipm.uniform_photon_map())
        be2 = mu2e_sipm.bind_sipm_pixel()
    assert be._config == presets.MU2E_CRV_SIPM and be._config is not presets.MU2E_CRV_SIPM
    assert be2._config == presets.MU2E_CRV_SIPM


def _stub_sipm_module():
    def simulate(chan, time, photon, pmap, cfg, rng, t_end=1e5):
        return {"chan": chan, "time": time, "pe": np.ones(len(chan)), "charge": np.ones(len(chan))}

    def config(**kw):
        return dataclasses.replace(presets.MU2E_CRV_SIPM, **kw)

    return types.SimpleNamespace(simulate=simulate, SiPMConfig=config, photon_map=mu2e_sipm.uniform_photon_map)


@pytest.mark.parametrize("name", ["bind_crvfastsim_sipm", "bind_crvfastsim_sipm_synthetic"])
def test_crvfastsim_binders_are_deprecated_but_still_bind(name):
    fn = getattr(mu2e_sipm, name)
    with pytest.warns(DeprecationWarning, match=f"crvfastsim.response.sipm.{name}"):
        be = fn(sipm_module=_stub_sipm_module())
    assert isinstance(be, mu2e_sipm.Mu2eSiPMBackend) and be.bound
    from scintfibrefastsim import backends
    assert getattr(backends, name) is fn                 # still exported for one release
