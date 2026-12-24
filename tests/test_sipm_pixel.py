"""SiPM pixel model: NumPy reference behaviour, and the JAX twin against it in float32 and float64."""
from __future__ import annotations

import numpy as np
import pytest

from scintfibrefastsim.backends import sipm_pixel as SP

DTYPES = ("float32", "float64")


def _point_map(x=5, y=7, n=40):
    m = np.zeros((n, n))
    m[x, y] = 1.0
    return m


def test_single_photons_fire_with_p_fire():
    cfg = SP.SiPMConfig(cross_talk=0.0, pixel_id="truncate")
    n = 40000
    out = SP.simulate(np.arange(n), np.full(n, 10.0), np.arange(n), np.ones((40, 40)), cfg, np.random.default_rng(1))
    frac_dead = len(cfg.inactive) / 1600
    p = cfg.p_fire(cfg.overvoltage) * (1 - frac_dead)
    assert abs(len(out["pe"]) / n - p) < 5 * np.sqrt(p * (1 - p) / n)
    assert np.allclose(out["pe"], 1.0) and np.allclose(out["charge"], cfg.capacitance * cfg.overvoltage)


def test_dead_pixel_never_fires():
    cfg = SP.SiPMConfig(pixel_id="truncate")
    out = SP.simulate(np.zeros(500, np.int64), np.linspace(0, 1e4, 500), np.arange(500), _point_map(19, 19), cfg,
                      np.random.default_rng(2))
    assert len(out["pe"]) == 0


def test_recovery_after_a_discharge():
    cfg = SP.SiPMConfig(cross_talk=0.0, p1=1.0, p2=1e-9, pixel_id="truncate")   # P_fire = 1 for any v > 0
    dt = 9.0
    out = SP.simulate(np.zeros(2, np.int64), np.array([100.0, 100.0 + dt]), np.arange(2), _point_map(), cfg,
                      np.random.default_rng(3))
    assert np.allclose(out["pe"], [1.0, 1.0 - np.exp(-dt / cfg.time_constant)])


def test_pixel_id_rules_draw_the_same_numbers():
    pmap = np.random.default_rng(0).uniform(size=(40, 40))
    lx, ly = SP.draw_pixels(pmap, 1000, np.random.default_rng(5), "lrint")
    tx, ty = SP.draw_pixels(pmap, 1000, np.random.default_rng(5), "truncate")
    assert np.all((lx - tx >= 0) & (lx - tx <= 1) & (ly - ty >= 0) & (ly - ty <= 1))
    with pytest.raises(ValueError):
        SP.draw_pixels(pmap, 1, np.random.default_rng(5), "round")


def test_crosstalk_raises_the_charge():
    base = SP.SiPMConfig(cross_talk=0.0)
    ct = SP.SiPMConfig(cross_talk=0.2)
    n = 20000
    args = (np.arange(n), np.full(n, 10.0), np.arange(n), np.ones((40, 40)))
    a = SP.simulate(*args, base, np.random.default_rng(4))["pe"].sum()
    b = SP.simulate(*args, ct, np.random.default_rng(4))["pe"].sum()
    m = 4 * (1 - (1 - 0.2) ** 0.25)                                # mean direct cross-talk firings per firing
    assert 0.9 / (1 - m) < b / a < 1.05 / (1 - m)                  # cascade 1 / (1 - m), less edges and dead pixels


def _workload(seed=0, nchan=300):
    rng = np.random.default_rng(seed)
    n_per = rng.integers(1, 80, nchan)
    chan = np.repeat(np.arange(nchan), n_per)
    t = rng.uniform(0, 300, len(chan))
    pmap = np.ones((40, 40))
    pmap[10:30, 10:30] += 3.0
    return chan, t, np.arange(len(chan)), pmap


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twin_matches_numpy_statistically(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    cfg = SP.SiPMConfig(cross_talk=0.1)
    chan, t, ph, pmap = _workload()
    ref = [SP.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(s)) for s in range(3)]
    dev = [SJ.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(s), jax.random.PRNGKey(s), dtype=dtype)
           for s in range(3)]
    for k in ("time", "charge", "pe"):
        assert dev[0][k].dtype == np.float64                      # host results are float64 in both modes
    n_ref = np.mean([len(r["pe"]) for r in ref])
    n_dev = np.mean([len(r["pe"]) for r in dev])
    assert abs(n_dev / n_ref - 1) < 4 / np.sqrt(3 * n_ref)
    pe_ref = np.mean([r["pe"].sum() for r in ref])
    pe_dev = np.mean([r["pe"].sum() for r in dev])
    assert abs(pe_dev / pe_ref - 1) < 5 * np.sqrt(2 / (3 * n_ref))     # two independent 3-run means
    assert np.all(np.diff(dev[0]["chan"]) >= 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_twin_is_deterministic_and_exact_on_recovery(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    chan, t, ph, pmap = _workload(1, 50)
    cfg = SP.SiPMConfig()
    a = SJ.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(3), dtype=dtype)
    b = SJ.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(3), dtype=dtype)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    cfg = SP.SiPMConfig(cross_talk=0.0, p1=1.0, p2=1e-9, pixel_id="truncate")
    dt = 9.0
    out = SJ.simulate(np.zeros(2, np.int64), np.array([100.0, 100.0 + dt]), np.arange(2), _point_map(), cfg,
                      np.random.default_rng(0), jax.random.PRNGKey(0), dtype=dtype)
    tol = 1e-6 if dtype == "float32" else 1e-14
    assert np.allclose(out["pe"], [1.0, 1.0 - np.exp(-dt / cfg.time_constant)], rtol=tol, atol=tol)


def test_float32_and_float64_agree_statistically():
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    chan, t, ph, pmap = _workload(2)
    cfg = SP.SiPMConfig()
    r = {d: SJ.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(9), dtype=d)
         for d in DTYPES}
    n = len(r["float64"]["pe"])
    assert abs(len(r["float32"]["pe"]) / n - 1) < 4 / np.sqrt(n)
    assert abs(r["float32"]["pe"].sum() / r["float64"]["pe"].sum() - 1) < 4 / np.sqrt(n)   # other draws, same law


def test_jax_twin_refuses_what_it_does_not_cover():
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    args = (np.zeros(1, np.int64), np.zeros(1), np.zeros(1, np.int64), np.ones((40, 40)))
    with pytest.raises(NotImplementedError):
        SJ.simulate(*args, SP.SiPMConfig(trap0_prob=0.1), np.random.default_rng(0), jax.random.PRNGKey(0))
    with pytest.raises(ValueError):
        SJ.simulate(*args, SP.SiPMConfig(thermal_rate=1e-3), np.random.default_rng(0), jax.random.PRNGKey(0))
    with pytest.raises(ValueError):
        SJ.simulate(*args, SP.SiPMConfig(), np.random.default_rng(0), jax.random.PRNGKey(0), dtype="float16")


@pytest.mark.parametrize("dtype", DTYPES)
def test_thermal_noise_on_device(dtype):
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    cfg = SP.SiPMConfig(thermal_rate=1e-3, cross_talk=0.0)
    chans = np.arange(200)
    out = SJ.simulate(np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64), np.ones((40, 40)), cfg,
                      np.random.default_rng(1), jax.random.PRNGKey(1), t_end=1000.0, thermal_chans=chans, dtype=dtype)
    expect = 1e-3 * 1000.0 * len(chans) * (1 - len(cfg.inactive) / 1600)   # rate is of firings, dead pixels excluded
    assert abs(len(out["pe"]) - expect) < 5 * np.sqrt(expect)
    assert np.all(out["photon"] == -1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_stream_split_equals_single_table(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    cfg = SP.SiPMConfig()
    rng = np.random.default_rng(3)
    pmap = np.zeros((40, 40))
    pmap[18:22, 18:22] = 1.0                       # a narrow map piles photons onto few pixels: long streams
    pmap[5:35, 5:35] += 1e-3
    n_per = np.r_[rng.integers(1, 40, 30), [900]]
    slot = np.repeat(np.arange(len(n_per)), n_per)
    t = rng.uniform(0, 200, len(slot))
    n = len(slot)
    NB, Ms, Ntot, q_ct = SJ.device_buckets(n, cfg)
    args = (jnp.asarray(np.pad(slot, (0, NB - n))), jnp.asarray(np.pad(t, (0, NB - n))), jnp.arange(NB) < n,
            jax.random.PRNGKey(7), SJ.photon_cdf(pmap, dtype), pmap.shape[1], jnp.asarray(SJ.dead_mask(cfg)), q_ct,
            cfg.overvoltage, cfg.time_constant, cfg.p1, cfg.p2, cfg.capacitance, NB, *Ms, Ntot)
    spl = SJ.device_sipm(*args, 8, 256, 4096, 40, 40, dtype=dtype)
    assert int(spl["n_long_streams"]) > 0 and not bool(spl["overflow"])
    L = 1 << (int(spl["max_long_stream"]) - 1).bit_length()
    ref = SJ.device_sipm(*args, L, 1, 1, 40, 40, dtype=dtype)
    assert np.asarray(ref["charge"]).dtype == np.dtype(dtype)
    for k in ("fired", "charge", "pe", "time", "root"):
        assert np.array_equal(np.asarray(ref[k]), np.asarray(spl[k])), k
    small = SJ.device_sipm(*args, 8, 256, 16, 40, 40, dtype=dtype)
    assert bool(small["stream_overflow"])
    r = SJ.run_device_sipm(args, cfg, dtype=dtype, tables=(8, 256, 16))     # retried with measured buckets
    assert not bool(r["overflow"])
    for k in ("fired", "charge", "pe"):
        assert np.array_equal(np.asarray(ref[k]), np.asarray(r[k])), k


def _device_args(SJ, jnp, jax, slot, t, pmap, cfg, dtype, seed):
    n = len(slot)
    NB, Ms, Ntot, q_ct = SJ.device_buckets(n, cfg)
    return (jnp.asarray(np.pad(slot, (0, NB - n))), jnp.asarray(np.pad(t, (0, NB - n))), jnp.arange(NB) < n,
            jax.random.PRNGKey(seed), SJ.photon_cdf(pmap, dtype), pmap.shape[1], jnp.asarray(SJ.dead_mask(cfg)), q_ct,
            cfg.overvoltage, cfg.time_constant, cfg.p1, cfg.p2, cfg.capacitance, NB, *Ms, Ntot)


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_recovery_equals_the_pixel_model_when_no_pixel_is_hit_twice(dtype):
    """recovery=False (approximation): with one photon per SiPM and no cross-talk no pixel is hit twice, so every
    output equals the pixel model's, bit for bit (same draws; dead pixels still never fire)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    cfg = SP.SiPMConfig(cross_talk=0.0)
    n = 3000
    rng = np.random.default_rng(5)
    args = _device_args(SJ, jnp, jax, np.arange(n), rng.uniform(0, 300, n), np.ones((40, 40)), cfg, dtype, 11)
    ref = SJ.device_sipm(*args, SJ.STREAM_L, SJ.LONG_SL, SJ.LONG_LL, 40, 40, dtype=dtype)
    nr = SJ.device_sipm(*args, SJ.STREAM_L, SJ.LONG_SL, SJ.LONG_LL, 40, 40, recovery=False, dtype=dtype)
    assert np.asarray(nr["charge"]).dtype == np.dtype(dtype)
    f = np.asarray(ref["fired"])
    p = cfg.p_fire(cfg.overvoltage) * (1 - len(cfg.inactive) / 1600)
    assert abs(f.sum() / n - p) < 5 * np.sqrt(p * (1 - p) / n)
    for k in ("fired", "slot", "time", "root"):
        assert np.array_equal(np.asarray(ref[k]), np.asarray(nr[k])), k
    for k in ("charge", "pe"):
        assert np.array_equal(np.asarray(ref[k])[f], np.asarray(nr[k])[f]), k
    assert not bool(nr["overflow"]) and int(nr["n_long_streams"]) == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_recovery_fires_every_hit_the_pixel_model_fires(dtype):
    """recovery=False on a shared-pixel workload with cross-talk: from the same draws, every hit the pixel model fires
    fires too (p_fire(overvoltage) >= p_fire(recovered voltage), so the active set only grows), each fired hit is one
    full PE, and the extra charge is small at this occupancy."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    cfg = SP.SiPMConfig(cross_talk=0.1)
    chan, t, _, pmap = _workload(4)
    args = _device_args(SJ, jnp, jax, chan, t, pmap, cfg, dtype, 13)
    ref = SJ.device_sipm(*args, SJ.STREAM_L, SJ.LONG_SL, SJ.LONG_LL, 40, 40, dtype=dtype)
    nr = SJ.device_sipm(*args, SJ.STREAM_L, SJ.LONG_SL, SJ.LONG_LL, 40, 40, recovery=False, dtype=dtype)
    assert not bool(ref["overflow"]) and not bool(nr["overflow"])
    fr, fn = np.asarray(ref["fired"]), np.asarray(nr["fired"])
    assert np.all(fn[fr])
    assert np.allclose(np.asarray(nr["pe"])[fn], 1.0)
    pr, pn = np.asarray(ref["pe"])[fr].sum(), np.asarray(nr["pe"])[fn].sum()
    assert pr > 1000 and 1.0 <= pn / pr < 1.1, (pr, pn)


def test_no_recovery_reaches_the_kernel_through_run_and_simulate():
    """simulate(recovery=False) hands recovery=False to its run hook; run_device_sipm hands it to its device hook
    (and nothing when recovery is on, so the default call is unchanged)."""
    jax = pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    seen = []

    def device(*args, pixel_override=None, **kw):
        seen.append(kw)
        return {"stream_overflow": False}

    SJ.run_device_sipm(("a",), SP.SiPMConfig(), recovery=False, device=device)
    SJ.run_device_sipm(("a",), SP.SiPMConfig(), device=device)
    assert seen == [{"recovery": False}, {}]
    got = []

    def run(args, cfg, **kw):
        got.append(kw)
        return SJ.run_device_sipm(args, cfg, **kw)

    chan, t, ph, pmap = _workload(6, 20)
    cfg = SP.SiPMConfig()
    a = SJ.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(2), run=run, recovery=False)
    assert got and all(k == {"recovery": False} for k in got)
    assert np.allclose(a["pe"], 1.0) and len(a["pe"]) > 0


def test_backend_runs_the_pixel_model():
    from scintfibrefastsim.backends import Arrival, bind_sipm_pixel
    out = bind_sipm_pixel().detect([Arrival(time_ns=10.0 + i, channel=i % 3, energy_eV=2.5) for i in range(300)],
                                   seed=2)
    assert out["backend"] == "mu2e_sipm" and 100 < out["n_pe"] < 300


def test_run_device_sipm_device_hook_and_retry():
    """A caller's own kernel (dtype already bound) gets the same call twice on a stream overflow, the retry
    with measured buckets, the pixel override passed through, and only the pixel_id keyword it needs."""
    pytest.importorskip("jax")
    from scintfibrefastsim.backends import sipm_pixel_jax as SJ
    seen = []
    override = object()

    def device(*args, pixel_override=None, **kw):
        seen.append((args, pixel_override, kw))
        return {"stream_overflow": len(seen) == 1, "n_long_streams": 2, "max_long_stream": 65}

    SJ.run_device_sipm(("a",), SP.SiPMConfig(pixel_id="truncate"), pixel_override=override, device=device)
    assert [s[2] for s in seen] == [{"truncate": True}, {"truncate": True}]
    assert all(s[1] is override for s in seen)
    assert seen[0][0][:4] == ("a", SJ.STREAM_L, SJ.LONG_SL, SJ.LONG_LL)
    assert seen[1][0][:4] == ("a", SJ.STREAM_L, SJ.bucket(2, SJ.LONG_SL), SJ.bucket(65, SJ.LONG_LL))
    seen.clear()
    SJ.run_device_sipm(("a",), SP.SiPMConfig(), device=device)
    assert [s[2] for s in seen] == [{}, {}]
    with pytest.raises(ValueError, match="pixel_id"):
        SJ.run_device_sipm(("a",), SP.SiPMConfig(pixel_id="round"), device=device)


def test_photon_map_wider_than_the_pixel_grid_is_refused():
    cfg = SP.SiPMConfig(n_pixels_x=20, n_pixels_y=20)
    with pytest.raises(ValueError, match="photon map"):
        SP.simulate(np.zeros(3, np.int64), np.zeros(3), np.arange(3), np.ones((40, 40)), cfg, np.random.default_rng(1))
    SP.check_map(np.ones((20, 20)), cfg)
    with pytest.raises(ValueError, match="photon map"):
        SP.check_map(np.ones(40), SP.SiPMConfig())
