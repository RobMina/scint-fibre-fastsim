"""Fractional membership (``boundary="fractional"``): continuous values whose derivative is the boundary-term one.

In its own CI job (ci.yml), so the pytest jobs keep their 15-minute budget; nightly runs it with the rest. The toy
table, rows and helpers are test_expected_boundary's.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected.table")
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402
from test_expected_boundary import (AVG, CHUNK, DIRS, DTYPES, HT, N_PR, REF_FACTOR, SUBSTEP_MM,  # noqa: E402
                                    ensembles, grazing_rows, nsub_of, per_source, subset, tables)


@pytest.fixture(scope="module")
def case2():
    """Two-fibre rows and their ensembles (no reference derivatives: these tests need the rows only)."""
    rows, ens, sign = ensembles(2, N_PR)
    return None, rows, (ens, sign)


def _scan(et, rows, nsub, boundary, shifts, direction="y"):
    """Light per source [len(shifts), 3, R] and its derivative in a move of the segment start along ``direction``."""
    e = jnp.asarray(DIRS[direction], et.dtype)
    s0 = jnp.asarray(rows["s"], et.dtype)

    def f(a):
        r = dict(rows, s=s0 + a * e, nsub=nsub)
        return EJ.expected_arrivals(et, r, len(nsub), chunk=CHUNK, SB=EJ.capacity(nsub, CHUNK),
                                    boundary=boundary)["source_counts"]

    jvp = jax.jit(lambda a: jax.jvp(f, (a,), (jnp.ones((), et.dtype),)))
    out = [jvp(jnp.asarray(a, et.dtype)) for a in shifts]
    return (np.stack([np.asarray(v, np.float64) for v, _ in out]),
            np.stack([np.asarray(d, np.float64) for _, d in out]))


# rows moved across their crossings: holes, corner arcs and the width planes along y (the width rows along their own
# chords), the strip-end rows along z
SCANS = [("y", ("holes", "corners", "width")), ("z", ("end",))]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("direction, groups", SCANS, ids=[d for d, _ in SCANS])
def test_fractional_values_are_continuous_and_follow_their_derivative(case2, dtype, direction, groups):
    # moved in steps of 1/40 substep over one substep: each step changes every source's fractional value by its
    # derivative times the step (trapezoid), with no jump where a crossing passes a substep midpoint; the substep sum
    # (boundary=True) jumps there by about one substep's light, which a minimiser testing its steps on the value cannot
    # follow; both share the derivative at the start (up to the table read at the crossing times the fraction)
    _, rows, which = case2
    keep = np.isin(which[0], groups)
    r = subset({k: v[keep] for k, v in rows.items()}, 4)
    et = tables(2)[1][dtype]
    nsub = nsub_of(r)
    step = SUBSTEP_MM / 40
    shifts = step * np.arange(41)
    v, d = _scan(et, r, nsub, "fractional", shifts, direction)
    per_substep = v[0].sum(axis=0) / nsub                           # one substep's light, per row (all sources)
    resid = np.abs(np.diff(v, axis=0) - 0.5 * step * (d[1:] + d[:-1])) / per_substep
    assert resid.max() < 1e-2, (dtype, direction, resid.max(axis=(0, 2)))
    vt, dtt = _scan(et, r, nsub, True, shifts, direction)
    if direction == "y":
        jumps = np.abs(np.diff(vt, axis=0) - 0.5 * step * (dtt[1:] + dtt[:-1])) / per_substep
        assert jumps.max() > 0.3, jumps.max(axis=(0, 2))
    np.testing.assert_allclose(d[0], dtt[0], rtol=2e-2, atol=1e-2 * np.abs(dtt[0]).max())


@pytest.mark.parametrize("dtype", DTYPES)
def test_near_tangent_crossings_enter_and_leave(dtype):
    # chords along the width just inside the x > 0 face, entering through one rounded corner and leaving through the
    # other at crossing cosines down to 1e-4 (1e-3 in float32, where a start closer to the face rounds onto it): each
    # crossing's sign comes from its root's order, so against substeps 10 times finer the fractional light (first
    # source) stays within a few tenths of a substep per row, and closer than the substep sum's (that errs by up to
    # half a substep per crossing; a sign that is zero or flipped near tangency would err by as much)
    cos = np.array([1e-4, 1e-3, 4e-3]) if dtype == "float64" else np.array([1e-3, 4e-3])
    rows = grazing_rows(cos, n_dup=2)
    ets = tables(2)[1]
    nsub = nsub_of(rows)
    ref = np.asarray(per_source(ets["float64"], rows, nsub_of(rows, REF_FACTOR), 0.0, boundary=False,
                                chunk=1 << 14), np.float64)[0]
    on = np.asarray(per_source(ets[dtype], rows, nsub, 0.0, boundary=True), np.float64)[0]
    fr = np.asarray(per_source(ets[dtype], rows, nsub, 0.0, boundary="fractional"), np.float64)[0]
    assert np.all(ref > 0) and np.all(np.isfinite(fr)), (dtype, ref, fr)
    unit = ref / nsub                                   # one substep's light per photon
    e_on, e_fr = np.abs(on - ref) / unit, np.abs(fr - ref) / unit
    assert e_fr.max() < 0.3 and e_fr.mean() < 0.5 * e_on.mean(), (dtype, e_fr, e_on)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fractional_quadrature_is_closer_to_the_continuous_model(case2, dtype):
    # per row, the light per photon against substeps 10 times finer (no boundary points): the substep sum errs by up
    # to half a substep per crossing, the fractional sum by much less (the finer reference's own error is a tenth)
    L, rows, which = case2
    keep = np.isin(which[0], ("holes", "corners", "width"))
    r = subset({k: v[keep] for k, v in rows.items()}, 4)
    et = tables(2)[1][dtype]
    ref = np.asarray(per_source(tables(2)[1]["float64"], r, nsub_of(r, REF_FACTOR), 0.0, boundary=False,
                                chunk=1 << 14), np.float64)[0]
    nsub = nsub_of(r)
    mid = np.asarray(per_source(et, r, nsub, 0.0, boundary=True), np.float64)[0]
    frac = np.asarray(per_source(et, r, nsub, 0.0, boundary="fractional"), np.float64)[0]
    e_mid, e_frac = np.abs(mid - ref).mean(), np.abs(frac - ref).mean()
    assert e_frac < 0.35 * e_mid, (dtype, e_frac, e_mid)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fractional_equals_the_substep_sum_without_inner_crossings(dtype):
    # chords through the thickness between the holes, ending on the faces: their only crossings are their ends, where
    # the fraction correction is zero, so values and derivatives are the substep sum's
    rng = np.random.default_rng(17)
    n = 8
    d = np.c_[np.full(n, 2 * HT), rng.normal(0, 0.05, n), rng.normal(0, 4, n)]
    s = np.c_[np.full(n, -HT), rng.uniform(-9.0, 9.0, n) - 0.5 * d[:, 1], rng.uniform(-600, 600, n)]
    t0 = rng.uniform(0, 50, n)
    rows = {"s": s, "d": d, "t0": t0, "t1": t0 + np.linalg.norm(d, axis=1) / 299.79, "beta": np.full(n, 0.99),
            "theta": np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)), "dev": np.ones(n),
            "mu": np.full(n, 2e-4), "avg": np.tile(AVG, (n, 1)), "slot": np.arange(n)}
    et = tables(2)[1][dtype]
    nsub = nsub_of(rows)
    grid = (jnp.zeros(n), jnp.arange(-5.0, 160.0, 1.0))

    def run(boundary, a=0.0):
        r = dict(rows, s=jnp.asarray(rows["s"], dtype) + a, nsub=nsub)
        return EJ.expected_arrivals(et, r, n, grid=grid, chunk=CHUNK, boundary=boundary)

    on, fr = run(True), run("fractional")
    for k in ("counts", "tsum", "hist", "source_counts"):
        np.testing.assert_allclose(np.asarray(fr[k]), np.asarray(on[k]), rtol=1e-12 if dtype == "float64" else 1e-6,
                                   atol=0, err_msg=k)
    jac = {b: np.asarray(jax.jacfwd(lambda a, b=b: run(b, a)["counts"])(jnp.zeros(3, dtype)), np.float64)
           for b in (True, "fractional")}
    np.testing.assert_allclose(jac["fractional"], jac[True], rtol=1e-10 if dtype == "float64" else 1e-5,
                               atol=1e-12 * np.abs(jac[True]).max())
    with pytest.raises(ValueError, match="boundary must be one of"):
        EJ.expected_arrivals(et, dict(rows, nsub=nsub), n, chunk=CHUNK, boundary="frac")
    np.testing.assert_array_equal(np.asarray(run(None)["counts"]), np.asarray(run(False)["counts"]))   # None: False
