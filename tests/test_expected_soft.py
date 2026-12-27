"""Soft membership (``boundary="soft"``): smooth values and derivatives, the hard model's light as the width shrinks.

In the boundary-modes CI job with test_expected_fractional (ci.yml). Rows run across the whole strip and a millimetre
past it (the soft edge is sampled in full); the reference is the fractional substep sum on substeps 10 times finer
(its own error is second order in the substep). The toy table and constants are test_expected_boundary's.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected.table")
import jax.numpy as jnp  # noqa: E402

from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402
from test_expected_boundary import (AVG, DTYPES, FSEP, HRY, HT, HW, REF_FACTOR, nsub_of,  # noqa: E402
                                    per_source, tables)

PAD = 1.0                               # mm past the strip on both sides (>= 5 soft widths)


def rows_across(axis, offsets, z=(-300.0, 250.0)):
    """Rows across the thickness (``axis`` "x", at the given y) or the width ("y", at the given x), each at the
    z values ``z``, from PAD outside one face to PAD outside the other."""
    off = np.repeat(np.asarray(offsets, np.float64), len(z))
    zz = np.tile(np.asarray(z, np.float64), len(offsets))
    n = len(off)
    if axis == "x":
        s = np.c_[np.full(n, -HT - PAD), off, zz]
        d = np.tile([2 * (HT + PAD), 0.0, 0.0], (n, 1))
    else:
        s = np.c_[off, np.full(n, -HW - PAD), zz]
        d = np.tile([0.0, 2 * (HW + PAD), 0.0], (n, 1))
    t0 = np.zeros(n)
    return {"s": s, "d": d, "t0": t0, "t1": t0 + 0.2, "beta": np.full(n, 0.99), "theta": np.full(n, np.pi / 2),
            "dev": np.ones(n), "mu": np.full(n, 2e-4), "avg": np.tile(AVG, (n, 1)), "slot": np.arange(n)}


def norm_of(rows, nsub):
    """E[photons per substep] x nsub of the scintillation [R] (host values: outside any trace)."""
    return np.asarray(EJ.expected_per_substep(jnp.asarray(rows["avg"][:, 0], jnp.float64), nsub)) * nsub


def light(et, rows, nsub, boundary, w=EJ.SOFT_WIDTH_MM, shift=None, norm=None):
    """Scintillation per photon [R] (counts over E[photons per substep] x nsub), so substep counts compare; ``shift``
    [3] moves every row's start; ``norm``: :func:`norm_of` (computed here by default, so pass it under jit)."""
    s = jnp.asarray(rows["s"], et.dtype)
    if shift is not None:
        s = s + shift
    o = EJ.expected_arrivals(et, dict(rows, s=s, nsub=nsub), len(nsub), chunk=1 << 12,
                             SB=EJ.capacity(nsub, 1 << 12), boundary=boundary, soft_width=w)
    norm = norm_of(rows, nsub) if norm is None else norm
    return o["source_counts"][0] / jnp.asarray(norm, o["source_counts"].dtype)


def reference(rows):
    nsub = nsub_of(rows, REF_FACTOR)
    return np.asarray(light(tables(2)[1]["float64"], rows, nsub, "fractional"), np.float64)


@pytest.mark.parametrize("dtype", DTYPES)
def test_soft_light_tends_to_the_hard_models_as_the_width_shrinks(dtype):
    # across the width through both holes, beside them, and through the corner arcs: the blur of curved boundaries
    # falls with the width (about w^2 per crossing: the curvature of the boundary and, for the holes, of the
    # approximate distance (F - 1) / |grad F| along the row). Not a row along a face within a few widths of it: its
    # whole length sits in the soft edge (0.34 mm inside the face at w = 0.15 mm loses 9 % of the light)
    rows = rows_across("y", [0.0, 1.2, 1.9, 3.0, 8.5])
    ref = reference(rows)
    nsub = nsub_of(rows)
    unit = ref / nsub                                       # one substep's light per photon
    et = tables(2)[1][dtype]
    err = {w: np.abs(np.asarray(light(et, rows, nsub, "soft", w), np.float64) - ref) / unit for w in (0.3, 0.15)}
    assert err[0.15].mean() < 0.5 * err[0.3].mean() and err[0.15].mean() < 2.0, (dtype, err)


@pytest.mark.parametrize("dtype", DTYPES)
def test_soft_light_does_not_shift_plane_faces(dtype):
    # across the thickness away from the holes and the corners: two plane faces, whose soft edge holds the hard light
    # to second order (the table's slope across the edge), well under a tenth of a substep
    rows = rows_across("x", [-20.0, -5.0, 5.0, 20.0])
    ref = reference(rows)
    nsub = nsub_of(rows)
    soft = np.asarray(light(tables(2)[1][dtype], rows, nsub, "soft"), np.float64)
    err = np.abs(soft - ref) / (ref / nsub)
    assert err.max() < 0.1, (dtype, err)


@pytest.mark.parametrize("dtype", DTYPES)
def test_soft_derivatives_follow_differences_through_tangency(dtype):
    # across the thickness at y about the edge of a hole (tangent at 0): the derivative in y is finite and smooth
    # through tangency, where the hard model's grows without bound; float64 against central differences, float32
    # against float64
    y0 = FSEP / 2 + HRY
    rows = rows_across("x", y0 + np.linspace(-0.3, 0.3, 13), z=(100.0,))
    nsub = nsub_of(rows)
    e = jnp.asarray([0.0, 1.0, 0.0])
    norm = norm_of(rows, nsub)

    def jv(dt):
        et = tables(2)[1][dt]
        f = jax.jit(lambda a: light(et, rows, nsub, "soft", shift=a * e.astype(et.dtype), norm=norm))
        return f, np.asarray(jax.jvp(f, (jnp.zeros((), et.dtype),), (jnp.ones((), et.dtype),))[1], np.float64)

    f64, d64 = jv("float64")
    assert np.all(np.isfinite(d64)) and np.abs(d64).max() > 0
    if dtype == "float64":
        h = 1e-3
        fd = (np.asarray(f64(jnp.asarray(h)), np.float64) - np.asarray(f64(jnp.asarray(-h)), np.float64)) / (2 * h)
        np.testing.assert_allclose(d64, fd, rtol=0, atol=1e-4 * np.abs(d64).max())
        return
    _, d32 = jv("float32")
    np.testing.assert_allclose(d32, d64, rtol=0, atol=2e-3 * np.abs(d64).max())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("nf", [1, 2])
def test_soft_fibre_light_through_the_fibre_centres(nf, dtype):
    # across the thickness through each fibre's centre: the distance to the disc's edge is linear along the row there,
    # so the soft disc holds the hard fibre light (to the table's slope across the edge), with one fibre as with two
    # (a union of a disc with itself would add about a soft width per crossing)
    centres = [0.0] if nf == 1 else [-FSEP / 2, FSEP / 2]
    rows = rows_across("x", centres)
    nsub = nsub_of(rows)
    L, ets = tables(nf)
    ref = np.asarray(per_source(ets["float64"], rows, nsub_of(rows, REF_FACTOR), np.zeros(3), boundary="fractional"),
                     np.float64)[2]
    soft = np.asarray(per_source(ets[dtype], rows, nsub, np.zeros(3), boundary="soft"), np.float64)[2]
    assert np.all(ref > 0)
    np.testing.assert_allclose(soft, ref, rtol=0.02)


def test_soft_width_is_checked_and_sets_the_model():
    rows = rows_across("y", [0.0])
    nsub = nsub_of(rows)
    et = tables(2)[1]["float64"]
    for w in (0.0, -0.1, np.inf, np.nan):
        with pytest.raises(ValueError):
            light(et, rows, nsub, "soft", w=w)
    a, b = (np.asarray(light(et, rows, nsub, "soft", w)) for w in (0.1, 0.2))
    assert np.all(np.isfinite(a)) and not np.allclose(a, b, rtol=1e-6)
