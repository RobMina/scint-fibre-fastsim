"""Exact reweighting of recorded photon paths to other optical-model parameters (route R-W).

The transport (transport.py, ``Config.record_capacity`` > 0; run.generate(record=...)) records, for every photon scored
at SiPM 0, what the probability of its path depends on. A photon's path is a sequence of random decisions: how far it
flies before a bulk absorption (competing exponentials in the scintillator, PS+PPO and POPOP, and in the fiber core,
Y11), whether a WLS absorption re-emits (quantum yield), whether the TiO2 coating, the reflector and the SiPM face
reflect, whether the SiPM detects, and the emission delays. The parameters below change only the probabilities of
these decisions, not the paths (photon directions, positions and energies after each decision are drawn from
distributions they do not touch). So a table at parameters theta is the table at the generating point theta0 with
every recorded photon weighted by w = p_theta(path) / p_theta0(path): an unbiased, exactly differentiable estimate
(importance sampling over the recorded paths; photons that died at theta0 contribute nothing and need no record).

Parameters (``PARAMS``; ``generating_params`` gives theta0, a dict passed in part or in full overrides it):

=====================  =========================================================================================
abs_psppo_scale        PS+PPO absorption length (scintillator) x scale, every energy (generating value 1)
abs_popop_scale        POPOP absorption length x scale (1)
y11_scale              Y11 attenuation scale of materials.model: the fiber-tester (long) points scale with it
y11_short_scale        the remaining (Kuraray, short) Y11 points x scale (1)
tio2_scale             materials.model: R_TiO2 = 1 - tio2_scale (1 - R_measured)
refl_reflector         reflector reflectivity (+z; counters with reflector = 1)
refl_mppc              SiPM-face reflectivity
qy_psppo_scale         PS+PPO quantum yields x scale (1); qy_popop_scale, qy_y11_scale likewise
eff_mppc_scale         photon detection efficiency (the eff_mppc table) x scale (1)
scint_decay            scintillation decay time (ns); scint_rise the rise time (the emission time is the sum of
                       exponentials with means scint_decay and 1 / (1 / scint_decay + 1 / scint_rise))
tau_psppo, tau_popop,  WLS decay times (ns)
tau_y11
=====================  =========================================================================================

The first eleven (``WEIGHT_PARAMS``) change the expected counts; the last five (``TIME_PARAMS``) only the arrival times.
Every probability must stay in [0, 1] (a quantum yield or efficiency scaled above 1 is not a probability; nothing
clips). Decisions with probability 0 at theta0 cannot be reweighted (no reflector at theta0: refl_reflector has no
effect). A model built without ``materials.model`` knobs takes y11_scale and tio2_scale as factors relative to its
tables (generating value 1), and its whole Y11 table scales with y11_scale (y11_short_scale then does nothing).

Exactness and the inherited lobe flag: with transport rough_reflection "stale" (the Geant4 behaviour) a photon's rough
fiber/air reflections can use a flag left by the photon before it in the same lane, whose fate depends on the
parameters. The weights are exact given that flag; ``PathRecord.stale_fraction`` is the fraction of records whose
path used it (the records that may carry this residual dependence). With "lobe" or "lambert" the weights are exact.

Arrival times, two ways:

- ``expected`` weights each photon's recorded arrival time, the time parameters entering through the densities of
  its recorded delays (importance weights on the decay and rise draws). Cost O(records).
- ``arrival_density`` integrates the delays analytically: per photon the arrival time is its transit time (recorded
  time minus its delays) plus a sum of independent exponential delays, a phase-type distribution whose CDF is computed
  by uniformization (exact for equal decay times; truncation reported). No importance weights on the time parameters,
  so their changes cost no effective sample size. Cost O(records x edges x terms).

Untrusted records: a record whose path has optical depth above ``max_depth`` at theta0 (sum over its stages of L /
lambda for every absorber; default 50, survival below e^-50) is a path the density says cannot occur, so its density
is not trusted. Its importance weight is held at 1 at every theta (it keeps its theta0 contribution and its weight gets
no gradient; in ``arrival_density`` its delays still follow the time parameters), so one such record cannot overflow a
table. A NaN depth is not trusted either. ``PathRecord.optical_depth`` gives the depths; ``expected`` reports the count
(``untrusted``). Float32 records made before transport.uniforms was clamped below 1 can hold such paths (a uniform of
exactly 1 made a free path NaN, and the step skipped its absorption).

Another table (``target``): ``PathRecord.device(target=model)`` reweights to an optical model whose decision tables
(``TABLES``: absorption lengths, quantum yields, TiO2 reflectivity, detection efficiency) differ from the generating
model's, at the same theta0 knobs and with everything else the same (refractive indices, emission spectra, geometry):
w = p_target,params(path) / p_generating,theta0(path), so the parameters still scale the target's tables. Weights at
theta0 are then not 1; they are the table change. A target value 0 where the generating value is not gives weight 0
to the paths that need it (an absorption length 0 to stages that cross that medium or end in that absorber); the
reverse, a value nonzero where the generating one is 0, is refused (those paths were never generated). The record's
generating model must be registered (with the tables the record holds). Example: the PS+PPO absorption table corrected
from 2.32 to 3.32 eV (materials.CURRENT_PSPPO_CORRECTED) from records of the ``current`` model.

The effective sample size (Kish: (sum w)^2 / sum w^2) says how far from theta0 the estimate stays useful; regenerate
at the fitted point when it drops below the fraction a fit sets.
"""
import dataclasses
import json
import math
from dataclasses import dataclass, field

import numpy as np

import jax
import jax.numpy as jnp

from . import optics
from .optics import G4Vector
from .transport import K_POPOP, K_PSPPO, K_Y11, NE, NT, REC_PHOTON, REC_STAGE, g4_value

WEIGHT_PARAMS = ("abs_psppo_scale", "abs_popop_scale", "y11_scale", "y11_short_scale", "tio2_scale", "refl_reflector",
                 "refl_mppc", "qy_psppo_scale", "qy_popop_scale", "qy_y11_scale", "eff_mppc_scale")
TIME_PARAMS = ("scint_decay", "scint_rise", "tau_psppo", "tau_popop", "tau_y11")
PARAMS = WEIGHT_PARAMS + TIME_PARAMS
TABLES = ("abs_psppo", "abs_popop", "abs_y11", "qy_psppo", "qy_popop", "qy_y11", "refl_tio2", "eff_mppc")
# storage types of the integer fields (the float fields keep the dtype of the run)
_INT_TYPES = dict(lbin=np.int32, nem=np.uint16, nst=np.uint16, nrefl=np.uint16, nsipm=np.uint16, ntio2=np.uint16,
                  kind=np.uint8, stale=np.uint8)
_FLOATS = ("t", "rise", "E", "lsc", "lco", "dly")


def model_params(model):
    """theta of an optics.Model (scale factors 1; y11_scale and tio2_scale from its knobs, else 1)."""
    th = {k: 1.0 for k in WEIGHT_PARAMS}
    th.update(y11_scale=float(model.knob("y11_scale", 1.0)), tio2_scale=float(model.knob("tio2_scale", 1.0)),
              refl_reflector=float(model.refl_reflector), refl_mppc=float(model.refl_mppc),
              scint_decay=float(model.scint_decay), scint_rise=float(model.scint_rise),
              tau_psppo=float(model.tau_psppo), tau_popop=float(model.tau_popop), tau_y11=float(model.tau_y11))
    return th


@dataclass(eq=False)
class PathRecord:
    """Path records of one transport run (host arrays). ``arrays``: per photon ``REC_PHOTON`` [n] (lbin: index into
    ``bins``; t: arrival time; nem: fiber emissions; nst: stages; rise: scintillation rise draw; nrefl, nsipm:
    reflector and SiPM-face reflections; stale: the path used the inherited lobe flag), per stage ``REC_STAGE``
    [n, stages] (E: energy; lsc, lco: path length in the scintillator and the fiber core; dly: the emission delay
    that started the stage, for stage 0 the scintillation decay draw; ntio2: TiO2 reflections; kind: the conversion
    that ended it, transport.K_*).
    ``gen``: photons generated per bin (the table's normalisation). ``complete``: every bin finished and no arrival
    dropped (``lost``: past the buffer; ``overflow``: more stages than the run kept)."""
    simtype: int
    bins: np.ndarray
    gen: np.ndarray
    arrays: dict
    theta0: dict
    tables: dict
    y11_long_emax: float
    reflector: int
    dtype: str
    stages: int
    lost: int = 0
    overflow: int = 0
    complete: bool = True
    model: str = field(default="")

    @property
    def n(self):
        return int(len(self.arrays["t"]))

    @property
    def stale_fraction(self):
        """Fraction of records whose path used the lobe flag inherited from the lane's previous photon."""
        return float(np.mean(self.arrays["stale"] != 0)) if self.n else 0.0

    @property
    def nbytes(self):
        return int(sum(a.nbytes for a in self.arrays.values()))

    def bytes_per_photon(self):
        """Storage per recorded photon: dense (every stage column kept) and packed (each photon's stages only)."""
        n = max(self.n, 1)
        per_photon = sum(self.arrays[k].dtype.itemsize for k in REC_PHOTON)
        per_stage = sum(self.arrays[k].dtype.itemsize for k in REC_STAGE)
        mean_st = float(np.mean(self.arrays["nst"])) if self.n else 0.0
        return {"dense": self.nbytes / n, "packed": per_photon + mean_st * per_stage, "per_photon": per_photon,
                "per_stage": per_stage, "mean_stages": mean_st, "max_stages": int(self.arrays["E"].shape[1])}

    @classmethod
    def assemble(cls, chunks, *, simtype, bins, gen, model, reflector, dtype, stages, lost=0, overflow=0,
                 complete=True):
        """Join the buffer chunks of run.generate, keep the stage columns in use, compact the integer fields."""
        fdt = np.float64 if dtype == "float64" else np.float32
        keys = REC_PHOTON + REC_STAGE
        if chunks:
            arr = {k: np.concatenate([c[k] for c in chunks]) for k in keys}
        else:
            arr = {k: np.zeros((0,) if k in REC_PHOTON else (0, stages)) for k in keys}
        used = max(int(arr["nst"].max()) if len(arr["nst"]) else 1, 1)
        out = {}
        for k, t in _INT_TYPES.items():
            if len(arr[k]) and int(np.max(arr[k])) > np.iinfo(t).max:
                raise ValueError(f"record field {k} exceeds its storage type {np.dtype(t).name}")
        for k in keys:
            a = arr[k][:, :used] if k in REC_STAGE else arr[k]
            out[k] = np.ascontiguousarray(a.astype(fdt if k in _FLOATS else _INT_TYPES[k]))
        tabs = {k: (np.asarray(getattr(model, k).e, np.float64), np.asarray(getattr(model, k).v, np.float64))
                for k in TABLES}
        return cls(simtype=int(simtype), bins=np.asarray(bins), gen=np.asarray(gen), arrays=out,
                   theta0=model_params(model), tables=tabs, y11_long_emax=float(model.knob("y11_long_emax", np.inf)),
                   reflector=int(reflector), dtype=str(dtype), stages=int(stages), lost=int(lost),
                   overflow=int(overflow), complete=bool(complete and lost == 0 and overflow == 0), model=model.name)

    def save(self, path):
        """One .npz (arrays, tables and a JSON header)."""
        meta = dict(simtype=self.simtype, theta0=self.theta0, y11_long_emax=self.y11_long_emax,
                    reflector=self.reflector, dtype=self.dtype, stages=self.stages, lost=self.lost,
                    overflow=self.overflow, complete=self.complete, model=self.model)
        tabs = {f"tab_{k}_{i}": v[i] for k, v in self.tables.items() for i in (0, 1)}
        np.savez(path, meta=np.array(json.dumps(meta)), bins=self.bins, gen=self.gen,
                 **{"a_" + k: v for k, v in self.arrays.items()}, **tabs)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k[2:]: z[k] for k in z.files if k.startswith("a_")}
            tables = {k: (z[f"tab_{k}_0"], z[f"tab_{k}_1"]) for k in TABLES}
            return cls(bins=z["bins"], gen=z["gen"], arrays=arrays, tables=tables, **meta)

    def optical_depth(self, chunk=1 << 20):
        """Per record, the optical depth of its path at theta0: sum over stages of L / lambda0 of each absorber
        (PS+PPO and POPOP over the scintillator path, Y11 over the fiber-core path), in float64, with the
        transport's table lookup (G4PhysicsVector::Value). Absorbers whose lambda0 is 0 at the stage energy are left
        out, as in the density. Computed ``chunk`` records at a time."""
        A = self.arrays

        def lam(k, E):                                   # the generating table as stored (no re-insertion)
            vec = G4Vector.__new__(G4Vector)
            vec.e, vec.v = (np.asarray(x, np.float64) for x in self.tables[k])
            return vec.value(E)

        def term(L, lm, valid):
            ok = valid & (lm > 0)
            return np.where(ok, L.astype(np.float64) / np.where(ok, lm, 1), 0)

        out = np.zeros(self.n, np.float64)
        S = A["E"].shape[1]
        for a in range(0, self.n, chunk):
            b = min(a + chunk, self.n)
            E = A["E"][a:b].astype(np.float64)
            valid = np.arange(S)[None, :] < A["nst"][a:b, None]
            lsc, lco = A["lsc"][a:b], A["lco"][a:b]
            out[a:b] = np.sum(term(lsc, lam("abs_psppo", E), valid) + term(lsc, lam("abs_popop", E), valid) +
                              term(lco, lam("abs_y11", E), valid), 1)
        return out

    def device(self, dtype=None, max_depth=50.0, target=None):
        """The record on the device (a pytree, to pass to jitted functions), in ``dtype`` (default: the run's).
        Records whose theta0 optical depth exceeds ``max_depth`` keep weight 1 at every theta (module docstring).
        ``target``: an optics.Model or a registered name whose decision tables the weights reweight to (module
        docstring); None keeps the generating tables."""
        if not self.complete:
            raise ValueError(f"incomplete path record (lost {self.lost}, overflow {self.overflow}): the estimate "
                             "would miss those photons; rerun with a larger record buffer or more record_stages")
        return DeviceRecord.build(self, dtype or self.dtype, max_depth, target)


@jax.tree_util.register_pytree_node_class
class DeviceRecord:
    """A PathRecord on the device: ``a`` the arrays (with valid [n, S], tns, E_last, transit, and trusted: the
    record's theta0 optical depth is at most max_depth), ``tab`` the generating
    tables, ``tab_target`` the target's (None without a target), ``gen`` the photons per bin; ``meta`` static
    (simtype, number of bins, theta0, reflector, dtype, target name or None)."""

    def __init__(self, a, tab, tab_target, gen, meta):
        self.a, self.tab, self.tab_target, self.gen, self.meta = a, tab, tab_target, gen, meta

    def tree_flatten(self):
        return (self.a, self.tab, self.tab_target, self.gen), self.meta

    @classmethod
    def tree_unflatten(cls, meta, children):
        return cls(*children, meta)

    @property
    def simtype(self):
        return self.meta[0]

    @property
    def nbins(self):
        return self.meta[1]

    @property
    def theta0(self):
        return dict(self.meta[2])

    @property
    def reflector(self):
        return self.meta[3]

    @property
    def f(self):
        return jnp.float64 if self.meta[4] == "float64" else jnp.float32

    @property
    def target(self):
        """Name of the target model whose tables the weights reweight to (None: the generating tables)."""
        return self.meta[5]

    @classmethod
    def build(cls, rec, dtype, max_depth=50.0, target=None):
        f = jnp.float64 if dtype == "float64" else jnp.float32
        A = rec.arrays
        a = {k: jnp.asarray(A[k], f) for k in _FLOATS}
        for k in ("lbin", "nem", "nst", "nrefl", "nsipm", "ntio2", "kind", "stale"):
            a[k] = jnp.asarray(A[k].astype(np.int32))
        S = A["E"].shape[1]
        a["valid"] = jnp.arange(S)[None, :] < a["nst"][:, None]
        last = jnp.clip(a["nst"] - 1, 0, S - 1)
        a["E_last"] = jnp.take_along_axis(a["E"], last[:, None], 1)[:, 0]
        # the transport's time bin: floor(t + 0.5), clamped at 0 (computed in the run's dtype as the histogram is)
        tr = jnp.asarray(A["t"])
        a["tns"] = jnp.maximum(jnp.floor(tr + jnp.asarray(0.5, tr.dtype)), 0).astype(jnp.int32)
        a["transit"] = a["t"] - a["rise"] - jnp.sum(jnp.where(a["valid"], a["dly"], 0), 1)
        a["trusted"] = jnp.asarray(rec.optical_depth() <= max_depth)      # a NaN depth is not trusted
        tab = _device_tables(rec.tables, rec.y11_long_emax, f)
        tab_t, name = None, None
        if target is not None:
            tm = _check_target(rec, target)
            tabs = {k: (np.asarray(getattr(tm, k).e, np.float64), np.asarray(getattr(tm, k).v, np.float64))
                    for k in TABLES}
            tab_t, name = _device_tables(tabs, rec.y11_long_emax, f), tm.name
        th0 = tuple(sorted((k, float(v)) for k, v in rec.theta0.items()))
        meta = (int(rec.simtype), int(len(rec.bins)), th0, int(rec.reflector), str(dtype), name)
        return cls(a, tab, tab_t, jnp.asarray(rec.gen, f), meta)


def _device_tables(tables, y11_long_emax, f):
    tab = {}
    for k in TABLES:
        e, v = tables[k]
        if k == "abs_y11":                               # long (scaled by y11_scale) and short components
            lng = e < y11_long_emax
            tab["y11_long"] = (jnp.asarray(e, f), jnp.asarray(np.where(lng, v, 0.0), f))
            tab["y11_short"] = (jnp.asarray(e, f), jnp.asarray(np.where(lng, 0.0, v), f))
        else:
            tab[k] = (jnp.asarray(e, f), jnp.asarray(v, f))
    return tab


def _check_target(rec, target):
    """The target optics.Model, after checking that only its decision tables differ from the generating model."""
    tm = optics.get(target) if isinstance(target, str) else target
    th = model_params(tm)
    diff = sorted(k for k in rec.theta0 if not math.isclose(th[k], rec.theta0[k], rel_tol=1e-12))
    if diff:
        raise ValueError(f"target {tm.name!r} differs from the generating model in {diff}: pass those as params")
    if not math.isclose(float(tm.knob("y11_long_emax", np.inf)), rec.y11_long_emax, rel_tol=1e-12):
        raise ValueError(f"target {tm.name!r} splits the Y11 table at another energy")
    gm = optics.MODELS.get(rec.model)
    if gm is None:
        raise ValueError(f"the record's generating model {rec.model!r} is not registered: register it to check that "
                         "the target differs only in its decision tables")
    for k in TABLES:                                     # the registered model is the one that made the record
        e, v = rec.tables[k]
        x = getattr(gm, k)
        if not (np.array_equal(x.e, e) and np.array_equal(x.v, v)):
            raise ValueError(f"the registered model {gm.name!r} differs from the record's generating tables in {k}")
    for k in TABLES:                                     # support: a decision impossible at theta0 stays impossible
        x, y = getattr(gm, k), getattr(tm, k)
        grid = np.union1d(x.e, y.e)
        grid = np.union1d(grid, 0.5 * (grid[1:] + grid[:-1]))
        bad = (x.value(grid) == 0) & (y.value(grid) != 0)
        if bad.any():
            raise ValueError(f"target {tm.name!r} makes {k} nonzero where the generating model's is 0 (from "
                             f"{grid[bad][0]:.4g} eV): those paths were never generated, so it cannot be reweighted")
    for fld in dataclasses.fields(gm):                   # everything that shapes the paths must match
        k = fld.name
        if k in TABLES or k in ("name", "knobs"):
            continue
        x, y = getattr(gm, k), getattr(tm, k)
        same = (np.array_equal(x.e, y.e) and np.array_equal(x.v, y.v)) if isinstance(x, G4Vector) else x == y
        if not same:
            raise ValueError(f"target {tm.name!r} differs from the generating model {gm.name!r} in {k}, which "
                             "shapes the paths: regenerate")
    return tm


def generating_params(rec):
    """theta0 of a PathRecord or DeviceRecord (a new dict)."""
    return dict(rec.theta0)


def _theta(drec, params):
    th0 = drec.theta0
    bad = set(params) - set(th0)
    if bad:
        raise KeyError(f"unknown parameters {sorted(bad)}; known: {list(PARAMS)}")
    return {k: jnp.asarray(params.get(k, v), drec.f) for k, v in th0.items()}


def _log0(x):
    """log x, with log 0 = -inf and a zero (not NaN) gradient there: a probability of 0 gives weight 0."""
    z = x == 0
    return jnp.where(z, -jnp.inf, jnp.log(jnp.where(z, 1, x)))


def log_density(drec, params, time=True, generating=False):
    """Per recorded photon, the log of the parameter-dependent factors of its path probability at ``params``
    (constants dropped: only differences between two parameter points mean something), with the target's tables
    when the record has a target (PathRecord.device) unless ``generating``."""
    th, th0 = _theta(drec, params), drec.theta0
    a, T0 = drec.a, drec.tab
    T = T0 if generating or drec.tab_target is None else drec.tab_target
    E, valid, kind = a["E"], a["valid"], a["kind"]

    # bulk absorption: survival exp(-L / lambda) over each stage, density 1 / lambda where it ended the stage. The
    # guards look at the generating tables: a term is degenerate only where theta0's value is 0 (whatever theta)
    pp0, po0 = g4_value(T0["abs_psppo"], E), g4_value(T0["abs_popop"], E)
    yl0, ys0 = g4_value(T0["y11_long"], E), g4_value(T0["y11_short"], E)
    if T is T0:
        ppt, pot, ylt, yst = pp0, po0, yl0, ys0
    else:
        ppt, pot = g4_value(T["abs_psppo"], E), g4_value(T["abs_popop"], E)
        ylt, yst = g4_value(T["y11_long"], E), g4_value(T["y11_short"], E)
    lam_pp = th["abs_psppo_scale"] * ppt
    lam_po = th["abs_popop_scale"] * pot
    lam_y = (th["y11_scale"] / th0["y11_scale"]) * ylt + th["y11_short_scale"] * yst

    def absorber(L, lam, lam0, k):
        ok = valid & (lam0 > 0)                            # lambda0 = 0: absorbed at once, whatever the scale
        pos = lam > 0
        ls = jnp.where(ok & pos, lam, 1)
        t = jnp.where(ok, -L / ls - jnp.where(kind == k, jnp.log(ls), 0), 0)
        # lambda = 0 where lambda0 > 0: a stage that crossed this absorber (L > 0) or ended in it cannot occur; a
        # stage that never entered its medium (L = 0, other conversion) survives it with probability 1
        return jnp.where(ok & ~pos & ((L > 0) | (kind == k)), -jnp.inf, t)

    st = absorber(a["lsc"], lam_pp, pp0, K_PSPPO) + absorber(a["lsc"], lam_po, po0, K_POPOP) + \
        absorber(a["lco"], lam_y, yl0 + ys0, K_Y11)
    # quantum yield of each re-emission
    def qy(Tq):
        return jnp.where(kind == K_PSPPO, g4_value(Tq["qy_psppo"], E),
                         jnp.where(kind == K_POPOP, g4_value(Tq["qy_popop"], E), g4_value(Tq["qy_y11"], E)))

    q0 = qy(T0)
    qt = q0 if T is T0 else qy(T)
    qs = jnp.where(kind == K_PSPPO, th["qy_psppo_scale"],
                   jnp.where(kind == K_POPOP, th["qy_popop_scale"], th["qy_y11_scale"]))
    okq = valid & (kind > 0) & (q0 > 0)
    st = st + jnp.where(okq, _log0(qs * qt), 0)
    # TiO2 reflections
    R = 1 - (th["tio2_scale"] / th0["tio2_scale"]) * (1 - g4_value(T["refl_tio2"], E))
    nt = a["ntio2"]
    okt = valid & (nt > 0)
    st = st + jnp.where(okt, nt * _log0(jnp.where(okt, R, 1)), 0)
    lp = jnp.sum(st, 1)
    # scoring: absorbed by the SiPM face and detected; reflections off SiPM faces and the reflector on the way
    lp = lp + _log0(th["eff_mppc_scale"] * g4_value(T["eff_mppc"], a["E_last"])) + jnp.log1p(-th["refl_mppc"])
    def reflections(n, R):                                 # n log R, 0 for n = 0 even at R = 0
        has = n > 0
        return jnp.where(has, n * jnp.log(jnp.where(has, R, 1)), 0)

    if th0["refl_mppc"] > 0:
        lp = lp + reflections(a["nsipm"], th["refl_mppc"])
    if drec.reflector == 1 and th0["refl_reflector"] > 0:
        lp = lp + reflections(a["nrefl"], th["refl_reflector"])
    if time:
        lp = lp + _log_delays(drec, th)
    return lp


def _log_delays(drec, th):
    """Log densities of the recorded emission delays (exponential draws)."""
    a = drec.a
    lp = jnp.zeros_like(a["t"])
    if drec.simtype == 0:
        D, Rs = th["scint_decay"], th["scint_rise"]
        tr = 1 / (1 / D + 1 / Rs)
        lp = lp - jnp.log(D) - a["dly"][:, 0] / D - jnp.log(tr) - a["rise"] / tr
    if a["dly"].shape[1] > 1:
        kp, d, v = a["kind"][:, :-1], a["dly"][:, 1:], a["valid"][:, 1:]
        tau = jnp.where(kp == K_PSPPO, th["tau_psppo"], jnp.where(kp == K_POPOP, th["tau_popop"], th["tau_y11"]))
        lp = lp + jnp.sum(jnp.where(v, -jnp.log(tau) - d / tau, 0), 1)
    return lp


def weights(drec, params, time=True):
    """Per recorded photon, w = p_params(path) / p_theta0(path) (exactly 1 at theta0 without a target; with one, the
    numerator uses the target's tables). ``time``: include the densities of the emission delays (False: the weight of
    the expected count, which the time parameters leave). Untrusted records (theta0 optical depth above max_depth, see
    PathRecord.device) keep weight 1."""
    dl = log_density(drec, params, time) - log_density(drec, drec.theta0, time, generating=True)
    return jnp.exp(jnp.where(drec.a["trusted"], dl, 0))


def effective_sample_size(w):
    """Kish effective sample size (sum w)^2 / sum w^2."""
    s2 = jnp.sum(w * w)
    return jnp.where(s2 > 0, jnp.sum(w) ** 2 / jnp.where(s2 > 0, s2, 1), 0)


def expected(drec, params, time=True):
    """The reweighted table at ``params``: weighted versions of the transport's counts and their statistics.

    nall [bins]: expected SiPM-0 arrivals (sum of w); hta [bins, NT]: arrivals per 1 ns time bin floor(t + 0.5) < NT
    (time weights when ``time``); hea [bins, NE]: per number of fiber emissions; pe = nall / gen and pe_var (its
    variance estimate, sum w^2 / gen^2); ess, ess_bin: effective sample size overall and per bin (count weights);
    ess_time: overall, with the time weights; untrusted: records held at weight 1 (PathRecord.device). At theta0
    (without a target) nall, hta, hea equal the transport's histograms."""
    a, nb = drec.a, drec.nbins
    w = weights(drec, params, time=False)
    wt = weights(drec, params, time=True) if time else w
    lb = a["lbin"]
    nall = jax.ops.segment_sum(w, lb, nb)
    w2 = jax.ops.segment_sum(w * w, lb, nb)
    tin, ein = a["tns"] < NT, a["nem"] < NE
    hta = jnp.zeros(nb * NT, w.dtype).at[lb * NT + jnp.minimum(a["tns"], NT - 1)].add(jnp.where(tin, wt, 0))
    hea = jnp.zeros(nb * NE, w.dtype).at[lb * NE + jnp.minimum(a["nem"], NE - 1)].add(jnp.where(ein, w, 0))
    g = jnp.where(drec.gen > 0, drec.gen, 1)
    return dict(nall=nall, hta=hta.reshape(nb, NT), hea=hea.reshape(nb, NE), pe=nall / g, pe_var=w2 / (g * g),
                ess=effective_sample_size(w), ess_bin=jnp.where(w2 > 0, nall * nall / jnp.where(w2 > 0, w2, 1), 0),
                ess_time=effective_sample_size(wt), untrusted=jnp.sum(~a["trusted"]).astype(w.dtype))


CONVENTIONS = ("v6", "current")


def table_tangents(drec, params=None, keys=PARAMS, time=True, select=None, convention="v6"):
    """Derivatives of the reweighted table in ``keys`` at ``params`` (default theta0; a partial dict overrides theta0
    in part), in the form a table consumer takes: per bin the arrival count and the normalised delay distribution.

    ``convention``: which arrivals the table counts, as the stock writers do (Mu2e lookup tables):

    * ``"v6"`` (default; the released tables): the arrival probability counts every arrival (``nall``), the delay
      histogram the arrivals inside it (time bin floor(t + 0.5) < NT, ``hta``);
    * ``"current"`` (CRVStandalone): only arrivals inside both the time and the emission histogram (time bin < NT and
      fiber emissions < NE) count, for the probability and the delays alike.

    Returns a dict: ``keys``; ``convention``; ``nall`` [bins] and ``hta`` [bins, NT], the counted arrivals and their
    delay histogram (over the selected records); ``dnall`` [bins, K] and ``dhta`` [bins, NT, K], their derivatives in
    each key (forward mode, exact for the sample); ``dlog_nall`` [bins, K] = dnall / nall (0 where nall is 0), the
    derivative of the log arrival probability (gen is fixed); ``pmf`` [bins, NT] = hta / sum(hta), the delay
    distribution (0 for an empty bin) and ``dpmf`` [bins, NT, K] its derivative (each row sums to 0); ``untrusted``
    [bins], the selected untrusted records per bin (PathRecord.device: they keep weight 1 and add no derivative, so a
    bin's dlog_nall is diluted by their share). Derivatives are per unit of each parameter (ns for the times, 1 for
    scales and reflectivities). With ``"v6"`` the time parameters leave nall unchanged (every arrival counts
    whenever it arrives); with ``"current"`` they move it through the arrivals that cross the 150 ns window.

    ``time``: time weights in hta (as ``expected``); without them dhta holds only the count change of each time bin.
    ``select``: bool [records], the records to use (default all), e.g. the even and the odd record indices: two
    independent estimates A, B of each tangent, whose cross products A B^T carry no noise bias, where A A^T carries
    the sampling variance of A (a Fisher matrix chained through one estimate is biased upward by it). Each half then
    estimates the table at half the photons (nall about halves; dlog_nall and dpmf do not).
    Cost: K forward tangents of ``expected``'s sums, memory O(records x K)."""
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    th = dict(drec.theta0, **(params or {}))
    keys = tuple(keys)
    bad = (set(keys) | set(th)) - set(drec.theta0)
    if bad:
        raise KeyError(f"unknown parameters {sorted(bad)}; known: {list(PARAMS)}")
    a, nb, f = drec.a, drec.nbins, drec.f
    lb = a["lbin"]
    n = lb.shape[0]
    if select is None:
        m = jnp.ones(n, f)
    else:
        sel = jnp.asarray(select, bool)
        if sel.shape != (n,):
            raise ValueError(f"select must be a bool mask of shape ({n},), got {sel.shape}")
        m = sel.astype(f)
    tin = a["tns"] < NT
    both = tin & (a["nem"] < NE)
    counted = both if convention == "current" else None
    inhist = both if convention == "current" else tin
    flat = lb * NT + jnp.minimum(a["tns"], NT - 1)

    def tab(v):
        p = dict(th, **{k: v[i] for i, k in enumerate(keys)})
        w = weights(drec, p, time=False) * m
        wt = weights(drec, p, time=True) * m if time else w
        nall = jax.ops.segment_sum(w if counted is None else jnp.where(counted, w, 0), lb, nb)
        hta = jnp.zeros(nb * NT, f).at[flat].add(jnp.where(inhist, wt, 0)).reshape(nb, NT)
        return nall, hta

    v0 = jnp.asarray([float(th[k]) for k in keys], f)
    nall, hta = tab(v0)
    dnall, dhta = jax.jacfwd(tab)(v0)
    pos = nall > 0
    dlog = jnp.where(pos[:, None], dnall / jnp.where(pos, nall, 1)[:, None], 0)
    S = jnp.sum(hta, 1)
    dS = jnp.sum(dhta, 1)
    has = S > 0
    Sg = jnp.where(has, S, 1)
    pmf = jnp.where(has[:, None], hta / Sg[:, None], 0)
    dpmf = jnp.where(has[:, None, None], (dhta - pmf[:, :, None] * dS[:, None, :]) / Sg[:, None, None], 0)
    untr = jax.ops.segment_sum(jnp.where(a["trusted"], 0, m), lb, nb)
    return dict(keys=keys, convention=convention, nall=nall, hta=hta, dnall=dnall, dhta=dhta, dlog_nall=dlog, pmf=pmf,
                dpmf=dpmf, untrusted=untr)


# ------------------------------------------------------------------------------------- analytic delay kernel
def _delay_chain(drec, th):
    """Per photon, the rates of its exponential delays as slots of a chain: [scintillation decay, rise, the emission
    of stage 1, ..., stage S-1] and which slots it uses (contiguous)."""
    a = drec.a
    n, S = a["E"].shape
    f = drec.f
    if drec.simtype == 0:
        D, Rs = th["scint_decay"], th["scint_rise"]
        r0 = jnp.broadcast_to(jnp.stack([1 / D, 1 / D + 1 / Rs]).astype(f), (n, 2))
        act0 = jnp.ones((n, 2), bool)
    else:
        r0, act0 = jnp.ones((n, 2), f), jnp.zeros((n, 2), bool)
    kp = a["kind"][:, :-1]
    tau = jnp.where(kp == K_PSPPO, th["tau_psppo"], jnp.where(kp == K_POPOP, th["tau_popop"], th["tau_y11"]))
    rates = jnp.concatenate([r0, 1 / tau.astype(f)], 1)
    act = jnp.concatenate([act0, a["valid"][:, 1:]], 1)
    return rates, act


def delay_survival(rates, act, x, terms=512):
    """P(sum of the active exponential delays > x) per photon and x [n, K], by uniformization of the chain
    (start in the first active slot, each slot hands on to the next active one at its rate): with Lambda >= every
    rate, P(> x) = sum_m Poisson(m; Lambda x) P(not absorbed after m jumps of the uniformized chain). Exact for equal
    rates; returns (survival, truncation): the Poisson mass beyond ``terms`` bounds the truncation error.
    Photons without delays get survival 0 for x >= 0. Memory O(n K terms) (arrival_density works in blocks)."""
    f = rates.dtype
    n, M = rates.shape
    r = jnp.where(act, rates, 0)
    lam = jax.lax.stop_gradient(jnp.max(r, 1))            # the result does not depend on Lambda (any >= max rate)
    lam = jnp.where(lam > 0, lam, 1)
    p_stay = 1 - r / lam[:, None]                          # uniformized chain: stay, or move on (or out) w.p. r / L
    p_move = r / lam[:, None]
    nxt_act = jnp.concatenate([act[:, 1:], jnp.zeros((n, 1), bool)], 1)
    first = jnp.argmax(act, 1)
    alpha = jnp.where(jnp.any(act, 1)[:, None], jax.nn.one_hot(first, M, dtype=f), 0)

    def jump(v, _):
        alive = jnp.sum(v, 1)
        moved = jnp.concatenate([jnp.zeros((n, 1), f), (v * p_move * nxt_act)[:, :-1]], 1)
        return v * p_stay + moved, alive

    _, alive = jax.lax.scan(jump, alpha, None, length=terms)   # alive[m]: P(not absorbed after m jumps), [terms, n]
    xs = jnp.where(x > 0, x, 1)
    # the Poisson weights in float64 whatever the dtype (their log terms reach ~1e3: float32 would lose ~1e-4)
    mu = lam[:, None].astype(jnp.float64) * xs.astype(jnp.float64)   # [n, K]
    m = jnp.arange(terms, dtype=jnp.float64)
    logp = m[None, None, :] * jnp.log(mu)[:, :, None] - mu[:, :, None] - jax.lax.lgamma(m + 1)[None, None, :]
    pois = jnp.exp(logp)                                          # [n, K, terms]
    surv = jnp.einsum("nkm,mn->nk", pois, alive.astype(jnp.float64)).astype(f)
    trunc = jax.scipy.special.gammainc(jnp.asarray(terms, jnp.float64), mu).astype(f)   # P(Poisson(mu) >= terms)
    at_or_below = jnp.where(x < 0, 1, jnp.any(act, 1)[:, None]).astype(f)   # P(sum > x) for x <= 0
    return jnp.where(x > 0, surv, at_or_below), jnp.where(x > 0, trunc, 0)


def arrival_density(drec, params, edges, terms=512, block=None):
    """Expected SiPM-0 arrivals per bin and time interval (edges[j], edges[j+1]] (ns) at ``params``, with the
    emission delays integrated analytically (count weights only; module docstring). Returns (density [bins,
    len(edges) - 1], truncation: the largest Poisson tail mass beyond ``terms``, a bound on the error per photon).
    With edges = arange(NT + 1) - 0.5 it estimates the table's hta. The records are processed in blocks of ``block``
    (default: about 2**24 Poisson terms per block), each rematerialised in the reverse pass, so memory stays
    O(block x edges x terms) for values and gradients."""
    th = _theta(drec, params)
    a = drec.a
    w = weights(drec, params, time=False)
    rates, act = _delay_chain(drec, th)
    e = jnp.asarray(edges, drec.f)
    n, K = a["transit"].shape[0], e.shape[0]
    if block is None:
        block = max(1, (1 << 24) // max(1, K * terms))
    block = int(min(block, max(n, 1)))
    nblk = -(-n // block)
    pad = nblk * block - n

    def padded(v, fill):
        return jnp.concatenate([v, jnp.full((pad,) + v.shape[1:], fill, v.dtype)]).reshape((nblk, block) + v.shape[1:])

    @jax.checkpoint
    def one(args):
        tr, r, ac = args
        x = e[None, :] - tr[:, None]
        surv, trunc = delay_survival(r, ac, x, terms)
        cdf = jnp.where(x >= 0, 1 - surv, 0)
        return cdf[:, 1:] - cdf[:, :-1], jnp.max(trunc)

    prob, trunc = jax.lax.map(one, (padded(a["transit"], 0), padded(rates, 1), padded(act, False)))
    prob = prob.reshape(nblk * block, K - 1)[:n]
    dens = jax.ops.segment_sum(w[:, None] * prob, a["lbin"], drec.nbins)
    return dens, jnp.max(trunc)


__all__ = ["PARAMS", "WEIGHT_PARAMS", "TIME_PARAMS", "TABLES", "PathRecord", "DeviceRecord", "model_params",
           "generating_params", "log_density", "weights", "effective_sample_size", "expected", "table_tangents",
           "CONVENTIONS", "delay_survival", "arrival_density"]
