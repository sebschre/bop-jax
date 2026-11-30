"""Refit the Fe-C cross terms of the iron-carbon BOP with C-C pair energies
in iron among the targets (docs/carbon-pairs.md).

The targets of ``fit_iron_carbon.py`` (Fe16C cells relaxed on exact forces,
the migration saddle, cementite) plus the binding energies of seven pairs of
octahedral carbon atoms in 54-Fe cells, against the DFT values of Domain,
Becquart and Foct, PRB 69, 144112 (2004), Table VIII (54-atom column: the
same cell, so that both sides carry the same periodic images).

Relaxing seven pairs at every evaluation is too slow, so the fit runs in
outer iterations: ``carbon_pairs_rs.py --n 3`` relaxes the single carbon and
the pairs at the current parameters (``OUTER`` directory), and this script
fits with those geometries frozen.  At a relaxed geometry the forces vanish,
so the frozen-geometry energies have the gradients of the relaxed ones at
the start of each outer iteration; re-relaxing at the result and fitting
again converges the two.

Run with:
  uv run python examples/fit_iron_carbon_pairs.py OUTER [--start ck.json]
      [--checkpoint best.json] [--free a,b,c] [--max-nfev N] [--tol name=tol] [--quick]
"""

import argparse
import json
import os
import time

import numpy as np
from _iron_carbon_rs import RsCell
from carbon_pairs_rs import pair_classes, superposed_start
from fit_iron_carbon import BOUNDS, Model, jacobian, report
from scipy.optimize import least_squares

from bopjax.models import IRON_CARBON_FIT, iron_carbon

# Domain, Becquart and Foct (2004), Table VIII, C-C, 54-atom supercells
# (VASP, positions relaxed at fixed cell), binding energies with the sign changed:
# positive = repulsion.  Configurations of their Fig. 5, with the job of
# ``carbon_pairs_rs.py --n 3 --rmax 5.0`` that has the same geometry:
#   cfg  site of the second C        d / a0   job
#   1    (-1/2, 0, 1/2), axis perp.  sqrt2/2  pair_1   <110>_zx
#   2    (-1/2, 1/2, 1/2), same axis sqrt3/2  pair_2   <111>_zz
#   3    (1, 0, 0), along the axis   1        pair_4   <200>_zz (0,0,-2)
#   4    (0, 0, 1), across the axis  1        pair_3   <200>_zz (-2,0,0)
#   5    (0, 1/2, 1), axis perp.     sqrt5/2  pair_5   <210>_zx
#   6    (0, 1, 1), across the axis  sqrt2    pair_7   <220>_zz (-2,-2,0)
#   7    (1, 1, 1), same axis        sqrt3    pair_10  <222>_zz
# (first C at the midpoint of a cube edge along x, axis x).  128-atom values
# for comparison: +0.65 +0.09 +1.67 +0.09 -0.13 -0.14 -0.16.
DFT_PAIRS = {
    "pair 1": ("pair_1", 0.94, 0.15),
    "pair 2": ("pair_2", 0.42, 0.10),
    "pair 3": ("pair_4", 2.28, 0.20),
    "pair 4": ("pair_3", 0.17, 0.10),
    "pair 5": ("pair_5", 0.14, 0.10),
    "pair 6": ("pair_7", 0.20, 0.10),
    "pair 7": ("pair_10", 0.09, 0.10),
}

# the parameters the pair energies and the single-carbon properties respond
# to (examples/_carbon_pairs_sensitivity.py); the core, the Gaussian
# densities and the carbon Hubbard term stay at IRON_CARBON_FIT
DEFAULT_FREE = ["e_c", "sds", "pds", "pdp", "decay", "decay_pi", "pair", "pair_decay",
                "rho_fe", "rho_c"]


def frozen_cell(path, name):
    d = np.load(path, allow_pickle=True)
    c = RsCell(name, d["cell"], d["positions"], list(d["species"]))
    c.fe_moment = 2.8
    return c


class PairModel(Model):
    """With ``relax_single`` the single carbon is relaxed at every evaluation
    and each pair cell is the superposition of two copies of its displacement
    field (``carbon_pairs_rs.superposed_start``), plus a per-pair correction
    E(relaxed) - E(superposed) taken at the first evaluation from the OUTER
    relaxations.  Frozen geometries alone let the fit exploit the single cell
    falling out of equilibrium: its energy enters every pair twice."""

    def __init__(self, outer, relax_single=False, **kw):
        super().__init__(**kw)
        self.ref_cell = frozen_cell(os.path.join(outer, "ref.npz"), "ref54")
        self.single = frozen_cell(os.path.join(outer, "single.npz"), "single54")
        self.pairs = {k: frozen_cell(os.path.join(outer, job + ".npz"), job)
                      for k, (job, _, _) in DFT_PAIRS.items()}
        self.targets.update({k: (t, tol) for k, (_, t, tol) in DFT_PAIRS.items()})
        self.relax_single = relax_single
        self.correction = None
        if relax_single:
            i0, classes = pair_classes(3, 5.0)
            self.sites = {k: [i0, classes[int(job.split("_")[1])]["site"]]
                          for k, (job, _, _) in DFT_PAIRS.items()}

    def properties(self, values, relax_cementite=True, reset=False, ground=False):
        out = super().properties(values, relax_cementite=relax_cementite, reset=reset,
                                 ground=ground)
        t0 = time.time()
        p = iron_carbon(**values)

        def energy(c):
            c.set_params(p)
            return (c.ground_state() if (ground or c._x is None) else c.solve())["energy"]

        e0 = energy(self.ref_cell)
        if not self.relax_single:
            e1 = energy(self.single)
            for k, c in self.pairs.items():
                out[k] = energy(c) - 2 * e1 + e0
        else:
            first = self.correction is None
            if first:  # relaxed pair energies at the OUTER parameters
                relaxed = {k: energy(c) for k, c in self.pairs.items()}
            e1 = energy(self.single)
            self.single.relax(ftol=0.01, maxiter=100)
            e1 = self.single.out["energy"]
            if first:
                self.correction = {}
            for k, c in self.pairs.items():
                c.positions = superposed_start(3, self.sites[k],
                                               {"positions": self.single.positions})[1]
                e = energy(c)
                if first:
                    self.correction[k] = relaxed[k] - e
                    print(f"  {k}: relaxed - superposed = {self.correction[k]:+.3f} eV",
                          flush=True)
                out[k] = e + self.correction[k] - 2 * e1 + e0
        out["time"] += time.time() - t0
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outer", help="directory with ref, single and pair_k relaxed at the start")
    ap.add_argument("--start", help="JSON checkpoint to start from")
    ap.add_argument("--checkpoint", help="JSON file the best point is written to")
    ap.add_argument("--free", help="comma-separated parameters to fit")
    ap.add_argument("--max-nfev", type=int, default=60)
    ap.add_argument("--tol", action="append", default=[], metavar="NAME=TOL",
                    help="override a target's tolerance (repeatable)")
    ap.add_argument("--relax-single", action="store_true",
                    help="relax the single carbon at every evaluation, pairs by superposition")
    ap.add_argument("--quick", action="store_true", help="evaluate the start only")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    start = dict(IRON_CARBON_FIT)
    if args.start:
        with open(args.start) as fh:
            start.update(json.load(fh)["values"])
    names = args.free.split(",") if args.free else DEFAULT_FREE
    model = PairModel(args.outer, relax_single=args.relax_single, checkpoint=args.checkpoint, verbose=args.verbose)
    for item in args.tol:
        k, v = item.split("=")
        model.targets[k] = (model.targets[k][0], float(v))
    model.fixed = {k: v for k, v in start.items() if k not in names}
    x0 = np.array([start[k] for k in names])
    lo = np.array([BOUNDS[k][0] for k in names])
    hi = np.array([BOUNDS[k][1] for k in names])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    t = time.time()
    model.residuals(x0, names)
    print(f"one evaluation: {time.time() - t:.1f} s", flush=True)
    if not args.quick:
        model.last_x = None
        least_squares(model.residuals, x0, jac=jacobian(model, lo, hi), args=(names,),
                      bounds=(lo, hi), x_scale="jac", max_nfev=args.max_nfev)
    values = model.best[1]
    report(model, values)
    print("IRON_CARBON_FIT =", json.dumps({k: round(float(v), 5) for k, v in values.items()},
                                          indent=4))


if __name__ == "__main__":
    main()
