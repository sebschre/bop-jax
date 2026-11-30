"""Sensitivity of the unrelaxed C-C pair energies (and of the unrelaxed
single-carbon energy) to each Fe-C parameter of the iron-carbon BOP:
can a refit of the cross terms remove the long-range pair repulsion?
Forward differences of 5 % (relative) in an n x n x n cell, every state
warm-started from the base point.  See docs/carbon-pairs.md.

    uv run python examples/_carbon_pairs_sensitivity.py [--n 3] [--step 0.05]
"""
import argparse

import carbon_pairs_rs as cp
import numpy as np
from _iron_carbon_rs import RsCell
from fit_iron_carbon import BOUNDS

from bopjax.models import IRON_CARBON_FIT, iron_carbon

PAIRS = [((-1, -1, -1), 2), ((-2, 0, 0), 2), ((0, 0, -2), 2), ((-2, 0, -2), 2), ((-2, -2, 0), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.05)
    args = ap.parse_args()
    i0, classes = cp.pair_classes(args.n, 4.6)
    sites = [[], [i0]] + [[i0, classes[next(q for q, c in enumerate(classes) if c["key"] == k)]["site"]]
                          for k in PAIRS]
    cells = []
    for s in sites:
        cell, pos, sp = cp.structure(args.n, s)
        c = RsCell("rigid", cell, pos, sp)
        c.fe_moment = 2.8
        cells.append(c)

    def quantities(values):
        p = iron_carbon(**values)
        e = []
        for c in cells:
            c.set_params(p)
            e.append(c.solve()["energy"])
        e = np.array(e)
        return np.concatenate([[e[1] - e[0]], e[2:] - 2 * e[1] + e[0]])

    names = [k for k in BOUNDS if k not in ("rho_gauss_r", "rho_gauss_w")]
    base = quantities({})
    keep = [c._x.copy() for c in cells]
    head = "E(FeC)-E(Fe) " + " ".join(f"{cp.label(k).split()[0]}{''.join(str(v) for v in k[0])}"
                                      for k in PAIRS)
    print(f"n={args.n}  base: " + " ".join(f"{v:+.3f}" for v in base), flush=True)
    print(f"{'parameter':14s} {'value':>9s}  d/d(ln p): {head}", flush=True)
    for name in names:
        v0 = IRON_CARBON_FIT[name]
        h = args.step * (abs(v0) if v0 != 0 else 1.0)
        for c, x in zip(cells, keep):
            c._x = x.copy()
        try:
            q = quantities({name: v0 + h})
        except RuntimeError as err:
            print(f"{name:14s} {v0:9.4f}  failed: {err}", flush=True)
            continue
        d = (q - base) / args.step  # change per relative change of the parameter
        print(f"{name:14s} {v0:9.4f}  " + " ".join(f"{x:+.3f}" for x in d), flush=True)


if __name__ == "__main__":
    main()
