"""Which term of the iron-carbon BOP carries the long-range C-C repulsion:
unrelaxed pair binding energies in a 4 x 4 x 4 cell (128 Fe) with one term
of the model changed at a time.  See docs/carbon-pairs.md.

    uv run python examples/_carbon_pairs_terms.py [variant ...]
"""
import sys

import carbon_pairs_rs as cp
import numpy as np
from _iron_carbon_rs import RsCell

from bopjax.models import iron_carbon

N = 4
PAIRS = [((-1, -1, -1), 2), ((-2, 0, 0), 2), ((-2, 0, -2), 2), ((-2, -2, 0), 2), ((-3, 0, -1), 0)]


def fe_hubbard(u):
    p = iron_carbon()
    p["hubbard"] = p["hubbard"].at[0].set(u)
    return p


def scaled_bonds(f):
    v = iron_carbon.__globals__["IRON_CARBON_FIT"]
    return iron_carbon(sds=f * v["sds"], pds=f * v["pds"], pdp=f * v["pdp"])


VARIANTS = {
    "full": (lambda: iron_carbon(), True),
    "non-magnetic": (lambda: iron_carbon(), False),
    "Fe Hubbard 30 eV": (lambda: fe_hubbard(30.0), True),
    "e_c + 1 eV": (lambda: iron_carbon(e_c=2.30483), True),
    "Fe-C bonds x 0.8": (lambda: scaled_bonds(0.8), True),
    "Fe-C range 2.6/0.4": (lambda: iron_carbon(rcut=2.6, dcut=0.4), True),
    "hubbard_c x 3": (lambda: iron_carbon(hubbard_c=10.0), True),
}


def main():
    names = sys.argv[1:] or list(VARIANTS)
    i0, classes = cp.pair_classes(N, 4.6)
    for name in names:
        make, magnetic = VARIANTS[name]
        p = make()

        def solve(sites, p=p, magnetic=magnetic):
            cell, pos, sp = cp.structure(N, sites)
            c = RsCell("rigid", cell, pos, sp, magnetic=magnetic)
            c.set_params(p)
            c.fe_moment = 2.8
            o = c.solve()
            return o["energy"], float(np.sum(o["moment"])) if "moment" in o else 0.0

        e0, m0 = solve([])
        e1, m1 = solve([i0])
        row = []
        for key in PAIRS:
            k = next(q for q, cl in enumerate(classes) if cl["key"] == key)
            e2, _ = solve([i0, classes[k]["site"]])
            row.append(f"{cp.label(key).split()[0]}{key[0]} {e2 - 2 * e1 + e0:+.3f}")
        print(f"{name:20s} E(FeC)-E(Fe) {e1 - e0:8.3f}  dM1 {m1 - m0:+6.2f} | " + " | ".join(row),
              flush=True)


if __name__ == "__main__":
    main()
