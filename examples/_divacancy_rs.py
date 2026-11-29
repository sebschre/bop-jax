"""Divacancy binding in pure bcc iron (the Egorov Fe of the iron-carbon BOP)
on bopfox-rs: a check of how far a local perturbation of the Fe d band
interacts, without carbon.  Unrelaxed (one self-consistent state per cell)
or relaxed, in an n x n x n cubic cell.

    E_b = E(Fe_{N-2}) - 2 E(Fe_{N-1}) + E(Fe_N)     (negative: attraction)

    uv run python examples/_divacancy_rs.py [--n 4] [--relax] [--magnetic/--no-magnetic]
"""
import argparse

import numpy as np
from _iron_carbon_rs import A_FE, RsCell, bcc_supercell

from bopjax.models import iron_carbon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--relax", action="store_true")
    ap.add_argument("--magnetic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--shells", type=int, default=6)
    args = ap.parse_args()
    cell, pos, sp = bcc_supercell(args.n)
    inv = np.linalg.inv(cell)
    d = pos - pos[0]
    d -= np.round(d @ inv) @ cell
    r = np.round(np.linalg.norm(d, axis=1), 4)
    shells = sorted(set(r[1:]))[: args.shells]
    p = iron_carbon()

    def energy(removed):
        keep = [i for i in range(len(pos)) if i not in removed]
        c = RsCell("v", cell, pos[keep], [sp[i] for i in keep], magnetic=args.magnetic)
        c.set_params(p)
        c.fe_moment = 2.8
        o = c.relax(ftol=0.01) if args.relax else c.solve()
        return o["energy"]

    e0 = energy([])
    e1 = energy([0])
    print(f"n={args.n} magnetic={args.magnetic} relax={args.relax}: "
          f"E_f(vac) = {e1 - e0 * (len(pos) - 1) / len(pos):.3f} eV", flush=True)
    for k, s in enumerate(shells):
        j = int(np.flatnonzero(r == s)[0])
        print(f"  {k + 1}NN  {s:.3f} A ({s / A_FE:.3f} a)  E_b {energy([0, j]) - 2 * e1 + e0:+.4f} eV",
              flush=True)


if __name__ == "__main__":
    main()
