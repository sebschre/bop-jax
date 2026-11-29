"""Carbon-carbon interaction in bulk bcc iron with the iron-carbon BOP on
bopfox-rs (``IRON_CARBON_FIT``, potential self-consistency, exact forces).

Two carbon atoms in octahedral sites of an n x n x n cubic supercell of the
Egorov iron (default 4 x 4 x 4 = 128 Fe, the cell of the DFT pair studies),
at fixed cell (a = 2.8394 A), every atom relaxed.  The pair binding energy

    E_b = E(Fe_N C_2) - 2 E(Fe_N C) + E(Fe_N)

is negative when the pair attracts.  The pairs are classified by the
symmetry of the cubic lattice (separation vector and the two tetragonal
axes, both orderings), and one of each class within ``--rmax`` is relaxed.

Pairs are labelled by the separation in units of a/2 and the tetragonal
axes: ``<h k l>_ab`` with the first carbon's axis along z (a = z) and b the
axis of the second (x, y or z).

    uv run python examples/carbon_pairs_rs.py OUT pairs           # list the classes
    uv run python examples/carbon_pairs_rs.py OUT run JOB [JOB...] # ref, single, pair_<k>
    uv run python examples/carbon_pairs_rs.py OUT report [--json FILE]
    uv run python examples/carbon_pairs_rs.py OUT rigid --n 5 --rmax 6   # unrelaxed checks

Results: docs/carbon-pairs.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from itertools import permutations, product

import numpy as np
from _iron_carbon_rs import A_FE, RsCell, bcc_supercell

from bopjax.models import C, iron_carbon

A = A_FE
OCT_FRAC = np.array([[.5, .5, 0], [.5, 0, .5], [0, .5, .5], [.5, 0, 0], [0, .5, 0], [0, 0, .5]])
OCT_AXIS = np.array([2, 1, 0, 0, 1, 2])  # cube axis of the two close Fe neighbours
AXIS_NAME = "xyz"


def cubic_ops():
    ops = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            r = np.zeros((3, 3), int)
            for k in range(3):
                r[k, perm[k]] = signs[k]
            ops.append(r)
    return ops


OPS = cubic_ops()


def axis_of(r, axis):
    return int(np.flatnonzero(r[:, axis])[0])


def canonical(d_half, ax1, ax2):
    """Canonical label of a pair: separation d (in a/2, integers) from carbon 1
    with tetragonal axis ax1 to carbon 2 with ax2, minimised over the cubic
    group and the exchange of the two carbons, with carbon 1 along z."""
    best = None
    for d, a1, a2 in ((d_half, ax1, ax2), (-d_half, ax2, ax1)):
        for r in OPS:
            if axis_of(r, a1) != 2:
                continue
            key = (tuple(int(v) for v in r @ d), axis_of(r, a2))
            if best is None or key < best:
                best = key
    return best


def label(key):
    d, ax2 = key
    h = sorted((abs(v) for v in d), reverse=True)
    return f"<{h[0]}{h[1]}{h[2]}>_z{AXIS_NAME[ax2]} d=({d[0]},{d[1]},{d[2]})"


def supercell(n):
    cell, pos, sp = bcc_supercell(n)
    grid = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    oct_frac = (grid[:, None, :] + OCT_FRAC[None]).reshape(-1, 3)
    oct_axis = np.tile(OCT_AXIS, len(grid))
    return cell, pos, sp, oct_frac, oct_axis


def pair_classes(n, rmax):
    """One representative pair per symmetry class with separation <= rmax (A).
    Carbon 1 sits at the octahedral site (1/2, 1/2, 0) a (axis z)."""
    _, _, _, oct_frac, oct_axis = supercell(n)
    i0 = int(np.flatnonzero(np.all(np.isclose(oct_frac, [.5, .5, 0]), axis=1))[0])
    classes = {}
    for j, f in enumerate(oct_frac):
        if j == i0:
            continue
        d = f - oct_frac[i0]
        d -= n * np.round(d / n)  # minimum image
        dist = A * np.linalg.norm(d)
        if dist > rmax + 1e-6 or np.any(np.abs(np.abs(d) - n / 2) < 1e-9):
            continue  # beyond rmax, or ambiguous half-cell images
        key = canonical(np.round(2 * d).astype(int), int(oct_axis[i0]), int(oct_axis[j]))
        if key not in classes:
            classes[key] = {"site": j, "distance": dist, "multiplicity": 0}
        classes[key]["multiplicity"] += 1
    ordered = sorted(classes.items(), key=lambda kv: (round(kv[1]["distance"], 4), kv[0]))
    return i0, [dict(key=k, **v) for k, v in ordered]


def structure(n, sites):
    cell, pos, sp, oct_frac, _ = supercell(n)
    c_pos = A * oct_frac[list(sites)]
    return cell, np.vstack([pos, c_pos]), list(sp) + [C] * len(sites)


def rotation_to(axis):
    """A cubic rotation mapping z onto the cube axis ``axis``."""
    for r in OPS:
        if round(np.linalg.det(r)) == 1 and axis_of(r, 2) == axis:
            return r
    raise ValueError(axis)


def superposed_start(n, sites, single):
    """Start positions of a cell with carbon at ``sites``: the perfect lattice
    plus the sum of the relaxed single-carbon displacement fields (linear
    superposition), each mapped onto its site by translation and a cubic
    rotation of the tetragonal axis."""
    cell, pos, sp, oct_frac, oct_axis = supercell(n)
    n_fe = len(pos)
    inv = np.linalg.inv(cell)

    def mic(v):
        return v - np.round(v @ inv) @ cell

    s0 = A * np.array([.5, .5, 0])
    u0 = mic(single["positions"][:n_fe] - pos)
    u_c0 = mic(single["positions"][n_fe] - s0)
    new = pos.copy()
    c_new = []
    for j in sites:
        s = A * oct_frac[j]
        r = rotation_to(int(oct_axis[j]))
        rel = mic(pos - s) @ r  # R^T (p - s), row vectors
        # Fe atom of the single cell at s0 + R^T (p - s)
        target = s0 + rel
        d = target[:, None, :] - pos[None, :, :]
        d -= np.round(d @ inv) @ cell
        idx = np.argmin(np.linalg.norm(d, axis=2), axis=1)
        assert np.max(np.linalg.norm(d[np.arange(n_fe), idx], axis=1)) < 1e-6
        new += u0[idx] @ r.T
        c_new.append(s + r @ u_c0)
    return cell, np.vstack([new, c_new]), list(sp) + [C] * len(sites)


def model_params(args):
    """IRON_CARBON_FIT, or the values of a fit checkpoint (``--params``)."""
    values = {}
    if getattr(args, "params", None):
        with open(args.params) as fh:
            values = json.load(fh)["values"]
    return iron_carbon(**values)


def load(out, job):
    path = os.path.join(out, job + ".npz")
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k].item() if d[k].shape == () else d[k] for k in d.files}


def relax(job, cell_, pos, sp, args, seed):
    cell = RsCell(job, cell_, pos, sp, tol=1e-6, accept=1e-5, adjoint_tol=1e-7)
    cell.set_params(model_params(args))
    part = os.path.join(args.out, job + ".part.npz")
    if os.path.exists(part):
        cell.positions = np.load(part)["positions"]
        print(f"{job}: resuming from {part}", flush=True)
    elif args.noise > 0:  # break the symmetry of the start
        rng = np.random.default_rng(seed)
        cell.positions = cell.positions + args.noise * rng.standard_normal(cell.positions.shape)
    t0 = time.time()
    switches = 0
    for _ in range(3):
        steps = 0
        while True:
            out = cell.relax(ftol=args.fmax, maxiter=args.chunk, verbose=args.verbose)
            steps += cell.n_steps
            np.savez(part, positions=cell.positions)
            if cell.max_force < args.fmax or steps >= args.steps or cell.n_steps == 0:
                break
        e = out["energy"]
        # a lower magnetic state at the relaxed positions?
        cell.fe_moment = 2.4
        best = cell.ground_state(moments=(2.0, 2.8), mixings=(None,))
        print(f"{job}: relaxed E {e:.5f}  fmax {cell.max_force:.4f}  "
              f"ground state {best['energy']:.5f}", flush=True)
        if best["energy"] > e - 1e-3:
            break
        switches += 1
    out = cell.out
    m = np.asarray(out["moment"]).reshape(cell.n, -1)
    np.savez(os.path.join(args.out, job + ".npz"), positions=cell.positions,
             species=np.asarray(sp), cell=np.asarray(cell_), energy=out["energy"],
             max_force=cell.max_force, moments=m, charge=np.asarray(out["charge"]),
             seconds=time.time() - t0, ground_state_switches=switches)
    if os.path.exists(part):
        os.remove(part)
    print(f"{job}: E = {out['energy']:.6f} eV, max force {cell.max_force:.4f} eV/A, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


def run_job(job, args):
    if load(args.out, job) is not None:
        print(f"{job}: done already")
        return
    i0, classes = pair_classes(args.n, args.rmax)
    if job == "ref":
        cell, pos, sp = structure(args.n, [])
        cell_ = RsCell(job, cell, pos, sp)
        cell_.set_params(model_params(args))
        out = cell_.ground_state()
        np.savez(os.path.join(args.out, job + ".npz"), positions=pos, species=np.asarray(sp),
                 cell=cell, energy=out["energy"], max_force=0.0,
                 moments=np.asarray(out["moment"]).reshape(len(pos), -1))
        print(f"ref: E = {out['energy']:.6f} eV")
        return
    if job == "single":
        sites, seed = [i0], 0
    elif job.startswith("pair_"):
        k = int(job.split("_")[1])
        sites, seed = [i0, classes[k]["site"]], k + 1
    else:
        raise SystemExit(f"unknown job {job}")
    single = load(args.out, "single")
    if job != "single" and single is not None and args.superpose:
        cell, pos, sp = superposed_start(args.n, sites, single)
    else:
        cell, pos, sp = structure(args.n, sites)
    relax(job, cell, pos, sp, args, seed)


def describe(d, n_fe):
    """Final C-C distance and the Fe neighbours of each carbon."""
    pos, cell = d["positions"], d["cell"]
    inv = np.linalg.inv(cell)

    def mic(v):
        return v - np.round(v @ inv) @ cell

    c = pos[n_fe:]
    cc = float(np.linalg.norm(mic(c[1] - c[0]))) if len(c) == 2 else None
    shells = []
    for x in c:
        r = np.sort(np.linalg.norm(mic(pos[:n_fe] - x), axis=1))
        shells.append(f"{np.sum(r < 1.8)}@<1.8 {np.sum((r >= 1.8) & (r < 2.3))}@1.8-2.3")
    m_c = d["moments"][n_fe:].sum(axis=1)
    return cc, shells, m_c


def report(args):
    _, classes = pair_classes(args.n, args.rmax)
    ref, single = load(args.out, "ref"), load(args.out, "single")
    if ref is None or single is None:
        raise SystemExit("need ref and single")
    n_fe = 2 * args.n ** 3
    e_sol = single["energy"] - ref["energy"]
    print(f"E(Fe{n_fe}C) - E(Fe{n_fe}) = {e_sol:.5f} eV  (single fmax {single['max_force']:.4f})")
    rows = []
    print(f"{'k':>3} {'pair':<28} {'d0 (A)':>7} {'mult':>4} {'d (A)':>6} {'E_b (eV)':>9}  "
          f"{'fmax':>6}  C environments")
    for k, cl in enumerate(classes):
        d = load(args.out, f"pair_{k}")
        if d is None:
            print(f"{k:>3} {label(cl['key']):<28} {cl['distance']:7.3f} {cl['multiplicity']:>4}   (not run)")
            continue
        e_b = d["energy"] - 2 * single["energy"] + ref["energy"]
        cc, shells, m_c = describe(d, n_fe)
        print(f"{k:>3} {label(cl['key']):<28} {cl['distance']:7.3f} {cl['multiplicity']:>4} "
              f"{cc:6.3f} {e_b:+9.4f}  {d['max_force']:6.4f}  {' | '.join(shells)}")
        rows.append({"k": k, "label": label(cl["key"]), "d_half": list(cl["key"][0]),
                     "axis2": AXIS_NAME[cl["key"][1]], "distance0": cl["distance"],
                     "multiplicity": cl["multiplicity"], "distance": cc, "E_b": e_b,
                     "max_force": float(d["max_force"]), "c_moments": [float(x) for x in m_c],
                     "environment": shells})
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"n": args.n, "solution_cell": e_sol, "pairs": rows}, fh, indent=1)


def rigid(args):
    """Unrelaxed pair binding (one self-consistent state per cell, from a
    Stoner start with Fe moments 2.8 muB), optionally with Fe-C model
    parameters overridden (``--set name=value``): the cell-size and
    term-by-term checks of docs/carbon-pairs.md."""
    vals = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.set}
    p = iron_carbon(**vals)
    i0, classes = pair_classes(args.n, args.rmax)

    def solve(sites):
        cell, pos, sp = structure(args.n, sites)
        c = RsCell("rigid", cell, pos, sp)
        c.set_params(p)
        c.fe_moment = 2.8
        o = c.solve()
        return o["energy"], float(np.sum(o["moment"]))

    e0, m0 = solve([])
    e1, m1 = solve([i0])
    print(f"n={args.n} {vals}: E(FeC) - E(Fe) = {e1 - e0:.4f} eV, dM = {m1 - m0:+.3f} muB", flush=True)
    for k, cl in enumerate(classes):
        if cl["distance"] < args.rmin:
            continue
        e2, m2 = solve([i0, cl["site"]])
        print(f"  {label(cl['key']):<28} {cl['distance']:6.3f} A  E_b {e2 - 2 * e1 + e0:+.4f} eV  "
              f"dM2 - 2 dM1 {(m2 - m0) - 2 * (m1 - m0):+.3f} muB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("what", choices=["pairs", "run", "report", "rigid"])
    ap.add_argument("jobs", nargs="*")
    ap.add_argument("--n", type=int, default=4, help="cubic cells per edge")
    ap.add_argument("--rmax", type=float, default=4.6, help="largest C-C separation (A)")
    ap.add_argument("--fmax", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--chunk", type=int, default=15)
    ap.add_argument("--noise", type=float, default=0.01, help="random start displacement (A)")
    ap.add_argument("--superpose", action=argparse.BooleanOptionalAction, default=True,
                    help="start pairs from the superposed single-carbon displacements")
    ap.add_argument("--rmin", type=float, default=2.4, help="rigid: smallest separation (A)")
    ap.add_argument("--set", nargs="*", default=[], help="rigid: Fe-C parameter overrides name=value")
    ap.add_argument("--params", help="fit checkpoint (JSON with 'values') instead of IRON_CARBON_FIT")
    ap.add_argument("--json")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.what == "pairs":
        _, classes = pair_classes(args.n, args.rmax)
        for k, cl in enumerate(classes):
            print(f"pair_{k:<3} {label(cl['key']):<28} {cl['distance']:6.3f} A  x{cl['multiplicity']}")
    elif args.what == "run":
        for job in args.jobs:
            run_job(job, args)
    elif args.what == "rigid":
        rigid(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
