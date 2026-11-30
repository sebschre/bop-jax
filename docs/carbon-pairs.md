# Carbon-carbon pairs in iron

Two carbon atoms in octahedral sites of bcc iron with the iron-carbon BOP
(`IRON_CARBON_FIT`, see [Iron-carbon](iron-carbon.md)) on
[bopfox-rs](../bopfox-rs/README.md). This is the check before a study of
several carbon atoms at a screw dislocation (the follow-up to
[Carbon at a screw dislocation](carbon-dislocation.md)): the arrangement of
several carbons at a core is set by their mutual interaction, and the Fe-C
cross terms were fitted to single-carbon properties and cementite only, no
C-C pairs in iron. Script: `examples/carbon_pairs_rs.py`; data in
`figures/carbon_pairs.json`.

**Result: the model's C-C interaction in iron is strongly repulsive at every
separation up to 5.7 A (+0.4 to +1.0 eV beyond the first two shells, where
DFT values are of the order of 0.1 eV), and the repulsion comes from the
electronic (bond) part of the Fe-C model. It is not a cell-size, magnetic
state or embedding artefact. A multi-carbon study with this model would be
dominated by it. A refit of the Fe-C cross terms against DFT pair energies
(below) does not remove it: with the single carbon kept relaxed, the ten
fitted parameters move the far pairs by less than 0.1 eV. This is a limit of
the model's functional form, and the potential is not suitable for
quantitative multi-carbon energetics.**

## Setup

- 4 x 4 x 4 cubic cells of the Egorov iron (128 Fe, the cell of the DFT pair
  studies), a = 2.8394 A, fixed cell, every atom relaxed to 0.01 eV/A on the
  exact forces (`RsCell.relax`), then checked against cold starts with Fe
  moments 2.0 and 2.8 muB for a lower magnetic state (none was found).
- `E_b = E(Fe128 C2) - 2 E(Fe128 C) + E(Fe128)`, negative when the pair
  attracts.
- The pairs within 4.6 A fall into 12 classes under the cubic group
  (separation and the two tetragonal axes, both orderings of the carbons).
  Labels: separation in units of a/2, first carbon's axis z, `_z<b>` the
  axis of the second.
- Each pair starts from the two relaxed single-carbon displacement fields
  superposed (mapped onto each site by translation and a cubic rotation);
  15-35 min per pair on 2 cores, against 32 min for the single carbon from
  the perfect lattice.
- The single carbon stopped at 0.08 eV/A, with the energy converged to
  10 ueV over the last steps.

## Relaxed pair energies

| pair | d before / after relaxation (A) | multiplicity | E_b (eV) |
|---|---|---|---|
| `<100>_zy` | 1.42 / - | 4 | no self-consistent state |
| `<110>_zx` | 2.01 / 1.90 | 8 | +1.85 |
| `<111>_zz` | 2.46 / 2.55 | 8 | +0.51 |
| `<200>_zz` (-2,0,0) | 2.84 / 2.93 | 4 | +0.52 |
| `<200>_zz` (0,0,-2) | 2.84 / 3.21 | 2 | +1.03 |
| `<210>_zx` | 3.18 / 3.38 | 16 | +0.73 |
| `<211>_zy` | 3.48 / 3.46 | 16 | +0.59 |
| `<220>_zz` (-2,-2,0) | 4.02 / 4.08 | 4 | +0.42 |
| `<220>_zz` (-2,0,-2) | 4.02 / 4.10 | 8 | +0.68 |
| `<300>_zy` | 4.26 / 4.38 | 4 | +0.78 |
| `<221>_zx` | 4.26 / 4.35 | 16 | +0.68 |
| `<310>_zx` | 4.49 / 4.50 | 16 | +0.64 (0.14 eV/A left) |

- **Every pair repels**, and the repulsion does not decay over 2.5-4.5 A.
  The C-C terms of the model end at 2.2 A, so beyond the `<110>` pair
  the carbons interact only through iron.
- Each carbon keeps its bulk environment (two Fe at < 1.8 A, four at
  1.8-2.3 A) and its moment (-0.22 to -0.24 muB; -0.14 in `<110>`).
- `<100>_zy` (two carbons 1.42 A apart, sharing an Fe neighbour): no
  self-consistent state, neither from the superposed start (residual 23)
  nor from the perfect lattice (residual 290). The model fails here much
  as it did for carbon in the hard-core prism.
- From memory, not checked against the papers (arxiv was not reachable):
  DFT (Domain, Becquart and Foct, PRB 69, 144112 (2004), 128-atom cells)
  finds strong repulsion for the closest pairs and small interactions,
  of the order of 0.1 eV and of both signs, beyond about 3 A, with one or
  two weakly attractive configurations.

## Where the repulsion comes from

The unrelaxed (rigid) pair energies (`carbon_pairs_rs.py OUT rigid`, one
self-consistent state per cell) separate the electronic part from
elasticity and the cell size.

| pair | d (A) | rigid, 54 Fe | rigid, 128 Fe | rigid, 250 Fe | relaxed, 128 Fe |
|---|---|---|---|---|---|
| `<111>_zz` | 2.46 | +0.12 | -0.02 | -0.07 | +0.51 |
| `<200>_zz` (-2,0,0) | 2.84 | +0.47 | +0.22 | +0.11 | +0.52 |
| `<200>_zz` (0,0,-2) | 2.84 | +0.30 | +0.44 | +0.38 | +1.03 |
| `<220>_zz` (-2,-2,0) | 4.02 | +0.42 | -0.06 | -0.18 | +0.42 |
| `<220>_zz` (-2,0,-2) | 4.02 | +0.94 | +0.68 | +0.57 | +0.68 |
| `<310>_zx` | 4.49 | | +0.62 | +0.43 | |
| `<400>_zz` | 5.68 | | | +0.55 | |

- **Not the cell size.** Unrelaxed, `E(FeC) - E(Fe)` is -4.969, -5.287 and
  -5.321 eV in 54, 128 and 250 Fe cells. The single carbon is converged to
  0.03 eV at 128 Fe, and at 250 Fe the pairs still repel by +0.4 to +0.6 eV
  out to 5.7 A.
- **Not elasticity.** The rigid `<220>_zz` (-2,0,-2) pair repels by the same
  +0.68 eV as the relaxed one. Relaxation adds repulsion to the
  `<111>`, `<200>` and (-2,-2,0) pairs: an elastic part on top.
- **Not a magnetic branch.** Re-solving the relaxed `<111>`, `<200>` and
  `<220>` pairs from the single-carbon shifts superposed on both sites gives
  the same states (to 0.1 meV). The Fermi level moves by +0.03 eV per carbon
  (128 Fe), and carbon's shell occupations do not change.
- **Not the embedding.** With the densities that carbon adds on Fe (and Fe
  on C) set to zero, the rigid pair energies change by at most 0.07 eV
  (`<200>`), and not at all for the 4-4.5 A pairs.
- **It sits on the iron between the carbons.** Split per atom (rigid,
  128 Fe), the non-additive energy of the repulsive 4-4.5 A pairs is on the
  Fe atoms 2.3-3.5 A from a carbon (+0.35 to +0.48 eV), less on the
  nearest Fe and none on the carbons. Those are the Fe atoms near the
  edge of the Fe-C range (taper 2.5-3.0 A) and within the moment
  expansion of both carbons.
- **The magnetism is not additive.** Two carbons remove 2.5-3.5 muB less
  moment than twice one carbon, about independently of their separation
  (2.5-5.7 A) and the cell (128 and 250 Fe). The extra moment sits mostly
  on the Fe nearest each carbon (+0.06 to +0.13 muB each): a carbon with a
  partner anywhere in the cell quenches its neighbours less than an
  isolated one. A coupling that does not decay with separation points to
  the band (bond) energy of the Fe d electrons, which is where the
  repulsion is; which term (the d-sp hopping range, the onsite level
  e_c, the moments of the expansion) is not yet resolved.

### Term by term

`examples/_carbon_pairs_terms.py`: unrelaxed pair energies (128 Fe) with
one term changed at a time.

| variant | E(FeC) - E(Fe) | `<111>` | `<200>` (-2,0,0) | `<220>` (-2,0,-2) | `<220>` (-2,-2,0) | `<310>` |
|---|---|---|---|---|---|---|
| model | -5.287 | -0.017 | +0.216 | +0.684 | -0.058 | +0.623 |
| non-magnetic | -5.322 | -1.012 | -1.142 | -0.426 | -1.507 | -0.426 |
| Fe Hubbard 8 -> 30 eV | -5.276 | -0.019 | +0.217 | +0.682 | -0.059 | +0.621 |
| e_c + 1 eV | -5.444 | +0.114 | +0.315 | +0.658 | +0.027 | +0.605 |
| Fe-C bonds x 0.8 | -2.250 | -0.402 | -0.203 | +0.552 | -0.479 | +0.483 |
| Fe-C range 2.6/0.4 A | -5.287 | -0.017 | +0.216 | +0.684 | -0.058 | +0.623 |
| carbon Hubbard x 3 | -5.304 | +0.011 | +0.240 | +0.679 | -0.039 | +0.619 |

- **Without magnetism the far pairs attract** by 0.4-1.5 eV: the
  interaction is as large and as long-ranged, with the opposite sign. It
  goes through the response of the Fe d band, and its sign through the
  magnetic state.
- Charge (both Hubbard terms), the carbon level and a 20 % weaker bond
  leave the 4-4.5 A pairs at +0.5 to +0.7 eV. The shorter range changes
  nothing unrelaxed: carbon's six Fe neighbours (1.42, 2.01 A) are inside
  both ranges and the next shell (3.17 A) outside both. **Carbon couples
  to six Fe atoms only**; in the repulsive pairs an Fe neighbour of one
  carbon is a first or second Fe neighbour of the other's, so the
  interaction is carried over one or two Fe-Fe bonds, through the strong
  quench of the axial neighbours (2.87 -> 2.08 muB).
- **The iron itself is short-ranged.** Divacancies in the same cell
  (`examples/_divacancy_rs.py`, unrelaxed): -0.30 eV (1NN), -0.16 eV (2NN),
  and within 0.03 eV of zero from the third to the sixth neighbour. The
  long range is specific to how carbon perturbs the d band.

### Can a refit remove it?

`examples/_carbon_pairs_sensitivity.py`: derivatives of the unrelaxed
energies (54 Fe) with respect to the logarithm of each Fe-C parameter
(eV per unit relative change).

| parameter | E(FeC) - E(Fe) | `<111>` | `<200>` (-2,0,0) | `<200>` (0,0,-2) | `<220>` (-2,0,-2) | `<220>` (-2,-2,0) |
|---|---|---|---|---|---|---|
| e_c | -0.08 | +0.18 | +0.16 | +0.18 | -0.01 | +0.15 |
| sds | -1.06 | +0.33 | +1.03 | +0.41 | +0.03 | +0.63 |
| pds | +4.56 | -0.87 | +0.30 | -1.58 | -0.23 | +0.08 |
| pdp | -11.26 | +0.50 | +1.83 | +0.60 | -0.54 | +1.14 |
| decay | -4.78 | +0.96 | +0.35 | +1.71 | +0.21 | +0.63 |
| decay_pi | -10.55 | -0.13 | +1.55 | +0.23 | -0.94 | +0.78 |
| pair | +18.54 | 0 | 0 | 0 | 0 | 0 |
| pair_decay | +13.51 | 0 | 0 | 0 | 0 | 0 |
| rho_fe | -3.28 | +0.18 | +0.09 | +0.17 | 0 | +0.05 |
| rho_c | -5.67 | 0 | 0 | 0 | 0 | 0 |
| hubbard_c | -0.03 | +0.04 | +0.03 | +0.04 | -0.01 | +0.03 |

The bond integrals and their decays move the pair energies by up to
1.8 eV per unit relative change, with signs that differ between pairs,
while the pair term and the density on carbon move the solution energy
and none of the pair energies: a fit can reshape the pair interaction and
keep the single-carbon properties. The far pair (-2,0,-2) responds
weakly (-0.5 to -0.9 eV per doubling of pdp or decay_pi), so removing
its +0.7 eV takes large changes of the pi bond.

### Refit against DFT pair energies

`examples/fit_iron_carbon_pairs.py` adds seven C-C binding energies to the
targets of `fit_iron_carbon.py`: the 54-atom column of Table VIII of Domain,
Becquart and Foct, PRB 69, 144112 (2004) (same cell as the model, so both
carry the same periodic images), with the sign changed (positive =
repulsion). The free parameters are the ten of the table above without
`hubbard_c`. Relaxing seven pairs per evaluation is too slow, so the fit
runs in outer iterations: relax at the current parameters, fit with
geometries held, re-relax.

| DFT config | job | d / a0 | DFT 54 | DFT 128 | model start | fit 1, frozen | fit 1, re-relaxed | fit 2 (best) |
|---|---|---|---|---|---|---|---|---|
| 1 | pair_1 | 0.71 | +0.94 | +0.65 | +2.04 | +1.29 | +2.01 | +1.91 |
| 2 | pair_2 | 0.87 | +0.42 | +0.09 | +0.67 | +0.14 | +0.81 | +0.76 |
| 3 | pair_4 | 1 (along axis) | +2.28 | +1.67 | +1.30 | +1.08 | +1.83 | (+3.47) |
| 4 | pair_3 | 1 (across) | +0.17 | +0.09 | +0.86 | +0.29 | +1.02 | +0.95 |
| 5 | pair_5 | 1.12 | +0.14 | -0.13 | +0.99 | +0.36 | +1.07 | +1.03 |
| 6 | pair_7 | 1.41 | +0.20 | -0.14 | +1.02 | +0.39 | +1.13 | +1.14 |
| 7 | pair_10 | 1.73 | +0.09 | -0.16 | +1.12 | +0.45 | +1.06 | +1.08 |

(eV, 54-Fe cells.)

- **Fit 1 (frozen geometries)** reached cost 107 from 390 and appeared to
  bring the far pairs to +0.3 to +0.45 eV. Re-relaxing at its parameters
  put them back at +1.0 to +1.1 eV. The cause: the frozen single-carbon
  cell, whose energy enters every pair energy twice, sat 0.41 eV above its
  minimum at the new parameters, which lowered every binding energy by
  about 0.8 eV. The fit had drifted towards parameters that enlarge this
  error (stiffer carbon: P axial 9.3 -> 10.9, barrier 1.19 -> 1.35 eV). The
  re-relaxed pair cells are correctly relaxed: from the ideal lattice they
  relax by twice the single carbon's 5.47 eV, and the superposition of two
  single-carbon fields is within 0.1 eV of the relaxed far pairs. Even
  unrelaxed, the far pair 7 binds at +0.97 eV.
- **Fit 2** (`--relax-single`) relaxes the single carbon at every
  evaluation and builds each pair cell from two copies of its displacement
  field, plus the per-pair difference to the full relaxation at the start
  (-0.1 eV for the far pairs; -0.50 eV for config 1 and -3.98 eV for config
  3, whose carbons share an Fe neighbour, so those two are unreliable away
  from the start). Tolerances on the barrier (0.05 eV) and cementite
  pressure (2 GPa) tightened. After 16 evaluations the cost went from 524 to
  511, the far pairs 4-7 moved by less than 0.07 eV, the barrier from 1.35
  to 1.30 eV. The fit was stopped there.

The far-pair repulsion comes from the iron d-band magnetic response to
carbon (see the non-magnetic variant above), which the Fe-C bond integrals,
their decays, the pair term and the embedding densities do not control
once the single carbon is held at equilibrium. Removing it would need the
magnetic terms themselves (Stoner coupling around carbon, the carbon
Hubbard term) in the fit, at the risk of the pure-Fe magnetism, or an
explicit, empirical C-C pair correction.

## What this means

- **For the multi-carbon dislocation study:** with this model, carbons
  avoid each other by about 0.5 eV at every separation that fits in a
  short screw segment. That would rule out chains, ordering and clustering
  at the core, as an artefact of the model.
- **For the model:** the Fe-C cross terms were fitted on Fe16C cells,
  where every carbon has periodic images at 2a = 5.68 A. At that distance
  the pair repulsion found here is still +0.55 eV (`<400>_zz`, rigid, 250
  Fe), so the fitted solution energy and the migration barrier carry an
  image interaction of a few tenths of an eV that the dilute limit does
  not. Fitting in 128-atom cells, with C-C pair energies from DFT in the
  target set, was tried (above) and does not reach the DFT values with
  these parameters. The 1.42 A pair also has no self-consistent state.
- **Use:** the potential is fine for single carbon and for the dislocation
  results of [Carbon at a screw dislocation](carbon-dislocation.md). For
  several carbons, it overestimates the C-C repulsion by about 0.9 eV at
  2.9-5 A (DFT 54-atom values 0.1-0.2 eV, 128-atom values about -0.15 eV);
  multi-carbon configurations from it are not quantitative, and an apparent
  avoidance of carbon-carbon neighbours at a core would be an artefact.
  `IRON_CARBON_FIT` is unchanged.

## Running

```bash
OUT=runs/carbon_pairs
uv run python examples/carbon_pairs_rs.py $OUT pairs            # the 12 classes
uv run python examples/carbon_pairs_rs.py $OUT run ref single   # first
for k in $(seq 0 11); do uv run python examples/carbon_pairs_rs.py $OUT run pair_$k; done
uv run python examples/carbon_pairs_rs.py $OUT report --json docs/figures/carbon_pairs.json
# unrelaxed checks: cell size, and terms switched off
uv run python examples/carbon_pairs_rs.py $OUT rigid --n 5 --rmax 6
uv run python examples/carbon_pairs_rs.py $OUT rigid --n 4 --rmax 4.6 \
    --set rho_fe=0 rho_gauss_fe=0 rho_c=0 rho_gauss_c=0
```

Jobs are written to `$OUT/<job>.npz` and skipped when present; interrupted
relaxations resume from `<job>.part.npz`. Two jobs run well in parallel with
`RAYON_NUM_THREADS=2` each on 4 cores.

The refit (outer iteration: relax `ref`, `single` and the seven DFT pairs
with `--n 3 --rmax 5.0 --params ck.json` into `OUTER`, then):

```bash
uv run python examples/fit_iron_carbon_pairs.py OUTER --start ck.json \
    --checkpoint next.json --relax-single --tol "E saddle - oct=0.05"
```
