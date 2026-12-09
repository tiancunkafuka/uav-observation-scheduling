# Structural Decomposition and Boundary-Arc Bounds for Synchronized Scheduling with Continuous Station Placement

Code and data for the paper **"Structural Decomposition and Boundary-Arc Bounds for
Synchronized Scheduling with Continuous Station Placement"** (submitted to
*Computers & Operations Research*).

The problem: five ground vehicles carrying gimbal cameras must jointly observe three
stationary airborne targets in a 100 m × 100 m urban field with five rectangular
buildings; each target requires two vehicles to dwell on it synchronously for 5 s.
Every vehicle--target station must be chosen from a continuous, nonconvex observable
region (elevation limits, building shadows, clearance offsets, field edges), and the
objective is the makespan. The benchmark is the public synthetic instance of the
ShuWei Cup 2026 national mathematical modeling competition, Problem B (full geometry
in the paper, Table "Benchmark geometry"; reproduced by `code/common.py`).

The codebase provides:

- a shared geometry/simulation core ([`code/common.py`](code/common.py)) implementing
  the field, buildings, line-of-sight occlusion, clearance offsets, and the gimbal
  slewing model;
- the boundary-optimality theorem check, the five boundary-arc primitives, and the
  certified one-dimensional arc search;
- the structural decomposition (Lemma on the acyclic, degree-bounded assignment
  family, exact 360-structure enumeration, analytic LB4 pruning);
- the lower-bound hierarchy (LB1 pairing bound, LB2 chain-cover relaxation,
  LB4 structural pruning) and the Lipschitz grid-to-continuous transfer;
- CP-SAT structure-pinned certification, continuous multi-start local search,
  genetic structure generation, and the structure-level ALNS baseline;
- random-instance generators (all 21 instances shipped with their seeds), the
  15 independent scarce-regime instances, rescheduling experiments, and all
  figure-generation scripts.

Key certified numbers of the paper (reproduced by the scripts below): closure
incumbent **10.3521 s**, strictly feasible upper bound **10.4134 s**, global
chain-cover lower bound **LB2 = 8.0020 s** (global gap 2.41 s / 23.2 %), LB4 pruning
**216 of 360** structures, **144** structures evaluated.

All scripts are plain Python and run without command-line arguments unless noted
below.

## Repository layout

```
code/        experiment and verification scripts
results/     precomputed inputs (visibility grids, safe tau table) and all outputs
results/instances/   the 21 random instances (6 head + 15 independent) as JSON
figs/        figure outputs (PNG + PDF, created on demand)
```

## Requirements

- Python ≥ 3.13 (developed and tested on 3.13.5, Windows; Linux/macOS should work)
- Install dependencies: `pip install -r requirements.txt`
  (CP-SAT version 9.15.6755 is pinned because it is the version reported in the paper.)

## Quick start (sanity check)

```bash
cd code
python sci_cpsat_compare.py selfcheck
```

This pins the paper's optimal schedule into the CP-SAT model and verifies that it is
expressible. Expected output: `OPTIMAL`, makespan **10.3700 s** (the paper's
CP-SAT seed-neighborhood proof; the published-grid baseline of the benchmark is
10.3702 s). Runtime: a few seconds.

## Reproducing the paper's results

All commands are run from `code/` (data is read from `../results/` relative to the
scripts). Run times below are from a 2026 desktop PC and are indicative only.

### Geometry, visibility and the boundary theorem

| Script | What it verifies |
| --- | --- |
| `python sci_boundary_theorem.py` | Boundary-optimality theorem check: optimal stations lie in {initial position} ∪ observable-region boundary (15/15 pairs, ≈ 20 min) |
| `python sci_boundary_gap.py` | Grid-boundary ↔ arc-boundary consistency check (completeness of the arc primitives) |
| `python sci_cutlocus_check.py` | Cut-locus check for the boundary characterization |
| `python sci_threshold_sweep.py` | Theorem condition-failure robustness sweep (results: `sci_threshold_sweep.csv`) |

### Boundary-arc certificates and lower bounds

| Script | What it verifies |
| --- | --- |
| `python sci_arc_bisect.py` | One-dimensional arc optimization via Lipschitz branch-and-bound; certified arc minima |
| `python sci_arc_bisect_verify.py` | Independent dense re-scan of the arc B&B results (0.01 m) |
| `python sci_bc_arc_bounds.py` | B/C-arc bounds at the arc resolution |
| `python sci_benchmark_lb2.py` | Benchmark global chain-cover bound LB2 = 8.0020 s (fixed tau-min code) |
| `python sci_lb2.py` | LB2 chain-cover relaxation for random instances (abundant and scarce regimes) |
| `python sci_lb2_matching.py` | LB2-guided structure via Hungarian min-cost chain--vehicle matching (fixes the Lc greedy-assignment gap) |
| `python sci_lb2_arc.py` | Arc-restricted LB2 tightening experiment (negative result, discussed in the paper) |

### Structural counting, exclusion chains and idle vehicles

| Script | What it verifies |
| --- | --- |
| `python sci_benchmark_sm.py` | 360-structure enumeration and counting, exclusion-chain derivations (benchmark supplementary material) |
| `python sci_excl_chains.py` | Exclusion-chain lower bounds with the fixed tau-min (three-task-vehicle and idle families) |
| `python sci_idle_check.py` | Full enumeration and evaluation of the 4320 idle-vehicle structures |
| `python sci_idle_refine.py` | Multi-start local refinement of the top-30 idle structures (empirical exclusion) |
| `python sci_deadlock_audit.py` | Static deadlock screening of structures |

### Certification chain and continuous optimization

| Script | What it verifies |
| --- | --- |
| `python sci_cont_sweep.py` | Full 360-structure sweep with LB4 pruning (the benchmark certificate, ≈ 100 min) |
| `python sci_cont_sched.py` | Continuous per-structure station optimization (multi-start local search) |
| `python sci_cpsat_compare.py exact` | CP-SAT per-structure certification (≈ 75 s for the optimal structure) |
| `python sci_cpsat_compare.py euclid` | CP-SAT comparison on the Euclidean-metric candidate set |
| `python sci_lipschitz_check.py quick` | Lipschitz-transfer layer constants and windows (≈ 1 min) |
| `python sci_lipschitz_check.py full` | Quick checks + 12-permutation CP-SAT re-verification (≈ 8 min) |

### Genetic structure generation

| Script | What it produces |
| --- | --- |
| `python sci_ga_structure.py` | GA over the assignment layer (head runs, seed_off = 0; results: `sci_ga_structure.json`) |
| `python sci_ga_multiseed.py` | Multi-seed stability runs (seed_off 1..k; results: `sci_ga_multiseed*.json`) |
| `python sci_ga_recertify.py` | CP-SAT certificates for the multi-seed best structures |
| `python sci_ga_polish.py` | Extract stations from the CP-SAT proof and polish continuously (the Mc 17.4 ms case) |
| `python sci_ga_verify.py` | Independent event-simulator cross-check of the GA best structures |

### Baselines and rescheduling

| Script | What it produces |
| --- | --- |
| `python sci_baseline_greedy.py` | Naive greedy baseline (nearest-p assignment, shuffled restarts, no continuous refinement) |
| `python sci_alns_baseline.py` | Structure-level ALNS baseline, single seed (≈ 24 min per run) |
| `python sci_alns_multiseed.py <seed>` | ALNS baseline, per-seed run (seeds 7/11/23/42; results: `sci_alns_multiseed_*.json`) |
| `python sci_resched.py` | Partial-rescheduling scenarios of the paper |
| `python sci_revision_exps.py` | E1–E3 experiments (safety retreat, parameter perturbation, detection latency) |
| `python sci_grid_ablation.py` | Ablation: continuous/refined-grid vs. coarse-grid variants |
| `python sci_grid_ablation_005.py` | Ablation at 0.05 m resolution (requires regenerating the 0.05 m masks, see below) |

### Random and independent instances

| Script | What it produces |
| --- | --- |
| `python sci_instances.py` | Instance generator (fixed seeds) + single-target pointing-time scaling study |
| `python sci_inst_sched.py` | Full pipeline on the six head instances (S/M/L abundant, Sc/Mc/Lc scarce) |
| `python sci_inst_multiseed.py S` | Twenty fresh seeds per scale (S/M/L, seeds 101–120 of the generator) |
| `python sci_cor_instances.py` | The 15 independent scarce-regime instances (seeds 20261601–20261805) |
| `python sci_cor_lb2_refix.py` | LB1/LB2 for the 15 independent instances with the fixed tau-min code |
| `python sci_cor_lc5_finish.py` | GA + CP-SAT completion for Lc instance 5 |
| `python sci_cor_merge.py` | Merge into the final table `sci_cor_instances_final.json` |
| `python paper_tables.py` | Regenerate the exact numeric tables used in the paper |

### Figures

| Script | Output |
| --- | --- |
| `python sci_figs.py` | Field/deployment and candidate-compression figures |
| `python sci_fig2_pipeline.py` | Method pipeline flow chart |
| `python sci_fig3_convergence.py` | Local-search convergence figure |
| `python sci_fig4_compression.py` | Candidate-space compression figure |
| `python sci_fig6_mission.py` | Mission/task-graph figure |

Figures are written to `../figs/` (created on demand) as PNG and PDF.

## Data files in `results/`

- `instances/` — the 21 random instances as JSON with their seeds: the six head
  instances (`inst_S/M/L` abundant, `inst_Sc/Mc/Lc` scarce) and the 15 independent
  scarce-regime instances (`cor_{Sc,Mc,Lc}_{0..4}`).
- `q1_grid_T{1,2,3}.npz` — precomputed 0.1 m visibility grids (per station cell:
  observable for target *a* or not, plus per-cell metrics). These encode the
  geometry/elevation/LOS scan described in the paper.
- `q1_grid_T{1,2,3}_v3.npz` — regenerated grids used by the ablation scripts
  (identical content, re-derived after a mask audit). Both the v3 and the 0.05 m
  grids can be regenerated from geometry with `python sci_grid_005_mask.py 0.1`
  and `python sci_grid_005_mask.py 0.05`, respectively.
- `sci_tau_region.json` — the safe τ table (minimum slewing time over the observable
  region per vehicle–target pair, with the Lipschitz correction applied).
- `benchmark_lb.json` — benchmark global lower bounds (fixed tau-min).
- `sci_alns_multiseed_{7,11,23,42}.json` — ALNS baseline, four seeds
  (10.8296 / 10.3545 / 10.8296 / 10.3545 s).
- `sci_ga_structure.json`, `sci_ga_multiseed{,_sc,_lc,_extra}.json`,
  `sci_ga_recertify.json`, `sci_ga_polish.json` — genetic-search results and
  certificates.
- `sci_cor_instances_final.json` — the 15 independent instances: UB, corrected LB2,
  gap, CP-SAT certificate, wall-clock time (the independent-instance table of the
  paper).
- `sci_cor_lb2_refix.json`, `sci_cor_lc5.json` — intermediate files of the
  independent-instance recomputation.
- `sci_threshold_sweep.csv` — the threshold-sensitivity sweep data.
- `lb2_fixed.json`, `lb2_fixed_abundant.json` — LB2 outputs on the scarce and
  abundant head instances.

The 0.05 m masks used by `sci_grid_ablation_005.py` are **not** shipped (≈ 54 MB
each); regenerate them with:

```bash
python sci_grid_005_mask.py 0.05
```

(This is a slow grid scan — run it only if you need the 0.05 m ablation.)

## Notes

- Console output is forced to UTF-8 by `common.py`; on Windows, use a UTF-8-capable
  terminal (VSCode's integrated terminal, Git Bash, or `chcp 65001` in cmd).
- The scripts print Chinese labels in places; all source files are UTF-8.
- `sci_lipschitz_check.py` step (4) cross-checks against the historical
  certification log when that file is present; it is not shipped, so in this
  repository the step prints the paper's certification counts instead
  (n_eval = 144, n_cp = 3, n_skip = 216; see the paper's certificate-status table).
- The original competition-format solution (ShuWei Cup 2026, Problem B) is not part
  of this repository; the present code is the journal-version pipeline built on the
  same model core.

## Citation

To be added once the paper is published.

## License

MIT — see [LICENSE](LICENSE).
