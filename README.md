# UAV Cooperative Observation Scheduling with Certified Solutions

Code for the paper **"[paper title to be inserted upon acceptance]"** (submitted to *Drones*),
which studies a cooperative observation scheduling problem for two camera UAVs over a
100 m × 100 m urban field with five buildings: choose observation stations for each target
visit so that both vehicles dwell on the target synchronously, while minimizing the overall
makespan. The codebase provides:

- a shared geometry/simulation core ([`code/common.py`](code/common.py)) implementing the
  field, buildings, LOS occlusion and gimbal slewing model;
- the boundary-arc characterization and certificates described in the paper;
- a CP-SAT-based per-structure certification layer;
- continuous local search, lower bounds, random-instance generators, rescheduling
  experiments, and all figure-generation scripts.

All scripts are plain Python and run without any command-line arguments unless noted below.

## Repository layout

```
code/        experiment and verification scripts
results/     input data (precomputed visibility grids and the τ table);
             outputs of the scripts are also written here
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
expressible. Expected output: `OPTIMAL`, makespan **10.3700 s** (the paper's certificate
value 10.3702 s, within rounding). Runtime: a few seconds.

## Reproducing the paper's results

All commands are run from `code/` (data is read from `../results/` relative to the scripts).
Run times below are from a 2026 desktop PC and are indicative only.

### Geometry, visibility and the boundary lemma

| Script | What it verifies |
| --- | --- |
| `python sci_boundary_theorem.py` | Boundary deployment lemma: single-alert optimal stations lie in {initial position} ∪ observable-domain boundary (15/15 cases, ≈ 20 min) |
| `python sci_boundary_gap.py` | Grid-boundary ↔ arc-boundary consistency check (completeness of the arc primitives) |
| `python sci_cutlocus_check.py` | Cut-locus check for the boundary characterization |

### Boundary-arc characterization and certificates

| Script | What it verifies |
| --- | --- |
| `python sci_arc_bisect.py` | One-dimensional arc optimization via branch-and-bound; outputs the certified arc minima |
| `python sci_arc_bisect_verify.py` | Independent dense re-scan of the arc B&B results (0.01 m) |
| `python sci_bc_arc_bounds.py` | B/C-arc bounds at the arc resolution |

### Certification chain and continuous optimization

| Script | What it verifies |
| --- | --- |
| `python sci_cont_sweep.py` | Full 360-configuration sweep with lower-bound pruning (the paper's main certificate, ≈ 100 min) |
| `python sci_cont_sched.py` | Continuous per-structure station optimization (multi-start local search) |
| `python sci_cpsat_compare.py exact` | CP-SAT per-structure certification (≈ 75 s for the optimal structure) |
| `python sci_cpsat_compare.py euclid` | CP-SAT comparison on the Euclidean-metric candidate set |
| `python sci_lipschitz_check.py quick` | Lipschitz-transfer layer constants and windows (≈ 1 min) |
| `python sci_lipschitz_check.py full` | Quick checks + 12-permutation CP-SAT re-verification (≈ 8 min) |
| `python sci_deadlock_audit.py` | Static deadlock screening of structures (protocol described in the paper) |

### Experiments and baselines

| Script | What it produces |
| --- | --- |
| `python sci_inst_multiseed.py S` | Random instances, size S (`M`, `L` also available), 20 seeds each |
| `python sci_alns_baseline.py` | ALNS baseline, single seed (≈ 24 min per run) |
| `python sci_alns_multiseed.py <seed>` | ALNS baseline, per-seed run (four seeds reported in Table 3; results in `sci_alns_multiseed_*.json`) |
| `python sci_grid_ablation.py` | Ablation: continuous/refined-grid vs. coarse-grid variants |
| `python sci_grid_ablation_005.py` | Ablation at 0.05 m resolution (requires regenerating the 0.05 m masks, see below) |
| `python sci_resched.py` | Rescheduling scenarios (Table 6 of the paper) |
| `python sci_threshold_sweep.py` | Threshold sensitivity sweep |
| `python sci_revision_exps.py` | E1–E3 experiments (safety retreat, parameter perturbation, detection latency) |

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

- `q1_grid_T{1,2,3}.npz` — precomputed 0.1 m visibility grids (per station cell:
  observable for target *a* or not, plus per-cell metrics). These encode the
  geometry/elevation/LOS scan described in the paper.
- `q1_grid_T{1,2,3}_v3.npz` — regenerated grids used by the ablation scripts
  (identical content, re-derived after a mask audit). Both the v3 and the 0.05 m
  grids can be regenerated from geometry with `python sci_grid_005_mask.py 0.1`
  and `python sci_grid_005_mask.py 0.05`, respectively.
- `sci_tau_region.json` — the safe τ table (minimum slewing time over the observable
  region per vehicle–target pair, with the Lipschitz correction applied).

The 0.05 m masks used by `sci_grid_ablation_005.py` are **not** shipped (≈ 54 MB each);
regenerate them with:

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
  (n_eval = 168, n_cp = 3, n_skip = 192; see §5 of the paper).
- The original competition-format solution (ShuWei Cup 2026, Problem B) is not part of
  this repository; the present code is the journal-version pipeline built on the same
  model core.

## Citation

[to be added once the paper is published]

## License

MIT — see [LICENSE](LICENSE).
