# Supplementary code and results

Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design:
An Integer Programming Approach.

Every number in Section 6 can be traced to a file here. Kernel exp(-theta * Hamming
distance), tau2 = 1, noise variance 1e-4 unless stated.

## Requirements

Code is released under the MIT License (see `LICENSE`).

Python 3.10 or later with numpy, scipy, matplotlib and ortools. We used ortools 9.12 with
numpy 1.26 and scipy 1.10 on the cluster, and ortools 9.15 with numpy 2 elsewhere. The
encoding (E2) and QuIP's formulation in Sections 6.1-6.3 also need gurobipy and a Gurobi
license.

## sections_6_1_to_6_3/

Code and results sit in one folder because the scripts read and write their files there.

| Paper | Script | Result file |
|---|---|---|
| Table 1 (inner problem, small spaces) | `h2h.py` | `h2h.json`, `h2h.log` |
| Table 2 (inner problem, up to 3.9e8 points) | `cluster/run_cluster.py` (run from `cluster/PACE_run.ipynb`) | `inner.jsonl` |
| Table 3 (certified G-optimal designs, 96 instances) | `rowgen.py`, `rowgen_big.py`, `cluster/run_cluster.py` | `rowgen.json`, `rowgen_big.json`, `rowgen_cluster_new.json` (from `rowgen.jsonl`) |
| Table 4 (heuristics at medium scale) | `heur.py`, `heur2.py` | `heur.json`, `heur_part1.json`, `heur2_0.json`, `heur2_1.json` |
| Figure 1 | `make_fig1.py` | reads `inner.jsonl` and the three rowgen files |
| Section 4, sphere-covering bound check (36 configurations) | `lbtest.py` | `lbtest.json` |

Shared modules: `gcrit.py` (exact G by enumeration), `ipmodels.py` (E1 in CP-SAT, E2 in
Gurobi, QuIP's formulation), `spectral.py` (the bound L_n), `saturate.py` (SATURATE),
`farbound.py`.

## sections_6_4_to_6_5/

| Step | Command | Output |
|---|---|---|
| Rerun of the 135-configuration grid | `python run_e11.py --workers 24` (about 35 minutes on 24 cores) | `results/e11_v3/` (one file per configuration) |
| Merge | `python collect_e11.py results/e11_v3` | `results/e11_v3_proxy.json` (included: all 45 design sets and 135 configurations) |
| All numbers in Sections 6.4-6.5 | `python analyze_study.py results/e11_v3_proxy.json results/e16_bigspace.json results/e15_noise.json` | `results/section_6_4_6_5_numbers.txt` |
| Check of the stored large-space and noise results | `python verify_e15_e16.py --workers 24` | `results/verify_e15_e16.json` |
| Appendix B, QuIP's q0 | `python check_quip_q0.py` | printed |

`e11_PACE.ipynb` runs the first two steps on a cluster node. `python run_e11.py --test`
runs two small configurations in under a minute.

Modules: `gexact.py` (exact G, IMSE, packing and covering radius by enumeration),
`geodesigns.py` (random, greedy k-center, maximin ladder, minimax row generation),
`exchange.py` (coordinate exchange on G, float64), `hamming.py` (Frankl-Deza value as
printed in QuIP, sphere-covering and packing bounds).

Time caps in the grid: exchange 150 s per start and 900 s per configuration; maximin
120 s per rung; minimax 30 s per master solve; 600 s per design set for each geometric
solver. Runs that hit a cap are flagged in the cell files (`all_converged`), and all
improvements are lower bounds.

### The 18 large-space configurations and the noise crossing

`results/e16_bigspace.json` (18 configurations, up to 9.8e6 points) and
`results/e15_noise.json` (54 configurations at noise 1e-4, 1e-3 and 0.1) come from an
earlier run whose search scripts were not kept. Both files store every design matrix
they report. `verify_e15_e16.py` rescores all 216 stored designs by exact enumeration;
the largest relative difference from the stored G values is 5e-11. The noise crossing
uses the designs of an earlier run of the main grid, which `e15_noise.json` also stores.
