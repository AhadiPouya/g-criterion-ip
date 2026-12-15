"""e11 rerun: geometric designs versus G on the 135-configuration grid.

Phase A builds ten designs per (d, M, n): five random, maximin, three greedy
k-center seeds, minimax. Phase B scores them exactly at each theta and runs
coordinate exchange on G from each geometric design and then from random designs
until the cell budget runs out.
Every finished task is written to its own JSON file, so a restart skips it.

    python run_e11.py --workers 16            # full run
    python run_e11.py --test                  # two small configurations, short caps
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time, zlib
from multiprocessing import Pool
import numpy as np

from gexact import all_points, G_and_imse, packing_radius, covering_radius
from geodesigns import random_design, greedy_kcenter, maximin_design, minimax_design
from exchange import exchange

S2 = 1e-4                      # noise variance, tau2 = 1 (as in the original e11)
THETAS = (0.1, 0.3, 0.6)
DS, MS, NS = (4, 5, 6, 8, 10, 12), (2, 3, 5), (10, 20, 40)


def grid():
    out = []
    for d in DS:
        for M in MS:
            if M == 5 and d >= 10:          # too expensive to enumerate
                continue
            for n in NS:
                if n <= M ** d:
                    out.append((d, M, n))
    return out


def seed(*key):
    return zlib.crc32(repr(key).encode())


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ phase A
def build_designs(task):
    d, M, n, cfg = task
    path = os.path.join(cfg["out"], "designs", f"d{d}_M{M}_n{n}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    rng = np.random.default_rng(seed("A", d, M, n))
    X = all_points(d, M)
    des, meta = {}, {}
    for r in range(5):
        des[f"random{r}"] = random_design(n, d, M, rng)
    for k, name in enumerate(("greedy", "greedy1", "greedy2")):
        des[name] = greedy_kcenter(X, n, rng)
    D, info = maximin_design(n, d, M, rung_tl=cfg["rung_tl"], budget=cfg["geo_budget"])
    des["maximin"], meta["maximin"] = D, info
    # minimax starts from its own greedy design, as in the original code, so it is
    # never a copy of one of the three greedy seeds above
    start = greedy_kcenter(X, n, rng)
    D, info = minimax_design(X, n, d, M, start, rng, solve_tl=cfg["solve_tl"],
                             budget=cfg["geo_budget"])
    des["minimax"], meta["minimax"] = D, info
    rec = {"d": d, "M": M, "n": n, "NX": M ** d, "designs": {}, "meta": meta,
           "time": time.time() - t0}
    for name, D in des.items():
        rec["designs"][name] = {"D": D.tolist(), "q": packing_radius(D),
                                "R": covering_radius(X, D)}
    jdump(rec, path)
    log(f"A done d={d} M={M} n={n}  q_maximin={meta['maximin']['q']}"
        f" cert={meta['maximin']['certified']}  R_minimax={meta['minimax']['R']}"
        f" cert={meta['minimax']['certified']}  {time.time()-t0:.0f}s")
    return path


# ------------------------------------------------------------------ phase B
def run_cell(task):
    d, M, n, theta, cfg = task
    path = os.path.join(cfg["out"], "cells", f"d{d}_M{M}_n{n}_t{theta}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    A = json.load(open(os.path.join(cfg["out"], "designs", f"d{d}_M{M}_n{n}.json")))
    X = all_points(d, M)
    rng = np.random.default_rng(seed("B", d, M, n, theta))
    scores = {}
    for name, rec in A["designs"].items():
        G, imse = G_and_imse(X, np.array(rec["D"], dtype=np.int8), theta, S2)
        scores[name] = {"G": G, "meanvar": imse, "q": rec["q"], "R": rec["R"]}
    geo = ("maximin", "greedy", "greedy1", "greedy2", "minimax")
    best_geo = min(geo, key=lambda k: scores[k]["G"])
    # one start from each geometric design (best first), then random starts
    # until the cell budget is used up
    order = [best_geo] + [k for k in geo if k != best_geo]
    starts = [(k, np.array(A["designs"][k]["D"], dtype=np.int8)) for k in order]
    runs, t_ex, k = [], time.time(), 0
    while starts or (k < cfg["rand_starts"] and time.time() - t_ex < cfg["cell_budget"]):
        if starts:
            label, D0 = starts.pop(0)
        else:
            label, D0 = f"random{k}", random_design(n, d, M, rng)
            k += 1
        left = cfg["cell_budget"] - (time.time() - t_ex)
        D, info = exchange(X, D0, theta, S2, rng, budget=max(5.0, min(cfg["ex_budget"], left)))
        G, imse = G_and_imse(X, D, theta, S2)
        G_start = G_and_imse(X, D0, theta, S2)[0]
        info["G_start"] = G_start
        if G > G_start:                     # never report a run worse than its start
            info["reverted"] = True
            D, G, imse = D0, G_start, G_and_imse(X, D0, theta, S2)[1]
        runs.append({"start": label, "G": G, "meanvar": imse, "q": packing_radius(D),
                     "R": covering_radius(X, D), "D": D.tolist(), **info})
    best = min(runs, key=lambda r: r["G"])
    G_geo = scores[best_geo]["G"]
    greedy_best = min(("greedy", "greedy1", "greedy2"), key=lambda k: scores[k]["G"])
    G0 = scores[greedy_best]["G"]
    G_hat = min(best["G"], min(s["G"] for s in scores.values()))
    rec = {"d": d, "M": M, "n": n, "theta": theta, "NX": M ** d, "sigma2": S2, "tau2": 1.0,
           "scorer": "enumeration(exact)", "designs": scores,
           "best_geo_name": best_geo, "best_geo_G": G_geo,
           "direct": {"runs": runs, "best_G": best["G"], "best_start": best["start"],
                      "all_converged": all(r["converged"] for r in runs),
                      "budget_per_start_s": cfg["ex_budget"],
                      "budget_per_cell_s": cfg["cell_budget"]},
           "headroom": (G_geo - best["G"]) / G_geo,
           "D0_name": greedy_best, "G_D0": G0, "s0": G0, "G_hat": G_hat,
           "H0": (G0 - G_hat) / G0, "time": time.time() - t0}
    jdump(rec, path)
    log(f"B done d={d} M={M} n={n} theta={theta}  H={100*rec['headroom']:.2f}%"
        f"  s0={G0:.3f}  conv={rec['direct']['all_converged']}  {time.time()-t0:.0f}s")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="results/e11_v3")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--ex_budget", type=float, default=150.0)
    ap.add_argument("--rand_starts", type=int, default=10)
    ap.add_argument("--cell_budget", type=float, default=900.0)
    ap.add_argument("--geo_budget", type=float, default=600.0)
    ap.add_argument("--rung_tl", type=float, default=120.0)
    ap.add_argument("--solve_tl", type=float, default=30.0)
    a = ap.parse_args()

    cfg = vars(a).copy()
    configs = grid()
    if a.test:
        configs = [(4, 3, 10), (6, 2, 20)]
        cfg.update(out="results/e11_test", ex_budget=10.0, cell_budget=30.0, geo_budget=30.0,
                   rung_tl=10.0, solve_tl=5.0)
    for sub in ("designs", "cells"):
        os.makedirs(os.path.join(cfg["out"], sub), exist_ok=True)
    w = a.workers or int(os.environ.get("SLURM_CPUS_ON_NODE", 0)) \
        or len(os.sched_getaffinity(0))
    configs.sort(key=lambda c: -(c[1] ** c[0]) * c[2])     # big ones first
    log(f"{len(configs)} design sets, {3*len(configs)} cells, {w} workers -> {cfg['out']}")
    with Pool(w) as pool:
        list(pool.imap_unordered(build_designs, [(*c, cfg) for c in configs]))
        tasks = [(*c, th, cfg) for c in configs for th in THETAS]
        list(pool.imap_unordered(run_cell, tasks))
    log("all done")


if __name__ == "__main__":
    main()
