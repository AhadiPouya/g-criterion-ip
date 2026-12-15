"""Merge results/e11/cells/*.json into results/e11_proxy.json and print the headline
numbers of Section 6.4, for a first look.

    python collect_e11.py
"""
import glob, json, os, time
import numpy as np
from scipy.stats import spearmanr

import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/e11_v3"


def main():
    cells = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/cells/*.json"))]
    designs = {os.path.basename(f)[:-5]: json.load(open(f))
               for f in sorted(glob.glob(f"{OUT}/designs/*.json"))}
    meta = {"sigma2": 1e-4, "tau2": 1.0, "scorer": "enumeration(exact)",
            "n_cells": len(cells), "n_design_sets": len(designs),
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump({"meta": meta, "design_sets": designs, "cells": cells},
              open(OUT + "_proxy.json", "w"))
    print(f"{len(cells)} cells, {len(designs)} design sets -> {OUT}_proxy.json")
    if not cells:
        return

    H = np.array([c["headroom"] for c in cells])
    H0 = np.array([c["H0"] for c in cells])
    print(f"direct beats best geometric: {(H > 1e-9).sum()}/{len(H)}")
    print(f"headroom H: median {100*np.median(H):.2f}%  mean {100*H.mean():.2f}%"
          f"  IQR [{100*np.percentile(H,25):.2f}, {100*np.percentile(H,75):.2f}]"
          f"  max {100*H.max():.1f}%")
    print(f"H0 (from greedy start): median {100*np.median(H0):.2f}%")
    for key, vals in (("n", (10, 20, 40)), ("theta", (0.1, 0.3, 0.6))):
        print(f"  median H by {key}: " + ", ".join(
            f"{v}: {100*np.median([c['headroom'] for c in cells if c[key]==v]):.2f}%"
            for v in vals))

    fam = {"maximin": "maximin", "minimax": "minimax",
           "greedy": "greedy", "greedy1": "greedy", "greedy2": "greedy"}
    wins = {}
    for c in cells:
        f = fam[c["best_geo_name"]]
        wins[f] = wins.get(f, 0) + 1
    print("best construction:", wins)

    rq, rR = [], []
    for c in cells:
        G = [v["G"] for v in c["designs"].values()]
        q = [v["q"] for v in c["designs"].values()]
        R = [v["R"] for v in c["designs"].values()]
        if np.ptp(q) > 0:
            rq.append(spearmanr(q, G)[0])
        if np.ptp(R) > 0:
            rR.append(spearmanr(R, G)[0])
    rq, rR = np.array(rq), np.array(rR)
    print(f"within-cell rho(q,G): mean {rq.mean():+.3f} (n={len(rq)}, negative {100*(rq<0).mean():.1f}%)")
    print(f"within-cell rho(R,G): mean {rR.mean():+.3f} (n={len(rR)}, positive {100*(rR>0).mean():.1f}%)")

    cq = sum(d["meta"]["maximin"]["certified"] for d in designs.values())
    cR = sum(d["meta"]["minimax"]["certified"] for d in designs.values())
    both = sum(d["meta"]["maximin"]["certified"] and d["meta"]["minimax"]["certified"]
               for d in designs.values())
    print(f"certified design sets (x3 thetas = configurations): maximin {cq}, minimax {cR}, both {both}"
          f"  -> {3*cq}, {3*cR}, {3*both} of {3*len(designs)}")
    capped = sum(not c["direct"]["all_converged"] for c in cells)
    print(f"cells where some exchange start hit its time cap: {capped}")


if __name__ == "__main__":
    main()
