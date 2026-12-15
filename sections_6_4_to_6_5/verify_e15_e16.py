"""Rescore the designs stored in e15_noise.json and e16_bigspace.json by exact
enumeration and compare with the stored G values. Writes results/verify_e15_e16.json.

    python verify_e15_e16.py --workers 16
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse, json, time
from multiprocessing import Pool
import numpy as np

from gexact import all_points, G_and_imse


def check(job):
    tag, d, M, theta, s2, name, D, G_stored = job
    X = all_points(d, M)
    G, _ = G_and_imse(X, np.array(D, dtype=np.int8), theta, s2)
    return {"exp": tag, "d": d, "M": M, "n": len(D), "theta": theta, "sigma2": s2,
            "design": name, "G_stored": G_stored, "G_now": G,
            "rel_diff": abs(G - G_stored) / G_stored}


def jobs():
    out = []
    e16 = json.load(open("results/e16_bigspace.json"))
    for c in e16["cells"]:
        for name, r in c["designs"].items():
            out.append(("e16", c["d"], c["M"], c["theta"], c["nugget"], name, r["D"], r["G"]))
        out.append(("e16", c["d"], c["M"], c["theta"], c["nugget"], "direct",
                    c["direct"]["best_D"], c["direct"]["best_G"]))
    e15 = json.load(open("results/e15_noise.json"))
    for c in e15["cells"]:
        out.append(("e15", c["d"], c["M"], c["theta"], c["sigma2"], "direct",
                    c["direct"]["best_D"], c["direct"]["best_G"]))
    out.sort(key=lambda j: -(j[2] ** j[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    w = a.workers or int(os.environ.get("SLURM_CPUS_ON_NODE", 0)) \
        or len(os.sched_getaffinity(0))
    J = jobs()
    t0 = time.time()
    print(f"{len(J)} designs to rescore, {w} workers", flush=True)
    with Pool(w) as pool:
        res = list(pool.imap_unordered(check, J))
    worst = max(r["rel_diff"] for r in res)
    bad = [r for r in res if r["rel_diff"] > 1e-6]
    summary = {"n_checked": len(res), "max_rel_diff": worst, "n_above_1e-6": len(bad),
               "time_s": time.time() - t0}
    json.dump({"summary": summary, "rows": res}, open("results/verify_e15_e16.json", "w"))
    print(summary, flush=True)
    for r in bad[:20]:
        print("  mismatch:", {k: r[k] for k in ("exp", "d", "M", "n", "theta", "design",
                                                  "G_stored", "G_now")})


if __name__ == "__main__":
    main()
