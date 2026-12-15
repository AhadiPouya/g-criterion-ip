"""Figure 1 of the paper from stored results.

    python make_fig1.py        # writes fig_ip.pdf and fig_ip.png
(a) inner.jsonl, n = 10, theta = 0.3; (b) rowgen.json + rowgen_big.json + rowgen_cluster_new.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED, BLUE = "#c0392b", "#2e86c1"
MK = {2: "o", 3: "s", 5: "^"}

inner = [json.loads(l) for l in open("inner.jsonl")]
inner = [r for r in inner if r["n"] == 10 and abs(r["theta"] - 0.3) < 1e-9]
R = json.load(open("rowgen.json")) + json.load(open("rowgen_big.json")) \
    + json.load(open("rowgen_cluster_new.json"))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
for M in (2, 3, 5):
    rs = sorted((r for r in inner if r["M"] == M), key=lambda r: r["N"])
    q = [(r["N"], r["quip_monomials"]) for r in rs if r.get("quip_monomials")]
    if q:
        a.scatter(*zip(*q), marker=MK[M], color=RED, s=36, label=f"QuIP Prop. 4, M={M}")
    a.scatter([r["N"] for r in rs], [r["mip"]["nvars"] for r in rs], marker=MK[M],
              color=BLUE, s=36, label=f"(E2), M={M}")
xs = np.logspace(1.5, 8.7, 50)
a.plot(xs, xs, "k--", lw=1, label=r"$|\mathcal{X}|$")
a.set(xscale="log", yscale="log", xlabel=r"space size $|\mathcal{X}|$",
      ylabel="monomials / variables", title=r"(a) Inner formulation size, $n=10$, $\theta=0.3$")
a.legend(fontsize=7, ncol=2, frameon=False)

rng = np.random.default_rng(0)
cols = {"CE-1": ("ce_gap", "#999999", -0.2), "CE-10": ("ce_rr_gap", BLUE, 0.0),
        "PE-10": ("fed_gap", "#e6a23c", 0.2)}
for lab, (k, c, off) in cols.items():
    pts = [(r["n"], r[k]) for r in R if r.get(k) is not None]
    x = np.array([p[0] for p in pts]) + off + rng.uniform(-0.06, 0.06, len(pts))
    y = 100 * np.array([p[1] for p in pts]) if max(p[1] for p in pts) < 5 else np.array([p[1] for p in pts])
    b.scatter(x, y, s=18, color=c, label=lab)
b.set(xlabel="runs $n$", ylabel=r"gap to certified $G^*$ (%)",
      title=f"(b) Heuristics vs. certified optimum ({len(R)} instances)")
b.legend(fontsize=8, frameon=False)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("fig_ip.pdf"); fig.savefig("fig_ip.png", dpi=110)
print("instances in (b):", len(R), "| points in (a):", len(inner))
