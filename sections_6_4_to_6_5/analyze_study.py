"""Numbers for Sections 6.4-6.5 from e11 (v3 rerun), e16 and e15.

    python analyze_study.py results/e11_v3_proxy.json results/e16_bigspace.json results/e15_noise.json
"""
import json, sys
from math import comb, log10
import numpy as np
from scipy.stats import spearmanr, rankdata

GEO = ("maximin", "greedy", "greedy1", "greedy2", "minimax")
GREEDY = ("greedy", "greedy1", "greedy2")


def L_n(d, M, theta, n):
    """Spectral lower bound on G for any n-run design (tau2 = 1)."""
    lp, lm = 1 + (M - 1) * np.exp(-theta), 1 - np.exp(-theta)
    rem, s = n, 0.0
    for j in range(d + 1):
        t = min(rem, comb(d, j) * (M - 1) ** j)
        s += t * lp ** (d - j) * lm ** j
        rem -= t
        if rem == 0:
            break
    return 1 - s / M ** d


def pct(x):
    return f"{100*x:.2f}%"


def partial(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    r = np.corrcoef([rx, ry, rz])
    den = np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    return np.nan if den < 1e-12 else (r[0, 1] - r[0, 2] * r[1, 2]) / den


def sec64(E):
    C, A = E["cells"], E["design_sets"]
    key = lambda c: f"d{c['d']}_M{c['M']}_n{c['n']}"
    cq = {k for k, a in A.items() if a["meta"]["maximin"]["certified"]}
    cR = {k for k, a in A.items() if a["meta"]["minimax"]["certified"]}
    both = cq & cR
    print("== 6.4  (135 configurations)")
    print(f"certified configurations: maximin {3*len(cq)}, minimax {3*len(cR)}, both {3*len(both)}")

    rq, rR, rp, out = [], [], [], {}
    for c in C:
        D = c["designs"]
        G = np.array([D[k]["G"] for k in D]); q = np.array([D[k]["q"] for k in D])
        R = np.array([D[k]["R"] for k in D])
        if np.ptp(q) > 0: rq.append(spearmanr(q, G)[0])
        if np.ptp(R) > 0: rR.append(spearmanr(R, G)[0])
        if np.ptp(q) > 0 and np.ptp(R) > 0:
            p = partial(q, G, R)
            if np.isfinite(p): rp.append(p)
    rq, rR, rp = map(np.array, (rq, rR, rp))
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
    print(f"rho(q,G) mean {rq.mean():+.3f} SE {se(rq):.3f} negative {pct((rq<0).mean())} (n={len(rq)})")
    print(f"rho(R,G) mean {rR.mean():+.3f} SE {se(rR):.3f} positive {pct((rR>0).mean())} (n={len(rR)})")
    print(f"partial rho(q,G|R) mean {rp.mean():+.3f} (n={len(rp)})")

    qrank, ties, hasties, idq, idR, regq, regR = [], [], [], [], [], [], []
    same_d, dom, dom_bad, dom_c, dom_bad_c = [], 0, 0, 0, 0
    for c in C:
        D = c["designs"]; names = list(D)
        G = np.array([D[k]["G"] for k in names]); q = np.array([D[k]["q"] for k in names])
        R = np.array([D[k]["R"] for k in names]); gmin = G.min()
        best = int(G.argmin())
        qrank.append(rankdata(-q, method="min")[best])
        tq = np.flatnonzero(q == q.max()); tR = np.flatnonzero(R == R.min())
        ties.append(len(tq)); hasties.append(len(tq) > 1)
        idq.append(np.mean(G[tq] <= gmin * (1 + 1e-12)))
        idR.append(np.mean(G[tR] <= gmin * (1 + 1e-12)))
        regq.append(np.mean((G[tq] - gmin) / gmin)); regR.append(np.mean((G[tR] - gmin) / gmin))
        cert = key(c) in both
        for i in range(10):
            for j in range(i + 1, 10):
                if q[i] == q[j] and R[i] == R[j]:
                    if abs(G[i] - G[j]) > 0:
                        same_d.append(abs(G[i] - G[j]) / min(G[i], G[j]))
                    continue
                for a, b in ((i, j), (j, i)):
                    if q[a] >= q[b] and R[a] <= R[b]:
                        lose = G[a] > G[b]
                        dom += 1; dom_bad += lose
                        if cert: dom_c += 1; dom_bad_c += lose
    regq, regR, same_d = map(np.array, (regq, regR, same_d))
    print(f"G-best q-rank median {np.median(qrank):.0f}; argmax-q tie set mean {np.mean(ties):.2f}, ties in {pct(np.mean(hasties))}")
    print(f"maximin rule picks G-best {pct(np.mean(idq))}; minimax rule {pct(np.mean(idR))}")
    print(f"regret maximin rule: median {pct(np.median(regq))} mean {pct(regq.mean())} max {pct(regq.max())}")
    print(f"regret minimax rule: median {pct(np.median(regR))} mean {pct(regR.mean())} max {pct(regR.max())}")
    print(f"pairs with equal (q,R) differing in G: {len(same_d)}, median {pct(np.median(same_d))}, max {pct(same_d.max())}")
    print(f"weakly dominating pairs losing on G: {pct(dom_bad/dom)} (n={dom}); certified subset {pct(dom_bad_c/max(dom_c,1))} (n={dom_c})")

    H = np.array([c["headroom"] for c in C])
    print(f"direct beats best geometric: {(H>1e-12).sum()}/{len(H)}")
    print(f"H median {pct(np.median(H))} mean {pct(H.mean())} IQR [{pct(np.percentile(H,25))}, {pct(np.percentile(H,75))}] max {pct(H.max())}")
    for k, vals in (("n", (10, 20, 40)), ("theta", (0.1, 0.3, 0.6))):
        print(f"  median H by {k}: " + ", ".join(f"{v}: {pct(np.median([c['headroom'] for c in C if c[k]==v]))}" for v in vals))
    Hc = [c["headroom"] for c in C if key(c) in both]
    print(f"H on both-certified subset: median {pct(np.median(Hc))} (n={len(Hc)}), positive in {sum(h>1e-12 for h in Hc)}")

    wins, worst, beat_rand = {"greedy": 0, "minimax": 0, "maximin": 0}, 0, 0
    wins_c = {"greedy": 0, "minimax": 0, "maximin": 0}
    for c in C:
        D = c["designs"]
        g3 = {"maximin": D["maximin"]["G"], "greedy": min(D[k]["G"] for k in GREEDY),
              "minimax": D["minimax"]["G"]}
        w = min(g3, key=g3.get); wins[w] += 1
        if key(c) in both: wins_c[w] += 1
        worst += max(g3, key=g3.get) == "maximin"
        beat_rand += D["maximin"]["G"] < np.mean([D[f"random{r}"]["G"] for r in range(5)])
    print(f"construction wins {wins}; on certified subset {wins_c}")
    print(f"maximin worst of three {pct(worst/len(C))}; maximin beats mean random {pct(beat_rand/len(C))}")

    spread = []
    for c in C:
        g = np.array([r["G"] for r in c["direct"]["runs"]])
        spread.append((g.max() - g.min()) / g.min())
    print(f"restart-to-restart spread median {pct(np.median(spread))}")
    capped = sum(not c["direct"]["all_converged"] for c in C)
    print(f"cells with a capped exchange start: {capped}")
    # qualitative checks on the certified subset
    sub = [c for c in C if key(c) in both]
    rq_c = [spearmanr([v["q"] for v in c["designs"].values()], [v["G"] for v in c["designs"].values()])[0]
            for c in sub if np.ptp([v["q"] for v in c["designs"].values()]) > 0]
    print(f"certified subset: mean rho(q,G) {np.mean(rq_c):+.3f} (n={len(rq_c)})")
    return capped


def sec65(E, e16, capped11):
    rows = []
    for c in E["cells"]:
        D = c["designs"]
        G_hat = min(c["direct"]["best_G"], min(v["G"] for v in D.values()))
        Gall = [v["G"] for v in D.values()] + [r["G"] for r in c["direct"]["runs"]]
        rows.append(dict(d=c["d"], M=c["M"], n=c["n"], theta=c["theta"], NX=c["NX"],
                         G0=c["G_D0"], G_hat=G_hat, Gmin_all=min(Gall), src="e11"))
    for c in e16["cells"]:
        D = c["designs"]
        G_hat = min(c["direct"]["best_G"], min(v["G"] for v in D.values()))
        Gall = [v["G"] for v in D.values()] + [r["G"] if isinstance(r, dict) and "G" in r else np.inf
                                               for r in c["direct"]["runs"]]
        rows.append(dict(d=c["d"], M=c["M"], n=len(D["greedy"]["D"]), theta=c["theta"],
                         NX=c["NX"], G0=D["greedy"]["G"], G_hat=G_hat,
                         Gmin_all=min(min(Gall), c["direct"]["best_G"]), src="e16"))
    capped16 = sum(not c["direct"]["all_converged"] for c in e16["cells"])
    for r in rows:
        r["H0"] = (r["G0"] - r["G_hat"]) / r["G0"]
        r["L"] = L_n(r["d"], r["M"], r["theta"], r["n"])
        r["bound"] = 1 - r["L"] / r["G0"]
    s0 = np.array([r["G0"] for r in rows]); H0 = np.array([r["H0"] for r in rows])
    th = np.array([r["theta"] for r in rows]); lx = np.log10([r["NX"] for r in rows])
    nn = np.array([r["n"] for r in rows]); B = np.array([r["bound"] for r in rows])
    print(f"\n== 6.5  ({len(rows)} configurations)")
    print(f"exchange capped in {capped11 + capped16} (e11 {capped11}, e16 {capped16})")
    hi = [r for r in rows if r["G0"] > 0.95]
    worst = max(hi, key=lambda r: r["H0"])
    print(f"s0>0.95: {len(hi)}; largest H0 there {pct(worst['H0'])} at {(worst['d'],worst['M'],worst['n'],worst['theta'])}"
          f" G0={worst['G0']:.3f} -> {worst['G_hat']:.3f}")
    for eps in (0.05, 0.1, 0.2, 0.5):
        cert = [r for r in rows if r["L"] >= (1 - eps) * r["G0"]]
        print(f"eps={eps}: certified {len(cert)}")
        if eps == 0.05:
            for r in cert:
                print(f"   {(r['d'],r['M'],r['n'],r['theta'])} |X|={r['NX']:.2e} bound {pct(r['bound'])} H0 {pct(r['H0'])}")
            unc = [r for r in hi if r not in cert]
            print(f"   old-rule stops not certified: {len(unc)}; of those H0>5%: {sum(r['H0']>0.05 for r in unc)}")
    print(f"H0 above its bound: {sum(r['H0'] > r['bound'] + 1e-12 for r in rows)}; designs with G < L_n: "
          f"{sum(r['Gmin_all'] < r['L'] - 1e-12 for r in rows)}")
    print(f"bound median {pct(np.median(B))}, H0 median {pct(np.median(H0))}, rho(bound,H0) {spearmanr(B,H0)[0]:.2f}")
    print("bins:")
    for lo, hi_ in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01)):
        m = (s0 >= lo) & (s0 < hi_)
        print(f"   [{lo},{hi_}) n={m.sum()} median H0 {pct(np.median(H0[m]))} max {pct(H0[m].max())}")
    print(f"rho(s0,H0) {spearmanr(s0,H0)[0]:.2f}; theta {spearmanr(th,H0)[0]:.2f}; log|X| {spearmanr(lx,H0)[0]:.2f}; n {spearmanr(nn,H0)[0]:.2f}")
    print(f"partial s0|theta {partial(s0,H0,th):.2f}; theta|s0 {partial(th,H0,s0):.2f}")
    print("within theta: " + ", ".join(f"{t}: {spearmanr(s0[th==t],H0[th==t])[0]:.2f}" for t in (0.1, 0.3, 0.6)))
    big = [r for r in rows if r["NX"] > 1e6]
    b3 = [r for r in big if r["theta"] >= 0.3]; b1 = [r for r in big if r["theta"] == 0.1]
    print(f">1e6 & theta>=0.3: n={len(b3)} min s0 {min(r['G0'] for r in b3):.3f} max H0 {pct(max(r['H0'] for r in b3))}")
    print(f">1e6 & theta=0.1: n={len(b1)} G range {min(r['G0'] for r in b1):.2f}-{max(r['G0'] for r in b1):.2f}"
          f" median H0 {pct(np.median([r['H0'] for r in b1]))} max {pct(max(r['H0'] for r in b1))}")


def noise(e15):
    print("\n== noise crossing (e15)")
    cells = e15["cells"]
    byk = {}
    for c in cells:
        byk.setdefault((c["d"], c["M"], c["n"], c["theta"]), []).append(c)
    for lev in ("1e-4", 1e-3, 0.1):
        s0, H0 = [], []
        for k, cs in byk.items():
            c = cs[0] if lev == "1e-4" else [x for x in cs if abs(x["sigma2"] - lev) < 1e-12][0]
            D = c["designs"]
            if lev == "1e-4":
                g = {n: v["G_e11"] for n, v in D.items()}
                G_hat = min(min(g.values()), c["e11_ref"]["direct_G"])
            else:
                g = {n: v["G"] for n, v in D.items()}
                G_hat = min(min(g.values()), c["direct"]["best_G"])
            G0 = min(g[x] for x in GREEDY)
            s0.append(G0); H0.append((G0 - G_hat) / G0)
        s0, H0 = np.array(s0), np.array(H0)
        print(f"sigma2={lev}: n={len(s0)} rho {spearmanr(s0,H0)[0]:.3f}  median H0 s0<0.5 {pct(np.median(H0[s0<0.5]))}"
              f"  s0>0.95 {pct(np.median(H0[s0>0.95]))}")


if __name__ == "__main__":
    E = json.load(open(sys.argv[1])); e16 = json.load(open(sys.argv[2])); e15 = json.load(open(sys.argv[3]))
    capped = sec64(E)
    sec65(E, e16, capped)
    noise(e15)
