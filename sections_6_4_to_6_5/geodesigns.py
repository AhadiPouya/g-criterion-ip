"""Geometric designs on [M]^d: random, greedy k-center, maximin, minimax.

Maximin uses QuIP's ladder of feasibility programs, with the fix from the paper's
appendix: a time-out counts as "unknown", so the ladder walks down from q0 until a
design is found, then climbs. Minimax uses row generation (master covering program
plus exact farthest-point check by enumeration). Both use CP-SAT with one worker,
since many configurations run in parallel."""
import time
import numpy as np
from ortools.sat.python import cp_model

from gexact import hamming
from hamming import frankl_deza_bound, hamming_packing_bound, sphere_covering_bound


def random_design(n, d, M, rng):
    return rng.integers(0, M, size=(n, d)).astype(np.int8)


def farthest(X, D):
    """Point of X farthest from the design, and its distance."""
    dmin = hamming(X, D).min(axis=1)
    i = int(dmin.argmax())
    return X[i].copy(), int(dmin[i])


def greedy_kcenter(X, n, rng):
    """Farthest-first traversal from a random start, random tie-breaks."""
    first = rng.integers(len(X))
    D = [X[first]]
    dmin = hamming(X, X[first][None]).ravel().astype(np.int32)
    for _ in range(n - 1):
        cand = np.flatnonzero(dmin == dmin.max())
        k = cand[rng.integers(len(cand))]
        D.append(X[k])
        dmin = np.minimum(dmin, hamming(X, X[k][None]).ravel())
    return np.array(D, dtype=np.int8)


def _solver(tl):
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(tl)
    s.parameters.num_search_workers = 1
    return s


def maximin_feasible(n, d, M, q, tl):
    m = cp_model.CpModel()
    x = [[m.NewIntVar(0, M - 1, "") for _ in range(d)] for _ in range(n)]
    for j in range(d):            # first run at the origin (space is vertex-transitive)
        m.Add(x[0][j] == 0)
    for i in range(n):
        for k in range(i + 1, n):
            diff = []
            for j in range(d):
                b = m.NewBoolVar("")
                m.Add(x[i][j] != x[k][j]).OnlyEnforceIf(b)
                m.Add(x[i][j] == x[k][j]).OnlyEnforceIf(b.Not())
                diff.append(b)
            m.Add(sum(diff) >= q)
    s = _solver(tl)
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "feasible", np.array([[s.Value(v) for v in row] for row in x], dtype=np.int8)
    if st == cp_model.INFEASIBLE:
        return "infeasible", None
    return "unknown", None


def maximin_design(n, d, M, rung_tl=60.0, budget=600.0):
    t0 = time.time()
    q0 = max(1, frankl_deza_bound(n, d, M))
    log, best, best_q = [], None, 0
    q = q0
    while q >= 1 and best is None:           # walk down until something is found
        st, D = maximin_feasible(n, d, M, q, rung_tl)
        log.append((q, st))
        if st == "feasible":
            best, best_q = D, q
        else:
            q -= 1
    above = "unknown"
    q = best_q + 1
    while q <= d and time.time() - t0 < budget:   # then climb
        st, D = maximin_feasible(n, d, M, q, rung_tl)
        log.append((q, st))
        if st != "feasible":
            above = st
            break
        best, best_q = D, q
        q += 1
    if best_q >= d:
        above = "infeasible"
    certified = above == "infeasible" or best_q >= hamming_packing_bound(n, d, M)
    return best, {"q": best_q, "q0": q0, "certified": bool(certified),
                  "ladder": log, "time": time.time() - t0}


def minimax_feasible(n, d, M, R, W, tl, warm):
    m = cp_model.CpModel()
    I = [[[m.NewBoolVar("") for _ in range(M)] for _ in range(d)] for _ in range(n)]
    for i in range(n):
        for j in range(d):
            m.AddExactlyOne(I[i][j])
    for w in W:
        z = [m.NewBoolVar("") for _ in range(n)]
        m.AddBoolOr(z)
        for i in range(n):
            m.Add(sum(I[i][j][int(w[j])] for j in range(d)) >= d - R).OnlyEnforceIf(z[i])
    for i in range(n):
        for j in range(d):
            for k in range(M):
                m.AddHint(I[i][j][k], int(warm[i, j]) == k)
    s = _solver(tl)
    st = s.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        D = np.array([[[k for k in range(M) if s.Value(I[i][j][k])][0] for j in range(d)]
                      for i in range(n)], dtype=np.int8)
        return "feasible", D
    if st == cp_model.INFEASIBLE:
        return "infeasible", None
    return "unknown", None


def minimax_design(X, n, d, M, start, rng, solve_tl=30.0, budget=300.0):
    """Lower the covering radius one step at a time, starting from `start`."""
    t0 = time.time()
    _, best_R = farthest(X, start)
    best = start.copy()
    R_lb = sphere_covering_bound(n, d, M)
    W = [w for w in X[rng.integers(len(X), size=max(2 * n, 40))]]
    status = "budget"
    R = best_R - 1
    while R >= R_lb:
        warm, done = best, False
        while time.time() - t0 < budget:
            tl = min(solve_tl, max(1.0, budget - (time.time() - t0)))
            st, D = minimax_feasible(n, d, M, R, W, tl, warm)
            if st != "feasible":
                status = st
                break
            warm = D
            x, r = farthest(X, D)
            if r <= R:
                best, best_R, done = D, r, True
                break
            W.append(x)
        if not done:
            break
        R = best_R - 1
    certified = best_R <= R_lb or (status == "infeasible" and R == best_R - 1)
    return best, {"R": int(best_R), "R_lb": int(R_lb), "certified": bool(certified),
                  "stop": status, "witnesses": len(W), "time": time.time() - t0}
