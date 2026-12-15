"""Coordinate exchange on G(D) = max_x posterior variance, scored over all of [M]^d.

For run i we fix the other n-1 runs once, then score every single-coordinate change
of run i with a rank-one update, so each candidate costs O(|X| n). Everything is in
float64: with many runs on a small space G can be ~1e-3, and float32 rounding then
accepts false improvements."""
import time
import numpy as np

from gexact import hamming


def exchange(X, D0, theta, s2, rng, budget=150.0, tol=1e-9):
    t0 = time.time()
    D = np.array(D0, dtype=np.int8)
    n, d = D.shape
    M = int(X.max()) + 1
    e64 = np.exp(-theta * np.arange(d + 1))
    Hd = hamming(X, D)                                   # |X| x n
    Kx = e64[Hd]
    eq = [[(X[:, j] != m) for m in range(M)] for j in range(d)]
    sweeps, converged, g_cur = 0, False, None

    while time.time() - t0 < budget:
        sweeps += 1
        improved = False
        for i in rng.permutation(n):
            oth = np.delete(np.arange(n), i)
            Do = D[oth]
            Ainv = np.linalg.inv(e64[hamming(Do, Do)] + s2 * np.eye(n - 1))
            Ainv = (Ainv + Ainv.T) / 2
            W = Kx[:, oth] @ Ainv
            v = 1.0 - np.einsum("ij,ij->i", W, Kx[:, oth])

            def score(z, hz):
                kd = e64[hamming(Do, z[None]).ravel()]
                c = e64[hz] - W @ kd
                vz = 1.0 - kd @ Ainv @ kd
                return float((v - c * c / (vz + s2)).max())

            hz_i = Hd[:, i].copy()
            g_cur = score(D[i], hz_i)
            for j in rng.permutation(d):
                base = hz_i - eq[j][D[i, j]]
                best = None
                for m in range(M):
                    if m == D[i, j]:
                        continue
                    hz = base + eq[j][m]
                    z = D[i].copy(); z[j] = m
                    g = score(z, hz)
                    if g < g_cur * (1 - tol) and (best is None or g < best[0]):
                        best = (g, m, hz)
                if best is not None:
                    g_cur, D[i, j], hz_i = best[0], best[1], best[2]
                    improved = True
            Hd[:, i] = hz_i
            Kx[:, i] = e64[hz_i]
            if time.time() - t0 > budget:
                break
        if not improved and time.time() - t0 <= budget:
            converged = True
            break
    return D, {"converged": converged, "sweeps": sweeps, "time": time.time() - t0}
