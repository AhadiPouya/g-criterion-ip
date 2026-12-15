"""Hamming-space utilities: distances, sphere sizes, Krawtchouk polynomials,
packing/covering bounds, and the Kronecker spectrum of the exchangeable kernel."""
import numpy as np
from math import comb, factorial


# ---------------------------------------------------------------- distances
def hamming_matrix(A, B=None):
    """Pairwise Hamming distances between rows of A and rows of B."""
    A = np.asarray(A)
    if B is None:
        B = A
    B = np.asarray(B)
    # (nA, 1, d) vs (1, nB, d)
    return (A[:, None, :] != B[None, :, :]).sum(axis=2)


def packing_radius(D):
    """Minimum pairwise Hamming distance (the maximin / separation criterion)."""
    D = np.asarray(D)
    n = D.shape[0]
    if n < 2:
        return D.shape[1]
    H = hamming_matrix(D)
    np.fill_diagonal(H, 10**9)
    return int(H.min())


def covering_radius_bruteforce(D, d, M, chunk=200000):
    """Exact covering radius R = max_x min_i d_H(x, x_i) by enumerating [M]^d.
    Only feasible when M**d is modest."""
    D = np.asarray(D)
    total = M ** d
    best = 0
    # iterate over the full space in chunks, decoding base-M
    powers = M ** np.arange(d - 1, -1, -1)
    for start in range(0, total, chunk):
        stop = min(start + chunk, total)
        idx = np.arange(start, stop)
        X = (idx[:, None] // powers[None, :]) % M
        H = hamming_matrix(X, D)
        best = max(best, int(H.min(axis=1).max()))
    return best


def covering_radius_sampled(D, d, M, n_sample=200000, rng=None):
    """Monte-Carlo lower bound on the covering radius (for large spaces)."""
    rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    X = rng.integers(0, M, size=(n_sample, d))
    H = hamming_matrix(X, np.asarray(D))
    return int(H.min(axis=1).max())


# ------------------------------------------------------------ sphere sizes
def sphere_size(d, M, r):
    """|B(x,r)| = number of points within Hamming distance r in [M]^d."""
    return sum(comb(d, i) * (M - 1) ** i for i in range(r + 1))


def sphere_covering_bound(n, d, M):
    """Smallest radius R such that n balls of radius R could possibly cover [M]^d.
    Lower bound on the achievable covering radius: n * |B(R)| >= M^d."""
    total = M ** d
    for R in range(d + 1):
        if n * sphere_size(d, M, R) >= total:
            return R
    return d


def hamming_packing_bound(n, d, M):
    """Largest minimum distance q allowed by the sphere-packing (Hamming) bound
    for a code of size n: n * |B(floor((q-1)/2))| <= M^d."""
    total = M ** d
    best = 0
    for q in range(1, d + 1):
        t = (q - 1) // 2
        if n * sphere_size(d, M, t) <= total:
            best = q
    return best


def frankl_deza_bound(n, d, M):
    """QuIP's Proposition 3 bound q_0(n,d,M) (Frankl-Deza based)."""
    def D_l(l):
        return factorial(l) * sum((-1) ** i / factorial(i) for i in range(l + 1))
    best = 0
    for k in range(1, d + 1):
        denom = sum(comb(d, l) * D_l(l) for l in range(k))
        if denom <= 0:
            continue
        if (M ** d) / denom >= n:
            best = k
    return best


# -------------------------------------------------- Krawtchouk / Delsarte
def krawtchouk(k, x, d, M):
    """Krawtchouk polynomial K_k(x) for the Hamming scheme H(d, M)."""
    return sum((-1) ** j * (M - 1) ** (k - j) * comb(x, j) * comb(d - x, k - j)
               for j in range(k + 1))


def delsarte_lp_packing_bound(d, M, q):
    """Delsarte LP upper bound on the size of a code in H(d,M) with minimum
    distance >= q.  Maximise 1 + sum_{i>=q} a_i subject to the Krawtchouk
    inequalities sum_i a_i K_k(i) >= -K_k(0), a_i >= 0."""
    from scipy.optimize import linprog
    idx = list(range(q, d + 1))
    if not idx:
        return 1.0
    c = -np.ones(len(idx))                       # maximise sum a_i
    A_ub, b_ub = [], []
    for k in range(1, d + 1):
        A_ub.append([-krawtchouk(k, i, d, M) for i in idx])
        b_ub.append(krawtchouk(k, 0, d, M))
    res = linprog(c, A_ub=np.array(A_ub, float), b_ub=np.array(b_ub, float),
                  bounds=[(0, None)] * len(idx), method="highs")
    if not res.success:
        return float("inf")
    return 1.0 + float(-res.fun)


def delsarte_min_n_for_radius(d, M, R):
    """Delsarte-style LP lower bound on the SIZE of a covering code of radius R.
    Uses the LP relaxation of the set-covering problem, which by symmetry of the
    Hamming scheme has the optimal fractional value M^d / |B(R)|."""
    return (M ** d) / sphere_size(d, M, R)


# ------------------------------------- Kronecker spectrum of the kernel
def exchangeable_spectrum(d, M, theta):
    """Exact eigenvalues of the full kernel matrix over [M]^d under the
    isotropic exchangeable kernel exp(-theta * d_H).

    Gamma_full = B^{(x)d} with B = (1 - e^{-theta}) I_M + e^{-theta} J_M.
    Eigenvalues of B: 1 + (M-1)e^{-theta} (once), 1 - e^{-theta} (M-1 times).

    Returns (eigenvalues, multiplicities) indexed by j = 0..d.
    """
    e = np.exp(-theta)
    lam_plus = 1.0 + (M - 1) * e
    lam_minus = 1.0 - e
    eigs = np.array([lam_plus ** (d - j) * lam_minus ** j for j in range(d + 1)])
    mult = np.array([comb(d, j) * (M - 1) ** j for j in range(d + 1)])
    return eigs, mult


def information_gain_bound(n, d, M, theta, sigma2=1e-6):
    """Upper bound on the maximum information gain gamma_n for the exchangeable
    kernel, from the exact spectrum.  Uses the standard eigenvalue bound
    gamma_n <= 1/2 * sum_j m_j log(1 + n * lambda_j / sigma2) truncated greedily:
    we take the n largest eigenvalues (with multiplicity) as the dominant
    subspace, which is valid since Gamma(A) is a principal submatrix."""
    eigs, mult = exchangeable_spectrum(d, M, theta)
    order = np.argsort(-eigs)
    taken, total = 0, 0.0
    for j in order:
        if taken >= n:
            break
        take = min(int(mult[j]), n - taken)
        total += take * np.log(1.0 + eigs[j] / sigma2)
        taken += take
    return 0.5 * total
