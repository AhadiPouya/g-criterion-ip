"""Appendix B: where QuIP's q0 (Proposition 3, eq. 16) is unattainable.

A design with packing radius q has n <= M^(d-q+1) (delete q-1 coordinates; the
runs stay distinct). Compares q0 with that bound and with the Gilbert-Varshamov
value on the 45 (d, M, n) design sets of Section 6.4.

    python check_quip_q0.py
"""
from math import comb
from hamming import frankl_deza_bound      # QuIP's q0, implemented as printed
from run_e11 import grid


def gilbert_varshamov(n, d, M):
    return max([q for q in range(1, d + 1)
                if n * sum(comb(d, l) * (M - 1) ** l for l in range(q)) <= M ** d] or [0])


bad = 0
for d, M, n in grid():
    q0 = frankl_deza_bound(n, d, M)
    if n > M ** (d - q0 + 1):
        bad += 1
        print(f"d={d:2d} M={M} n={n:2d}  q0={q0}  but n > M^(d-q0+1) = {M**(d-q0+1)}"
              f"  (M<=d: {M <= d})  GV value {gilbert_varshamov(n, d, M)}")
print(f"q0 unattainable in {bad} of {len(grid())} design sets")
