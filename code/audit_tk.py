"""Audit that tk_fan.hk(K) equals the boundary fan of the standard triangulation T^std of Hafstein & Palacios Roman
(IFAC-PapersOnLine 2025, Sec. 4.1): simplices S = co{x_0..x_n}, x_j = R^J(z + sum_{i<=j} e_sigma(i)), z in N_0^n,
J subset {1..n}, sigma permutation; keep simplices inside [-K,K]^n meeting the boundary in an (n-1)-face; the boundary
(n-1)-faces (vertices with ||.||_inf = K) are the triangles of the facet triangulation; the fan T_K has these cones.
Also lists the edge directions found in the quadrant u>=0>=v of facet x3=+K.
Usage: python audit_tk.py KMAX"""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_fan import hk


def tstd_boundary(K, n=3):
    tris = set()
    for J in itertools.product((1, -1), repeat=n):
        for sigma in itertools.permutations(range(n)):
            for z in itertools.product(range(K), repeat=n):
                pts = []
                cur = list(z)
                pts.append(tuple(J[i] * cur[i] for i in range(n)))
                for j in range(n):
                    cur[sigma[j]] += 1
                    pts.append(tuple(J[i] * cur[i] for i in range(n)))
                if max(max(abs(c) for c in p) for p in pts) > K: continue
                bd = [p for p in pts if max(abs(c) for c in p) == K]
                if len(bd) == n:
                    # the n boundary vertices must lie on a common facet (same coordinate at +-K)
                    if any(all(p[k] == bd[0][k] and abs(p[k]) == K for p in bd) for k in range(n)):
                        tris.add(frozenset(bd))
    return tris


if __name__ == "__main__":
    for K in range(1, int(sys.argv[1]) + 1):
        A = tstd_boundary(K)
        F = hk(K)
        B = set(frozenset(F.rays[i] for i in c) for c in F.cones)
        dirs = set()
        for t in B:
            pts = list(t)
            if all(p[2] == K and p[0] >= 0 and p[1] <= 0 for p in pts):
                for a, b in itertools.combinations(pts, 2):
                    d = (b[0] - a[0], b[1] - a[1])
                    if d[0] < 0 or (d[0] == 0 and d[1] < 0): d = (-d[0], -d[1])
                    dirs.add(d)
        print(K, "T^std boundary triangles:", len(A), "hk triangles:", len(B), "equal:", A == B,
              "edge directions in quadrant u>=0>=v of x3=K:", sorted(dirs))
