"""Exact convex recompilation. From an exact free certificate y on T_K for F_2 (M_i y <= lam y, rational),
build the hull fan: P_y = conv{r_s / y_s}; cones over the (triangulated) boundary facets of P_y.
The interpolant on that fan equals the gauge G_y (convex). Exact checks (Fractions): (i) convexity of every wall of
the hull fan, (ii) G_y(A_i v) <= lam * G_y(v) for every ray v of the hull fan (G_y evaluated exactly via the hull
cone containing A_i v). Reports rays used and cones.
Usage: python hull_recompile.py K lam"""
import os, sys, json, time
from fractions import Fraction as Fr
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from scipy.sparse import vstack, eye
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_ndim import Tn

c_, s_ = Fr(3, 5), Fr(4, 5)
def fam():
    A1 = [[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]; A2 = [[1, 0, 0], [0, c_, -s_], [0, s_, c_]]
    L = [[1, 2, 0], [0, 1, 0], [0, 0, 1]]; Li = [[1, -2, 0], [0, 1, 0], [0, 0, 1]]
    mm = lambda X, Y: [[sum(Fr(X[i][k]) * Fr(Y[k][j]) for k in range(3)) for j in range(3)] for i in range(3)]
    return [mm(mm(L, A), Li) for A in (A1, A2)]


def solve3(cols, b):
    import sympy as sp
    v = sp.Matrix(cols).T.inv() * sp.Matrix(b)
    return [Fr(int(sp.Rational(x).p), int(sp.Rational(x).q)) for x in v]


def matvec(A, x): return [sum(A[i][k] * x[k] for k in range(3)) for i in range(3)]


if __name__ == "__main__":
    K, lam = int(sys.argv[1]), Fr(sys.argv[2])
    t0 = time.time(); F = Tn(3, K); N = len(F.R); As = fam(); Af = [np.array(A, float) for A in As]
    Ms = [F.lift(A) for A in Af]
    lf = float(lam) * (1 - 1e-6)
    res = linprog(np.zeros(N), A_ub=vstack([M - lf * eye(N) for M in Ms]), b_ub=np.zeros(2 * N), bounds=[(1, None)] * N, method="highs")
    y = [Fr(v).limit_denominator(10 ** 6) for v in res.x]
    R = [[int(v) for v in r] for r in F.R]
    pts = np.array([[float(Fr(R[s][k]) / y[s]) for k in range(3)] for s in range(N)])
    H = ConvexHull(pts, qhull_options="Qt")
    verts = sorted(set(int(v) for v in H.vertices))
    tris = [tuple(int(v) for v in t) for t in H.simplices]
    # exact data: hull points q_s = r_s / y_s ; gauge on cone over triangle (a,b,c): G(x) = coefficients of x in rays q
    Q = {s: [Fr(R[s][k]) / y[s] for k in range(3)] for s in verts}
    def gauge_on(t, x):
        co = solve3([Q[t[0]], Q[t[1]], Q[t[2]]], x)
        return co
    # (i) walls of the hull fan: for adjacent triangles (a,b,c),(a,b,d): convexity <=> q_d beyond the plane of (a,b,c)
    by = {}
    for t in tris:
        for k in range(3): by.setdefault(tuple(sorted(t[:k] + t[k + 1:])), []).append((t, t[k]))
    bad_walls = 0; min_wall = None
    for e, lst in by.items():
        if len(lst) != 2: continue
        (t1, _), (_, d) = lst
        co = gauge_on(t1, Q[d]); val = sum(co) - 1          # G_t1-extension at q_d minus 1 ; convex iff <= 0
        min_wall = -val if min_wall is None else min(min_wall, -val)
        if val > 0: bad_walls += 1
    # (ii) rate check at every hull vertex ray v = q_s (G = 1): G(A q_s) <= lam
    worst = Fr(0); fails = 0
    tri_f = [np.linalg.inv(pts[list(t)].T) for t in tris]
    for s in verts:
        for A in As:
            x = matvec(A, Q[s]); xf = np.array([float(v) for v in x])
            cand = sorted(range(len(tris)), key=lambda i: -(tri_f[i] @ xf).min())[:3]
            g = None
            for i in cand:
                co = gauge_on(tris[i], x)
                if min(co) >= 0: g = sum(co); break
            if g is None: fails += 1; continue
            worst = max(worst, g)
            if g > lam: fails += 1
    print(json.dumps(dict(K=K, lam=str(lam), N_hk=N, hull_rays=len(verts), hull_cones=len(tris), bad_walls=bad_walls,
                          min_wall_slack=float(min_wall), worst_rate=str(worst), worst_rate_float=float(worst),
                          rate_fails=fails, sec=round(time.time() - t0, 1))), flush=True)
