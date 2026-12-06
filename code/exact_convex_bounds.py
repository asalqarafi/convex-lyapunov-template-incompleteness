"""Exact rational certificates for the CONVEX template on T_K (Hafstein-Palacios Roman fan, 'hk')
for the rational family F_2 = L*ROT*L^{-1}, L = [[1,2,0],[0,1,0],[0,0,1]], ROT = rotations with cosine 3/5
about e3 and e1 (JSR = 1 exactly).

(1) lower bound lambda*_cvx(T_K) >= lam_lo : Farkas certificate z >= 0 with B^T z >= 0, != 0, where B stacks
    (M_i - lam_lo I) (decrease rows) and the wall rows (alpha y_a + beta y_b + gamma y_c - y_d <= 0).
    Construction: float LP -> support S and tight set T -> exact rational solve -> exact check.
(2) upper bound lambda*(T_K) <= lam_up (no convexity): rational y >= 1 with M_i y <= lam_up y, exact check.
Usage: python exact_convex_bounds.py K lam_lo lam_up [fan] [t] [free]   (lam as fractions like 17/10)"""
import os, sys, json, time
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fans import solve3
from tk_fan import hk
from fans import freud, ujack


def family(t=2):
    c, s = Fr(3, 5), Fr(4, 5)
    A1 = [[c, -s, 0], [s, c, 0], [0, 0, 1]]; A2 = [[1, 0, 0], [0, c, -s], [0, s, c]]
    L = [[1, t, 0], [0, 1, 0], [0, 0, 1]]; Li = [[1, -t, 0], [0, 1, 0], [0, 0, 1]]
    mm = lambda X, Y: [[sum(Fr(X[i][k]) * Fr(Y[k][j]) for k in range(3)) for j in range(3)] for i in range(3)]
    return [mm(mm(L, A), Li) for A in (A1, A2)]


def exact_walls(F):
    by = {}
    for c in F.cones:
        for k in range(3):
            by.setdefault(tuple(sorted(c[:k] + c[k + 1:])), []).append(c[k])
    out = []
    for (a, b), l in by.items():
        if len(l) == 2:
            c, d = l
            al, be, ga = solve3(F.rays[a], F.rays[b], F.rays[c], F.rays[d])
            out.append({a: al, b: be, c: ga, d: d and 0 or 0} if False else ((a, al), (b, be), (c, ga), (d, Fr(-1))))
    return out


def rows_exact(F, Mex, lam, W):
    N = len(F.rays); rows = []
    for M in Mex:
        for k in range(N):
            r = dict(M[k]); r[k] = r.get(k, 0) - lam; rows.append(r)
    for w in W:
        r = {}
        for i, v in w: r[i] = r.get(i, 0) + v
        rows.append(r)
    return rows


def float_dual(rows, N):
    R = len(rows)
    BT = lil_matrix((N, R))
    for j, r in enumerate(rows):
        for i, v in r.items(): BT[i, j] = float(v)
    BT = csr_matrix(BT)
    # find z>=0, BT z >= 0, sum(BT z) = 1 ; minimise sum z (sparsity)
    res = linprog(np.ones(R), A_ub=-BT, b_ub=np.zeros(N), A_eq=np.asarray(BT.sum(axis=0)), b_eq=[1.0],
                  bounds=[(0, None)] * R, method="highs")
    return res, BT


def exact_solve(rows, N, z):
    S = [j for j in range(len(rows)) if z[j] > 1e-11]
    w = np.zeros(N)
    for j in S:
        for i, v in rows[j].items(): w[i] += float(v) * z[j]
    T = [i for i in range(N) if abs(w[i]) < 1e-9]
    # unknowns z_S ; equations: (B^T z)_i = 0 for i in T ; sum_{i not in T} (B^T z)_i = 1
    eqs = []
    for i in T:
        eqs.append(({j: rows[j][i] for j in S if i in rows[j]}, Fr(0)))
    norm = {}
    for j in S:
        for i, v in rows[j].items():
            if i not in T: norm[j] = norm.get(j, 0) + v
    eqs.append((norm, Fr(1)))
    # least-squares-free exact solve: Gaussian elimination, free variables set to their float values rounded
    piv = {}
    E = [({k: v for k, v in a.items() if v != 0}, b) for a, b in eqs]
    order = []
    for a, b in E:
        for p, (pa, pb) in piv.items():
            if p in a:
                f = a[p] / pa[p]
                for k, v in pa.items():
                    a[k] = a.get(k, 0) - f * v
                    if a[k] == 0: del a[k]
                b = b - f * pb
        if not a:
            if b != 0: return None, "inconsistent"
            continue
        p = max(a, key=lambda k: z[k])
        # eliminate p from existing pivots
        for q in list(piv):
            qa, qb = piv[q]
            if p in qa:
                f = qa[p] / a[p]
                for k, v in a.items():
                    qa[k] = qa.get(k, 0) - f * v
                    if qa[k] == 0: del qa[k]
                piv[q] = (qa, qb - f * b)
        piv[p] = (a, b); order.append(p)
    sol = {j: Fr(z[j]).limit_denominator(10**6) for j in S if j not in piv}
    for p, (a, b) in piv.items():
        sol[p] = (b - sum(v * sol[k] for k, v in a.items() if k != p)) / a[p]
    return sol, "ok"


def check_dual(rows, N, sol):
    if min(sol.values()) < 0: return False, "negative z"
    w = [Fr(0)] * N
    for j, zj in sol.items():
        for i, v in rows[j].items(): w[i] += v * zj
    return (min(w) >= 0 and max(w) > 0), f"min w = {float(min(w)):.3g}"


def primal(F, Mex, lam):
    N = len(F.rays)
    Ms = []
    for M in Mex:
        A = lil_matrix((N, N))
        for k in range(N):
            for s, v in M[k].items(): A[k, s] = float(v)
        Ms.append(csr_matrix(A))
    from scipy.sparse import vstack, eye
    lf = float(lam) * (1 - 1e-6)
    Aub = vstack([M - lf * eye(N) for M in Ms])
    res = linprog(np.zeros(N), A_ub=Aub, b_ub=np.zeros(Aub.shape[0]), bounds=[(1, None)] * N, method="highs")
    if res.status != 0: return False, "float infeasible"
    y = [Fr(v).limit_denominator(10**9) for v in res.x]
    for M in Mex:
        for k in range(N):
            if sum(v * y[s] for s, v in M[k].items()) > lam * y[k]: return False, f"row {k} fails"
    return True, "ok"


if __name__ == "__main__":
    K = int(sys.argv[1]); lam_lo = Fr(sys.argv[2]); lam_up = Fr(sys.argv[3])
    t0 = time.time()
    fan = sys.argv[4] if len(sys.argv) > 4 else 'hk'; t = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    F = {'hk': hk, 'freud': freud, 'ujack': ujack}[fan](K); As = family(t)
    Mex = [F.lift(A, exact=True) for A in As]
    W = exact_walls(F)
    if len(sys.argv) > 6 and sys.argv[6] == 'free': W = []   # dual for the FREE template (no convexity rows)
    N = len(F.rays)
    rows = rows_exact(F, Mex, lam_lo, W)
    res, BT = float_dual(rows, N)
    out = dict(mode=('free' if not W else 'convex'), fan=fan, t=t, K=K, N=N, lam_lo=str(lam_lo), lam_up=str(lam_up))
    if res.status != 0:
        out["dual"] = "float LP found no certificate"
    else:
        sol, msg = exact_solve(rows, N, res.x)
        ok, m2 = check_dual(rows, N, sol) if sol else (False, msg)
        out["dual_exact_ok"] = ok; out["dual_msg"] = m2; out["dual_support"] = len(sol or {})
    ok, m = primal(F, Mex, lam_up)
    out["primal_free_exact_ok"] = ok; out["primal_msg"] = m
    out["sec"] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
