"""Template values on fans in R^3 (float LP, HiGHS bisection; numerical observation only).

lambda*      : inf lam such that some y >= 1 satisfies M_i y <= lam y        (vertex template, no convexity rows)
lambda*_cvx  : the same with the wall rows that make the interpolant V_y convex: y_d >= alpha y_a + beta y_b + gamma y_c
               for every pair of adjacent cones {a,b,c}, {a,b,d}, d = alpha a + beta b + gamma c.

Families: ROT = rotations about e3 and e1 with cosine 3/5 (rational, generate a dense subgroup of SO(3), JSR = 1);
ROT_S<t> = L ROT L^{-1}, L = [[1,t,0],[0,1,0],[0,0,1]]; ROT_D = D ROT D^{-1}, D = diag(1,d,1).
Usage: python lp_templates.py FAMILY FAN K1,K2,...   (FAN in hk, freud, ujack)"""
import os, sys, json, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix, vstack, hstack, eye as speye
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fans import freud, ujack
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_fan import hk


def walls(F):
    """List (a,b,c,d,alpha,beta,gamma): cones {a,b,c},{a,b,d} share wall {a,b}; d = alpha a + beta b + gamma c."""
    R = np.array(F.rays, float)
    by = {}
    for ci, c in enumerate(F.cones):
        for k in range(3):
            w = tuple(sorted(c[:k] + c[k + 1:]))
            by.setdefault(w, []).append((ci, c[k]))
    out = []
    for (a, b), lst in by.items():
        if len(lst) != 2:
            continue
        (_, c), (_, d) = lst
        coef = np.linalg.solve(R[[a, b, c]].T, R[d])
        out.append((a, b, c, d, *coef))
    return out


def lift(F, A):
    N = len(F.rays)
    M = lil_matrix((N, N))
    for i, r in enumerate(F.rays):
        for s, v in F.coords(np.asarray(A, float) @ np.array(r, float)).items():
            M[i, s] += float(v)
    return csr_matrix(M)


def feasible(Ms, W, lam, N, cvx):
    # variables y (N), t ; maximize t ; M y - lam y + t <= 0 ; y >= 1 ; t <= 1 ; convexity rows
    blocks = [hstack([M - lam * speye(N), np.ones((N, 1))]) for M in Ms]
    b = [np.zeros(N)] * len(Ms)
    if cvx and W:
        C = lil_matrix((len(W), N + 1))
        for j, (a, bb, c, d, al, be, ga) in enumerate(W):
            C[j, a] += al; C[j, bb] += be; C[j, c] += ga; C[j, d] -= 1.0
        blocks.append(csr_matrix(C)); b.append(np.zeros(len(W)))
    A = vstack(blocks).tocsr()
    cobj = np.zeros(N + 1); cobj[-1] = -1
    res = linprog(cobj, A_ub=A, b_ub=np.concatenate(b), bounds=[(1, None)] * N + [(None, 1)], method="highs",
                  options={"time_limit": 600})
    return res.status == 0 and -res.fun >= 0


def value(Ms, W, N, cvx, lo=0.9, hi=3.0, tol=1e-6):
    while not feasible(Ms, W, hi, N, cvx):
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if feasible(Ms, W, mid, N, cvx): hi = mid
        else: lo = mid
        if hi - lo < tol: break
    return hi


def fam(name, d=3.0):
    c, s = 3 / 5, 4 / 5
    A1 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    A2 = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if name == "ROT":
        return [A1, A2]
    if name.startswith("ROT_S"):          # L = [[1,t,0],[0,1,0],[0,0,1]], family L A L^{-1}; extremal gauge ||L^{-1}x||_2
        t = float(name[5:]); L = np.array([[1, t, 0], [0, 1, 0], [0, 0, 1.0]]); Li = np.linalg.inv(L)
        return [L @ A1 @ Li, L @ A2 @ Li]
    D = np.diag([1, d, 1]); Di = np.linalg.inv(D)
    return [D @ A1 @ Di, D @ A2 @ Di]


if __name__ == "__main__":
    famname, fanname, Ks = sys.argv[1], sys.argv[2], [int(k) for k in sys.argv[3].split(",")]
    for K in Ks:
        t0 = time.time()
        F = {"freud": freud, "ujack": ujack, "hk": hk}[fanname](K)
        As = fam(famname)
        Ms = [lift(F, A) for A in As]
        W = walls(F)
        N = len(F.rays)
        lf = value(Ms, W, N, False)
        lc = value(Ms, W, N, True)
        print(json.dumps(dict(fam=famname, fan=fanname, K=K, N=N, walls=len(W), lam=lf, lam_cvx=lc,
                              sec=round(time.time() - t0, 1))), flush=True)
