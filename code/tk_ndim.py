"""n-dimensional fan T_K^n on the boundary of [-K,K]^n (boundary of the Hafstein-Palacios Roman standard
triangulation), free and convex vertex templates (discrete time) and the continuous-time conewise-linear template.
Discrete:   lambda*      = inf{lam: y>=1, M_i y <= lam y};   lambda*_cvx adds wall rows y_d >= sum_k alpha_k y_k.
Continuous: mu*          = inf{mu: y>=1, for every cone C, ray r of C, mode A: g_C . (A r) <= mu y_r}, g_C = R_C^{-T} y_C;
            mu*_cvx adds the same wall rows. (Every feasible y gives V linear on cones with D^+V(x; A x) <= mu V(x).)
Float LP (HiGHS) bisection: numerical observation.
Usage: python tk_ndim.py dt|ct n K1,K2,... t"""
import sys, json, time, itertools
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix, vstack, hstack, eye as speye


class Tn:
    def __init__(self, n, K):
        self.n, self.K = n, K
        pts = [p for p in itertools.product(range(-K, K + 1), repeat=n) if max(map(abs, p)) == K]
        self.R = np.array(pts, float); self.idx = {p: i for i, p in enumerate(pts)}
        self.cones = []; self.cid = {}; self.meta = []
        for j in range(n):
            free = [k for k in range(n) if k != j]
            for sg in (1, -1):
                for cell in itertools.product(range(-K, K), repeat=n - 1):
                    near = [c if c >= 0 else c + 1 for c in cell]; d = [1 if c >= 0 else -1 for c in cell]
                    for perm in itertools.permutations(range(n - 1)):
                        v = list(near); verts = [self._pt(j, sg, free, v)]
                        for k in perm:
                            v[k] += d[k]; verts.append(self._pt(j, sg, free, v))
                        self.cid[(j, sg, cell, perm)] = len(self.cones); self.cones.append(tuple(verts)); self.meta.append((j, sg, cell))
        self.inv = [np.linalg.inv(self.R[list(c)].T) for c in self.cones]

    def _pt(self, j, sg, free, v):
        z = [0] * self.n; z[j] = sg * self.K
        for k, f in enumerate(free): z[f] = v[k]
        return self.idx[tuple(z)]

    def locate(self, x):
        n, K = self.n, self.K
        j = int(np.argmax(np.abs(x))); sg = 1 if x[j] > 0 else -1; free = [k for k in range(n) if k != j]
        u = K * x[free] / abs(x[j])
        cell = tuple(int(min(max(np.floor(t), -K), K - 1)) for t in u)
        near = np.array([c if c >= 0 else c + 1 for c in cell], float); d = np.array([1 if c >= 0 else -1 for c in cell], float)
        w = np.clip((u - near) * d, 0, 1); perm = tuple(int(i) for i in np.argsort(-w, kind="stable"))
        ci = self.cid[(j, sg, cell, perm)]
        coef = self.inv[ci] @ x
        return ci, np.maximum(coef, 0.0)

    def lift(self, A):
        N = len(self.R); M = lil_matrix((N, N))
        for k in range(N):
            ci, c = self.locate(A @ self.R[k])
            for l, s in enumerate(self.cones[ci]):
                if c[l] > 1e-15: M[k, s] += c[l]
        return csr_matrix(M)

    keep_ids = 0

    def walls(self):
        by = {}
        for ci, c in enumerate(self.cones):
            for k in range(len(c)):
                by.setdefault(tuple(sorted(c[:k] + c[k + 1:])), []).append((ci, c[k]))
        out = []
        for f, lst in by.items():
            if len(lst) != 2: continue
            (c1, _), (c2, dd) = lst
            out.append((self.cones[c1], self.inv[c1] @ self.R[dd], dd) + ((c1, c2),) * self.keep_ids)
        return out

    def ct_rows(self, A):
        """rows (dict ray->coef, ray r): g_C.(A r) as a linear form in y_C."""
        rows = []
        for ci, c in enumerate(self.cones):
            Ginv = self.inv[ci]          # R_C^{-1}; g_C = R_C^{-T} y_C ; g.(A r) = y_C . (R_C^{-1} A r)
            for r in c:
                rows.append((c, Ginv @ (A @ self.R[r]), r))
        return rows


def _solve(blocks, b, N):
    A = vstack(blocks).tocsr(); cobj = np.zeros(N + 1); cobj[-1] = -1
    res = linprog(cobj, A_ub=A, b_ub=np.concatenate(b), bounds=[(1, None)] * N + [(None, 1)], method="highs",
                  options={"time_limit": 1200})
    return res.status == 0 and -res.fun >= 0


def wall_block(W, N):
    C = lil_matrix((len(W), N + 1))
    for j, (cone, al, d) in enumerate(W):
        for s, a in zip(cone, al): C[j, s] += a
        C[j, d] -= 1.0
    return csr_matrix(C)


def feas_dt(Ms, W, lam, N):
    blocks = [hstack([M - lam * speye(N), np.ones((N, 1))]) for M in Ms]; b = [np.zeros(N)] * len(Ms)
    if W: blocks.append(wall_block(W, N)); b.append(np.zeros(len(W)))
    return _solve(blocks, b, N)


def feas_ct(rows, W, mu, N):
    C = lil_matrix((len(rows), N + 1))
    for j, (cone, coef, r) in enumerate(rows):
        for s, a in zip(cone, coef): C[j, s] += a
        C[j, r] -= mu; C[j, N] += 1.0
    blocks = [csr_matrix(C)]; b = [np.zeros(len(rows))]
    if W: blocks.append(wall_block(W, N)); b.append(np.zeros(len(W)))
    return _solve(blocks, b, N)


def bisect(f, lo, hi, tol=1e-6):
    while not f(hi): hi = hi + 2 * abs(hi) + 1
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid): hi = mid
        else: lo = mid
        if hi - lo < tol: break
    return hi


def rot_family(t=2.0):
    c, s = 3 / 5, 4 / 5
    A1 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); A2 = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    L = np.array([[1, t, 0], [0, 1, 0], [0, 0, 1.0]]); Li = np.linalg.inv(L)
    return [L @ A @ Li for A in (A1, A2)], L


def ct_family(t=2.0):
    Sz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.0]]); Sx = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0.0]])
    L = np.array([[1, t, 0], [0, 1, 0], [0, 0, 1.0]]); Li = np.linalg.inv(L)
    return [L @ S @ Li for S in (Sz, Sx)]


def block(As, n, beta=1.0):
    out = []
    for A in As:
        B = np.eye(n) * beta; B[:3, :3] = A; out.append(B)
    return out


if __name__ == "__main__":
    mode, n, Ks, t = sys.argv[1], int(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")], float(sys.argv[4])
    for K in Ks:
        t0 = time.time(); F = Tn(n, K); N = len(F.R); W = F.walls()
        if mode == "dt":
            As, _ = rot_family(t); As = As if n == 3 else block(As, n)
            Ms = [F.lift(A) for A in As]
            lf = bisect(lambda l: feas_dt(Ms, [], l, N), 0.9, 3.0); lc = bisect(lambda l: feas_dt(Ms, W, l, N), 0.9, 3.0)
            out = dict(lam=lf, lam_cvx=lc)
        else:
            As = ct_family(t); As = As if n == 3 else block(As, n, 0.0)
            rows = sum((F.ct_rows(A) for A in As), [])
            mf = bisect(lambda m: feas_ct(rows, [], m, N), -1.0, 1.0); mc = bisect(lambda m: feas_ct(rows, W, m, N), -1.0, 1.0)
            out = dict(mu=mf, mu_cvx=mc)
        print(json.dumps(dict(mode=mode, n=n, K=K, t=t, N=N, cones=len(F.cones), walls=len(W), **out,
                              sec=round(time.time() - t0, 1))), flush=True)
