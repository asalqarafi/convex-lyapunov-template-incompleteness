"""Pre-registered tests of the Hessian-cone criterion and of the quantitative four-point bound.
Family F_L = L R L^{-1} (R = rotations with cosine 3/5 about e3, e1), extremal norm N_L(x) = ||L^{-1}x||_2, JSR = 1.
Predictor (no LP): chart Hessian H of N_L on each facet x_j = sigma, quadrant pattern s = sign(u) sign(v);
compatible iff s H12 <= 0, H11 + s H12 >= 0, H22 + s H12 >= 0 at every grid point (axes: both s).
Four-point ratio r(L): best over lattice parallelograms (sides along two mesh directions, step 1/4) inside one closed
quadrant of a facet.
LP values: float (HiGHS) via lp_templates on T_K.
Usage: python predictor.py diag|random|curve K1,K2,..."""
import os, sys, json, time, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_templates import lift, walls, value
from tk_fan import hk

c_, s_ = 3 / 5, 4 / 5
R1 = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]); R2 = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])


def chart(Q, j, sg, u, v):
    free = [k for k in range(3) if k != j]
    z = np.zeros(3); z[j] = sg; z[free[0]] = u; z[free[1]] = v
    P = np.zeros((3, 2)); P[free[0], 0] = 1; P[free[1], 1] = 1
    g = z @ Q @ z; f = np.sqrt(g); gg = 2 * P.T @ Q @ z; Hg = 2 * P.T @ Q @ P
    return Hg / (2 * f) - np.outer(gg, gg) / (4 * f ** 3), f


def margin(L, n=41):
    Li = np.linalg.inv(L); Q = Li.T @ Li; worst = np.inf
    grid = np.linspace(-1, 1, n)
    for j in range(3):
        for sg in (1, -1):
            for u in grid:
                for v in grid:
                    H, f = chart(Q, j, sg, u, v)
                    ss = [np.sign(u) * np.sign(v)] if u != 0 and v != 0 else [1.0, -1.0]
                    for s in ss:
                        m = min(-s * H[0, 1], H[0, 0] + s * H[0, 1], H[1, 1] + s * H[0, 1]) / np.abs(H).max()
                        worst = min(worst, m)
    return worst


def rect_ratio(L, step=0.25):
    """Best four-point ratio over parallelograms x, x+p, x+q, x+p+q with p, q multiples of `step` along two of the
    three edge directions {(1,0),(0,1),(1,s)} of the quadrant, all corners in the closed quadrant.
    Convex V linear on the mesh: sigma*(V(x+p+q)+V(x)-V(x+p)-V(x+q)) >= 0, sigma = sign((e_a.n_c)(e_b.n_c))."""
    Li = np.linalg.inv(L); best = 1.0
    ks = range(1, int(round(2 / step)) + 1)
    for j in range(3):
        free = [k for k in range(3) if k != j]
        for sg in (1, -1):
            def N(w):
                z = np.zeros(3); z[j] = sg; z[free[0]] = w[0]; z[free[1]] = w[1]; return np.linalg.norm(Li @ z)
            for su, sv in itertools.product((1, -1), repeat=2):
                s = su * sv; E = [np.array([1.0, 0]), np.array([0, 1.0]), np.array([1.0, s])]
                inside = lambda w: w[0] * su >= -1e-12 and w[1] * sv >= -1e-12 and abs(w[0]) <= 1 + 1e-12 and abs(w[1]) <= 1 + 1e-12
                base = [np.array([a, b]) for a in np.arange(-1, 1 + 1e-9, step) for b in np.arange(-1, 1 + 1e-9, step)]
                base = [w for w in base if inside(w)]
                for ia, ib in ((0, 1), (0, 2), (1, 2)):
                    ic = 3 - ia - ib; nc = np.array([-E[ic][1], E[ic][0]])
                    sigma = np.sign((E[ia] @ nc) * (E[ib] @ nc))
                    for x in base:
                        for ka in ks:
                            for kb in ks:
                                for sa in (1, -1):
                                    for sb in (1, -1):
                                        p = sa * ka * step * E[ia]; q = sb * kb * step * E[ib]
                                        sig = sigma * sa * sb
                                        if not (inside(x + p) and inside(x + q) and inside(x + p + q)): continue
                                        A_, B_ = N(x + p + q) + N(x), N(x + p) + N(x + q)
                                        if sig * (A_ - B_) < 0:
                                            best = max(best, (B_ / A_) if sig > 0 else (A_ / B_))
    return best


def lp(L, K):
    Li = np.linalg.inv(L); As = [L @ R @ Li for R in (R1, R2)]
    F = hk(K); Ms = [lift(F, A) for A in As]; W = walls(F); N = len(F.rays)
    return value(Ms, W, N, False, tol=1e-6), value(Ms, W, N, True, tol=1e-6)


def cases(which):
    out = []
    if which == "diag":
        for d in (1.5, 1.8, 1.95, 2.05, 2.2, 2.5, 3.0): out.append((f"diag{d}", np.diag([1, d, 1.0])))
    elif which == "curve":
        for t in np.arange(0, 3.01, 0.25): out.append((f"shear{t:.2f}", np.array([[1, t, 0], [0, 1, 0], [0, 0, 1.0]])))
    else:
        lo, hi = [int(x) for x in which.split(":")]
        for sd in range(lo, hi):
            r = np.random.default_rng(1000 + sd)
            while True:
                L = r.integers(-2, 3, (3, 3)).astype(float)
                if abs(np.linalg.det(L)) >= 1: break
            out.append((f"rnd{sd}", L))
    return out


if __name__ == "__main__":
    which, Ks = sys.argv[1], [int(k) for k in sys.argv[2].split(",")]
    for name, L in cases(which):
        t0 = time.time(); m = margin(L); r = rect_ratio(L)
        rec = dict(case=name, L=L.tolist(), cond=float(np.linalg.cond(L)), margin=m, predicted=("STALL" if m < -1e-9 else "TRACK"),
                   rect_ratio=r, bound24=(0.945 * r) ** (1 / 24), ct_bound=np.log(r) / (5 * np.pi))
        for K in Ks:
            lf, lc = lp(L, K); rec[f"K{K}"] = dict(lam=lf, lam_cvx=lc)
        Kmax = max(Ks); x = rec[f"K{Kmax}"]
        rec["observed"] = "STALL" if x["lam_cvx"] - 1 > 2 * (x["lam"] - 1) else "TRACK"
        rec["sec"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
