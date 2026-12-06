"""Data for two figures that need new computation (cheap, float / exact as stated).

margin  : Hessian-cone margin m(u,v) = min(-s H12, H11 + s H12, H22 + s H12) / max|H| of the chart Hessian of
          N_L(x) = ||L^{-1}x||_2 on the facet x3 = 1 (grid 201 x 201), for the shear L = [[1,2,0],[0,1,0],[0,0,1]] and
          for the diagonal L = diag(1, 1.5, 1). Float evaluation (numerical observation; the sign pattern is the
          content of the classification theorem). Output: results/raw/fig_margin.npz
robust  : for alpha on a grid in [0.990, 0.9995], the largest delta on the grid k/10^6 satisfying the two exact
          sufficient conditions of the robustness theorem with H = 24, eps = 11/200, r > 1117/1000:
          alpha (1 + delta) < 1  and  alpha^H (1 - eps - H delta (1+delta)^(H-1)) r > 1.  Exact (Fractions).
          Output: results/raw/fig_robust.jsonl
Usage: python figure_data.py margin|robust OUTDIR"""
import os, sys, json
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def chart_hessian(Q, u, v):
    z = np.array([u, v, 1.0]); P = np.array([[1.0, 0], [0, 1.0], [0, 0]])
    g = z @ Q @ z; f = np.sqrt(g); gg = 2 * P.T @ Q @ z; Hg = 2 * P.T @ Q @ P
    return Hg / (2 * f) - np.outer(gg, gg) / (4 * f ** 3)


def margin_map(L, n=201):
    Li = np.linalg.inv(L); Q = Li.T @ Li
    grid = np.linspace(-1, 1, n); M = np.full((n, n), np.nan)
    for a, u in enumerate(grid):
        for b, v in enumerate(grid):
            if u == 0 or v == 0: continue
            H = chart_hessian(Q, u, v); s = np.sign(u * v)
            M[b, a] = min(-s * H[0, 1], H[0, 0] + s * H[0, 1], H[1, 1] + s * H[0, 1]) / np.abs(H).max()
    return grid, M


def largest_delta(alpha, H=24, eps=Fr(11, 200), r=Fr(1117, 1000)):
    def ok(dl):
        return alpha * (1 + dl) < 1 and alpha ** H * (1 - eps - H * dl * (1 + dl) ** (H - 1)) * r > 1
    if not ok(Fr(0)): return None
    lo, hi = 0, 10 ** 6                       # integer bisection on delta = k / 10^6 (condition is monotone in delta)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(Fr(mid, 10 ** 6)): lo = mid
        else: hi = mid
    return Fr(lo, 10 ** 6)


if __name__ == "__main__":
    what, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    if what == "margin":
        g, Ms = margin_map(np.array([[1, 2, 0], [0, 1, 0], [0, 0, 1.0]]))
        _, Md = margin_map(np.diag([1, 1.5, 1.0]))
        np.savez_compressed(os.path.join(out, "fig_margin.npz"), grid=g, shear=Ms, diag=Md)
        print(json.dumps(dict(shear_min=float(np.nanmin(Ms)), shear_neg_frac=float(np.nanmean(Ms < 0)),
                              diag_min=float(np.nanmin(Md)), diag_neg_frac=float(np.nanmean(Md < -1e-12)))))
    else:
        with open(os.path.join(out, "fig_robust.jsonl"), "w") as fh:
            for k in range(9900, 9996):
                alpha = Fr(k, 10000); d = largest_delta(alpha)
                rec = dict(alpha=str(alpha), largest_delta=(str(d) if d is not None else None),
                           largest_delta_float=(float(d) if d is not None else None))
                fh.write(json.dumps(rec) + "\n")
            d = largest_delta(Fr(499, 500))
            fh.write(json.dumps(dict(alpha="499/500", largest_delta=str(d), largest_delta_float=float(d))) + "\n")
        print("robust done")
