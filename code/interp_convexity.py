"""Is the nodal interpolant of the norm N_L(x) = ||L^{-1}x|| on T_K convex?
For y_r = N_L(r) on the rays of T_K^3, min over walls of (y_d - alpha.y_C) / y_d. Convex iff min >= 0.
Usage: python interp_convexity.py K1,K2,..."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_ndim import Tn
if __name__ == "__main__":
    Ks = [int(k) for k in sys.argv[1].split(",")]
    cases = [(f"diag{d}", np.diag([1, d, 1.0])) for d in (1.0, 1.5, 1.8, 1.95, 2.0, 2.05, 2.2, 2.5, 3.0)]
    cases += [(f"shear{t}", np.array([[1, t, 0], [0, 1, 0], [0, 0, 1.0]])) for t in (0.1, 0.5, 2.0)]
    cases += [("diag_full(1,1.5,2)", np.diag([1, 1.5, 2.0])), ("diag_full(1,1.5,2.2)", np.diag([1, 1.5, 2.2]))]
    for K in Ks:
        F = Tn(3, K); W = F.walls()
        for name, L in cases:
            Li = np.linalg.inv(L); y = np.linalg.norm(F.R @ Li.T, axis=1)
            sl = np.array([(y[d] - al @ y[list(c)]) / y[d] for c, al, d in W])
            print(json.dumps(dict(K=K, case=name, min_rel_slack=float(sl.min()), n_neg=int((sl < -1e-12).sum()), walls=len(W))), flush=True)
