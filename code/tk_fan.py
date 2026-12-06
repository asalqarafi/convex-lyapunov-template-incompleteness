"""The CPA fan T_K of Hafstein & Palacios Roman: the standard triangulation T^std (Kuhn triangulation reflected
into every orthant) restricted to the boundary of [-K,K]^3. In every facet cell the diagonal joins the corner
nearest to the facet centre (in |.|) to the opposite corner (audit_tk.py checks this against the definition)."""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fans import GFan


def hk(K):
    rays, cones, idx = [], [], {}

    def rid(p):
        p = tuple(p)
        if p not in idx:
            idx[p] = len(rays); rays.append(p)
        return idx[p]
    for p in itertools.product(range(-K, K + 1), repeat=3):
        if max(abs(c) for c in p) == K:
            rid(p)
    for j in range(3):
        for sg in (1, -1):
            free = [k for k in range(3) if k != j]
            for a, b in itertools.product(range(-K, K), repeat=2):
                # near corner (smaller |.|) and step direction per free coordinate
                na, da = (a, 1) if a >= 0 else (a + 1, -1)
                nb, db = (b, 1) if b >= 0 else (b + 1, -1)
                def pt(u, v):
                    w = [0, 0, 0]; w[j] = sg * K; w[free[0]], w[free[1]] = u, v
                    return w
                n0, far = pt(na, nb), pt(na + da, nb + db)
                cones.append((rid(n0), rid(pt(na + da, nb)), rid(far)))
                cones.append((rid(n0), rid(pt(na, nb + db)), rid(far)))
    return GFan(rays, cones, f"hk{K}")
