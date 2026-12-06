"""General simplicial fans in R^3 (and R^2) with integer rays.

A fan is given by integer rays and a list of simplicial cones (index triples).
The value of the template does not depend on the scaling of the rays: rescaling
r_s -> a_s r_s conjugates the lift by a positive diagonal matrix.

Families:
  freud(K)   Freudenthal triangulation of the cube facets (global coordinates)
  ujack(K)   'Union Jack': every facet cell of side 1/K split by its centre into 4 triangles
  octa(K)    lattice triangulation of the octahedron faces {|x|_1 = K}
  bary(F)    barycentric subdivision of a fan F
  stellar    insertion of a ray

Exact arithmetic: fractions.Fraction; floats are used only to pre-select candidate cones.
"""
from fractions import Fraction as Fr
from math import gcd
import itertools
import numpy as np


def prim(v):
    """Primitive integer vector in the direction of a rational vector v (v != 0)."""
    v = [Fr(x) for x in v]
    L = 1
    for x in v:
        L = L * x.denominator // gcd(L, x.denominator)
    w = [int(x * L) for x in v]
    g = 0
    for x in w:
        g = gcd(g, abs(x))
    return tuple(x // g for x in w)


def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def solve3(a, b, c, x):
    """Exact coefficients (ca, cb, cc) with ca*a + cb*b + cc*c = x (Cramer)."""
    d = det3(a, b, c)
    return (Fr(det3(x, b, c), d), Fr(det3(a, x, c), d), Fr(det3(a, b, x), d))


class GFan:
    def __init__(self, rays, cones, name=""):
        self.rays = [tuple(int(v) for v in r) for r in rays]
        self.cones = [tuple(c) for c in cones]
        self.name = name
        self.n = len(self.rays[0])
        self.index = {r: j for j, r in enumerate(self.rays)}
        self._prep()

    def _prep(self):
        R = np.array(self.rays, float)
        self._inv = np.array([np.linalg.inv(R[list(c)].T) for c in self.cones])

    # ------------------------------------------------------------ point location
    def coords(self, x, exact=False):
        """dict ray -> conic coefficient of x in a cone of the fan containing x."""
        if all(v == 0 for v in x):
            return {}
        xf = np.array([float(v) for v in x])
        C = self._inv @ xf                       # (ncones, 3)
        cand = np.where(C.min(axis=1) >= -1e-9 * max(1.0, np.abs(xf).max()))[0]
        order = cand[np.argsort(-C[cand].min(axis=1))]
        if not exact:
            if len(order) == 0:
                raise ValueError("point not located")
            k = order[0]
            return {self.cones[k][l]: max(C[k, l], 0.0) for l in range(3) if C[k, l] > 1e-15}
        xe = [Fr(v) for v in x]
        def attempt(ks):
            for k in ks:
                a, b, c = (self.rays[i] for i in self.cones[k])
                cc = solve3(a, b, c, xe)
                if min(cc) >= 0:
                    return {self.cones[k][l]: cc[l] for l in range(3) if cc[l] != 0}
            return None
        res = attempt(order)
        if res is None:                      # float prefilter missed: exhaustive exact search
            seen = set(int(k) for k in order)
            res = attempt(j for j in range(len(self.cones)) if j not in seen)
        if res is None:
            raise ValueError("point not located exactly")
        return res

    def lift(self, A, exact=False):
        """Lift of A: row k = conic coordinates of A r_k (rays as stored)."""
        if exact:
            Ae = [[Fr(v) for v in row] for row in A]
            out = []
            for r in self.rays:
                Ar = [sum(Ae[a][b] * r[b] for b in range(3)) for a in range(3)]
                out.append(self.coords(Ar, exact=True))
            return out
        Af = np.array([[float(v) for v in row] for row in A])
        N = len(self.rays)
        M = np.zeros((N, N))
        R = np.array(self.rays, float)
        for k in range(N):
            for s, c in self.coords(Af @ R[k]).items():
                M[k, s] += c
        return M

    # ------------------------------------------------------------ exact validity
    def check_complete(self):
        """Exact check that the cones form a complete simplicial fan in R^3:
        nonzero determinants; after orienting every cone positively, every directed
        edge occurs exactly once and its reverse exactly once (closed oriented
        surface, all cones positively oriented => radial map is a covering of some
        degree d >= 1); a generic rational direction lies in exactly one cone => d = 1."""
        oriented = []
        for c in self.cones:
            a, b, cc = (self.rays[i] for i in c)
            d = det3(a, b, cc)
            if d == 0:
                return False, "degenerate cone"
            oriented.append(c if d > 0 else (c[0], c[2], c[1]))
        edges = {}
        for c in oriented:
            for e in ((c[0], c[1]), (c[1], c[2]), (c[2], c[0])):
                edges[e] = edges.get(e, 0) + 1
        for (u, v), m in edges.items():
            if m != 1 or edges.get((v, u), 0) != 1:
                return False, f"edge {u}-{v} multiplicity"
        g = (Fr(1000003), Fr(-777781), Fr(531457))   # generic direction (checked: strict inside)
        hits = 0
        for c in self.cones:
            a, b, cc = (self.rays[i] for i in c)
            co = solve3(a, b, cc, g)
            if min(co) > 0:
                hits += 1
            elif min(co) == 0 and max(co) > 0:
                return False, "generic direction on a boundary; change it"
        return (hits == 1), f"degree {hits}"


def refines(fine, coarse):
    """Exact: every cone of `fine` lies in a cone of `coarse`."""
    bad = 0
    for c in fine.cones:
        pts = [fine.rays[i] for i in c]
        ok = False
        # candidate coarse cones: those containing the barycentre (float prefilter)
        bc = np.array(pts, float).sum(axis=0)
        C = coarse._inv @ bc
        for k in np.argsort(-C.min(axis=1))[:6]:
            a, b, cc = (coarse.rays[i] for i in coarse.cones[k])
            if all(min(solve3(a, b, cc, [Fr(v) for v in p])) >= 0 for p in pts):
                ok = True
                break
        if not ok:
            bad += 1
    return bad == 0, bad


# ------------------------------------------------------------------ families
def freud(K):
    rays, cones = [], []
    idx = {}

    def rid(p):
        if p not in idx:
            idx[p] = len(rays)
            rays.append(p)
        return idx[p]
    for p in itertools.product(range(-K, K + 1), repeat=3):
        if max(abs(c) for c in p) == K:
            rid(p)
    for j in range(3):
        for sg in (1, -1):
            free = [k for k in range(3) if k != j]
            for base in itertools.product(range(-K, K), repeat=2):
                for order in itertools.permutations(range(2)):
                    cur = list(base)
                    vs = []
                    for l in range(3):
                        v = [0, 0, 0]
                        v[j] = sg * K
                        v[free[0]], v[free[1]] = cur
                        vs.append(rid(tuple(v)))
                        if l < 2:
                            cur[order[l]] += 1
                    cones.append(tuple(vs))
    return GFan(rays, cones, f"freud{K}")


def ujack(K):
    """Cube facets, grid of side 1/K, each cell split by its centre into 4 triangles.
    Integer coordinates scaled by 2K."""
    S = 2 * K
    rays, cones, idx = [], [], {}

    def rid(p):
        p = tuple(p)
        if p not in idx:
            idx[p] = len(rays)
            rays.append(p)
        return idx[p]
    for j in range(3):
        for sg in (1, -1):
            free = [k for k in range(3) if k != j]
            for a in range(-K, K):
                for b in range(-K, K):
                    def pt(u, v):
                        w = [0, 0, 0]
                        w[j] = sg * S
                        w[free[0]], w[free[1]] = u, v
                        return w
                    c = rid(pt(2 * a + 1, 2 * b + 1))
                    corners = [pt(2 * a, 2 * b), pt(2 * a + 2, 2 * b), pt(2 * a + 2, 2 * b + 2), pt(2 * a, 2 * b + 2)]
                    ci = [rid(q) for q in corners]
                    for l in range(4):
                        cones.append((c, ci[l], ci[(l + 1) % 4]))
    return GFan(rays, cones, f"ujack{K}")


def octa(K):
    rays, cones, idx = [], [], {}

    def rid(p):
        p = tuple(p)
        if p not in idx:
            idx[p] = len(rays)
            rays.append(p)
        return idx[p]
    for sg in itertools.product((1, -1), repeat=3):
        def P(i, j, k):
            return rid((sg[0] * i, sg[1] * j, sg[2] * k))
        for i in range(K):
            for j in range(K - i):
                k = K - 1 - i - j
                cones.append((P(i + 1, j, k), P(i, j + 1, k), P(i, j, k + 1)))
        for i in range(K - 1):
            for j in range(K - 1 - i):
                k = K - 2 - i - j
                cones.append((P(i, j + 1, k + 1), P(i + 1, j, k + 1), P(i + 1, j + 1, k)))
    return GFan(rays, cones, f"octa{K}")


def unitize(r):
    m = max(abs(v) for v in r)
    return [Fr(v, m) for v in r]


def bary(F):
    """Barycentric subdivision; new rays = sums of the inf-normalised old rays."""
    rays = list(F.rays)
    idx = dict(F.index)

    def rid(v):
        p = prim(v)
        if p not in idx:
            idx[p] = len(rays)
            rays.append(p)
        return idx[p]
    cones = []
    for c in F.cones:
        u = [unitize(F.rays[i]) for i in c]
        ctr = rid([u[0][t] + u[1][t] + u[2][t] for t in range(3)])
        for p in itertools.permutations(range(3)):
            v0 = c[p[0]]
            e = rid([u[p[0]][t] + u[p[1]][t] for t in range(3)])
            cones.append((v0, e, ctr))
    return GFan(rays, cones, F.name + "b")


def stellar(F, x):
    """Insert the ray x (rational vector) by stellar subdivision of the cones containing it."""
    p = prim(x)
    if p in F.index:
        return F
    xe = [Fr(v) for v in p]
    rays = list(F.rays) + [p]
    new = len(rays) - 1
    cones = []
    for c in F.cones:
        a, b, cc = (F.rays[i] for i in c)
        co = solve3(a, b, cc, xe)
        if min(co) >= 0:
            for l in range(3):
                if co[l] > 0:
                    t = list(c)
                    t[l] = new
                    cones.append(tuple(t))
        else:
            cones.append(c)
    return GFan(rays, cones, F.name + "+")
