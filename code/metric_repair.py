"""Metric-adapted convex certificate from a rational common quadratic Lyapunov function.
System alpha*F_2, alpha = 499/500, CQLF P = L^-T L^-1 (L = [[1,2,0],[0,1,0],[0,0,1]]). In z = L^-1 x coordinates
the modes are alpha*R_i (rational rotations) and N_P(x) = ||z||. Construction (all checks exact, Fractions):
  1. rational points p_j ON the unit sphere (inverse stereographic image of rounded parameters);
  2. D = conv{p_j} from a float hull; exact LOCAL convexity of every edge (=> the closed surface bounds
     a convex polytope whose vertices are the p_j used);
  3. exact facet distances: every facet plane n.x = c has c^2 >= (1-delta)^2 |n|^2  => (1-delta)||z|| <= V(z) <= ||z||,
     V(z) = max_j p_j.z (support function of D; p_j in the unit ball);
  4. template on the normal fan of D: rays r_f = n_f (facet normals), y_f = V(r_f) = c_f; V is linear on each normal
     cone; certificate check V(alpha R_i r_f) <= lam * y_f for every ray f and mode i, lam = alpha/(1-delta), with the
     maximizing vertex certified by exact local optimality (>= all neighbours).
  5. global certificate that the triangulated surface is the boundary of D (exact, integer arithmetic): closed
     orientable simplicial sphere (every edge in exactly two triangles with opposite orientations, V - E + F = 2,
     no degenerate triangle) and every facet plane supports all points: n_f . p_j <= c_f for all f, j (O(m^2) checks).
Back in x-coordinates the fan is L * (normal fan), same certificate (linear covariance). Requires L rational.
Usage: python metric_repair.py NPOINTS delta DEN [global]   (paper: 5000 1/1000 1000000 global)"""
import os, sys, json, time
from math import lcm
from multiprocessing import Pool
from fractions import Fraction as Fr
import numpy as np
from scipy.spatial import ConvexHull


def fib(N):
    i = np.arange(N) + 0.5; phi = np.arccos(1 - 2 * i / N); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def rational_on_sphere(u, den):
    # stereographic from the pole opposite to u's hemisphere: exact rational point on S^2
    sgn = 1 if u[2] <= 0 else -1                       # project from (0,0,-sgn)... choose pole far from u
    a = Fr(u[0] / (1 - sgn * u[2])).limit_denominator(den); b = Fr(u[1] / (1 - sgn * u[2])).limit_denominator(den)
    s = a * a + b * b
    return (2 * a / (s + 1), 2 * b / (s + 1), sgn * (s - 1) / (s + 1))


def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def mv(A, x): return tuple(sum(A[i][k] * x[k] for k in range(3)) for i in range(3))


def _to_int_points(P):
    out = []
    for p in P:
        W = lcm(*(Fr(v).denominator for v in p)); out.append(tuple(int(Fr(v) * W) for v in p) + (W,))
    return out


def _support_chunk(args):
    """For facets (N, C) in integer form, count points with N.X > C W (violations of the support inequality)."""
    facets, pts = args
    X = np.array([p[:3] for p in pts], dtype=object); W = np.array([p[3] for p in pts], dtype=object)
    bad = 0
    for N, C in facets:
        v = X[:, 0] * N[0] + X[:, 1] * N[1] + X[:, 2] * N[2] - W * C
        bad += int(sum(1 for t in v if t > 0))
    return bad


def global_support(P, F, procs=8):
    pts = _to_int_points(P); fac = []
    for t, n, cf in F:
        D = lcm(*(Fr(v).denominator for v in n), Fr(cf).denominator)
        fac.append((tuple(int(Fr(v) * D) for v in n), int(Fr(cf) * D)))
    chunks = [(fac[i::procs], pts) for i in range(procs)]
    with Pool(procs) as pool:
        return sum(pool.map(_support_chunk, chunks))


def sphere_topology(F, nverts):
    edges = {}
    for t, n, cf in F:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            edges.setdefault((a, b), 0); edges[(a, b)] += 1
    und = {}
    for (a, b), c in edges.items():
        und.setdefault(tuple(sorted((a, b))), []).append(((a, b), c))
    manifold = all(len(l) == 2 and l[0][1] == 1 and l[1][1] == 1 and l[0][0] == (l[1][0][1], l[1][0][0]) for l in und.values())
    degenerate = sum(1 for t, n, cf in F if n == (0, 0, 0))
    euler = nverts - len(und) + len(F)
    return dict(oriented_manifold=manifold, euler_characteristic=euler, degenerate_triangles=degenerate)


if __name__ == "__main__":
    Npts, delta, den = int(sys.argv[1]), Fr(sys.argv[2]), int(sys.argv[3])
    t0 = time.time(); alpha = Fr(499, 500); lam = alpha / (1 - delta)
    c, s = Fr(3, 5), Fr(4, 5)
    Rs = [[[c, -s, 0], [s, c, 0], [0, 0, 1]], [[1, 0, 0], [0, c, -s], [0, s, c]]]
    As = [[[alpha * v for v in row] for row in R] for R in Rs]
    P = [rational_on_sphere(u, den) for u in fib(Npts)]
    assert all(dot(p, p) == 1 for p in P)
    H = ConvexHull(np.array([[float(v) for v in p] for p in P]))
    tris = [tuple(int(v) for v in t) for t in H.simplices]
    # orient outward, exact normals
    F = []
    for t in tris:
        a, b, cc = (P[i] for i in t); n = cross(sub(b, a), sub(cc, a))
        if dot(n, a) < 0: t = (t[0], t[2], t[1]); n = tuple(-v for v in n)
        F.append((t, n, dot(n, a)))
    # 2. exact local convexity: for each edge, opposite vertex of the neighbour is strictly/weakly below the plane
    by = {}
    for fi, (t, n, cf) in enumerate(F):
        for k in range(3): by.setdefault(tuple(sorted((t[k], t[(k + 1) % 3]))), []).append((fi, t[(k + 2) % 3]))
    bad_edges = sum(1 for e, l in by.items() if len(l) != 2 or dot(F[l[0][0]][1], P[l[1][1]]) > F[l[0][0]][2]
                    or dot(F[l[1][0]][1], P[l[0][1]]) > F[l[1][0]][2])
    # 3. exact facet distances
    dist_fail = sum(1 for t, n, cf in F if cf * cf < (1 - delta) ** 2 * dot(n, n))
    min_dist = min(float(cf) / float(dot(n, n)) ** 0.5 for t, n, cf in F)
    # adjacency of vertices for local optimality
    nb = {}
    for e in by:
        nb.setdefault(e[0], set()).add(e[1]); nb.setdefault(e[1], set()).add(e[0])
    used = sorted(nb); Pf = np.array([[float(v) for v in P[j]] for j in used])
    # 4. certificate on the normal fan: rays = facet normals n_f, y_f = c_f
    fails = 0; worst = Fr(0)
    for t, n, cf in F:
        for A in As:
            z = mv(A, n); zf = np.array([float(v) for v in z])
            j = used[int(np.argmax(Pf @ zf))]; val = dot(P[j], z)
            for _ in range(50):                     # exact hill-climb to a certified local (= global) maximizer
                better = [k for k in nb[j] if dot(P[k], z) > val]
                if not better: break
                j = max(better, key=lambda k: dot(P[k], z)); val = dot(P[j], z)
            ratio = val / cf; worst = max(worst, ratio)
            if ratio > lam: fails += 1
    bits = max(max(abs(Fr(v).numerator).bit_length(), Fr(v).denominator.bit_length()) for t, n, cf in F for v in n + (cf,))
    from math import gcd
    def prim(n):
        D = lcm(*(Fr(v).denominator for v in n)); z = [int(Fr(v) * D) for v in n]; g = gcd(*z); return tuple(v // g for v in z)
    distinct_dirs = len(set(prim(n) for t, n, cf in F))
    topo = sphere_topology(F, len(used)) if len(used) == len(P) else dict(unused_points=len(P) - len(used))
    support_fails = global_support(P, F) if len(sys.argv) > 4 and sys.argv[4] == "global" else None
    print(json.dumps(dict(points=Npts, delta=str(delta), lam=str(lam), lam_float=float(lam), vertices=len(used),
                          rays=len(F), normal_cones=len(used), bad_edges=bad_edges, facet_distance_fails=dist_fail,
                          min_facet_distance=min_dist, rate_fails=fails, worst_rate=float(worst), max_bits=bits,
                          global_support_fails=support_fails, distinct_ray_directions=distinct_dirs, **topo,
                          sec=round(time.time() - t0, 1))), flush=True)
