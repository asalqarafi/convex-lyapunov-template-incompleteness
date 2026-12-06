"""Integer certificate of the covering of SO(3) by positive words (Section 5 of the paper).
For every grid point z in Z^4 with ||z||_inf = g (facets x_j = +g; +-q identified) find a positive word w,
|w| <= H, in the unit quaternions q_1 = (2,0,0,1)/sqrt5, q_2 = (2,1,0,0)/sqrt5 of the two generating rotations,
with integer quaternion Z_w (||Z_w||^2 = 5^|w|) such that
        5000^2 (z . Z_w)^2  >=  4999^2 ||z||^2 5^|w|        (exact integer inequality)
i.e. cos(angle(+-q_w, z)) >= 4999/5000, chordal distance <= 1/50.
Witness search: float KD-tree (any method is fine: only the exact check matters). Exact check: Python integers.
Also: full norm check of all words, number of unique grid points vs facet evaluations, and the witness word index
per facet evaluation saved to out/ with its sha256 so that check_witnesses.py can re-check every witness.
Usage: python integer_cover.py H g   (paper: H = 24, g = 120; ~5 min, ~4 GB RAM; witness file 224 MB)"""
import os, sys, json, time
import numpy as np
from scipy.spatial import cKDTree


def qmul_int(a, b):
    a0, a1, a2, a3 = a.T; b0, b1, b2, b3 = b.T
    return np.stack([a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0], axis=1)


def words(H):
    g = np.array([[2, 0, 0, 1], [2, 1, 0, 0]], dtype=np.int64)
    level = g.copy(); Z = [g]; L = [np.ones(2, np.int64)]
    for l in range(2, H + 1):
        level = np.concatenate([qmul_int(level, np.repeat(g[i:i+1], len(level), 0)) for i in range(2)])
        Z.append(level); L.append(np.full(len(level), l, np.int64))
    return np.concatenate(Z), np.concatenate(L)


if __name__ == "__main__":
    H, gg = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    Z, L = words(H)
    # sanity: norms exact
    assert int(np.abs(Z).max()) <= 5 ** 12
    n2 = (Z * Z).sum(axis=1)
    pw = np.array([5 ** l for l in range(H + 1)], dtype=np.int64)
    norm_ok = bool(np.all(n2 == pw[L]))
    assert norm_ok
    import hashlib; hsh = hashlib.sha256(); allidx = []
    U = Z / np.sqrt(5.0) ** L[:, None]
    tree = cKDTree(np.concatenate([U, -U]))
    nW = len(Z)
    fails, checked, maxlen = 0, 0, 0
    rng = np.arange(-gg, gg + 1)
    for j in range(4):
        free = [k for k in range(4) if k != j]
        for a in rng:                       # slice by first free coordinate to bound memory
            B, C = np.meshgrid(rng, rng, indexing="ij")
            P = np.zeros((B.size, 4), np.int64); P[:, j] = gg
            P[:, free[0]] = a; P[:, free[1]] = B.ravel(); P[:, free[2]] = C.ravel()
            Pf = P / np.linalg.norm(P, axis=1, keepdims=True)
            _, idx = tree.query(Pf)
            idx = idx % nW
            allidx.append(idx.astype(np.int32)); hsh.update(idx.astype(np.int32).tobytes())
            W = Z[idx]; Lw = L[idx]
            dot = (P * W).sum(axis=1)                      # |dot| <= 4*120*5^12 < 2^63 : exact int64
            lhs = 5000**2 * (dot.astype(object) ** 2)
            rhs = 4999**2 * (P.astype(object) ** 2).sum(axis=1) * np.array([5**int(l) for l in Lw], dtype=object)
            bad = int(np.count_nonzero(lhs < rhs))
            fails += bad; checked += len(P); maxlen = max(maxlen, int(Lw.max()))
    os.makedirs("out", exist_ok=True); np.save(f"out/witness_H{H}_g{gg}.npy", np.concatenate(allidx))
    # unique points: z with ||z||_inf = g and at least one coordinate equal to +g (facets j share points)
    from math import comb
    m = 2 * gg + 1; uniq = 0
    for k in range(1, 5):   # exactly k coords equal +g, the rest in [-g, g-1]
        uniq += comb(4, k) * (m - 1) ** (4 - k)
    print(json.dumps(dict(all_norms_exact=norm_ok, unique_points=uniq, witness_sha256=hsh.hexdigest(), H=H, g=gg, words=nW, grid_points=checked, failures=fails, max_len=maxlen,
                          sec=round(time.time() - t0, 1))), flush=True)
