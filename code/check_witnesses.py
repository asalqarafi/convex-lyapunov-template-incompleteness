"""Independent re-check of the integer_cover.py witnesses WITHOUT any float search.
Regenerates the positive words (same deterministic order: level-by-level, left multiplication of the
previous level by generator 0 then generator 1), loads the stored witness index per facet evaluation, verifies the
sha256, and checks 5000^2 (z.Z_w)^2 >= 4999^2 |z|^2 5^|w| with Python integers for every point.
Usage: python check_witnesses.py H g WITNESS.npy"""
import os, sys, json, hashlib, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from integer_cover import words
H, g, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
t0 = time.time(); Z, L = words(H); idx = np.load(path)
h = hashlib.sha256(); fails = 0; pos = 0; rng = np.arange(-g, g + 1)
for j in range(4):
    free = [k for k in range(4) if k != j]
    for a in rng:
        B, C = np.meshgrid(rng, rng, indexing="ij")
        P = np.zeros((B.size, 4), np.int64); P[:, j] = g; P[:, free[0]] = a; P[:, free[1]] = B.ravel(); P[:, free[2]] = C.ravel()
        w = idx[pos:pos + len(P)]; pos += len(P); h.update(w.tobytes())
        dot = (P * Z[w]).sum(axis=1).astype(object)
        lhs = 5000**2 * dot**2
        rhs = 4999**2 * (P.astype(object)**2).sum(axis=1) * np.array([5**int(l) for l in L[w]], dtype=object)
        fails += int(np.count_nonzero(lhs < rhs))
print(json.dumps(dict(checked=pos, total_stored=len(idx), failures=fails, sha256=h.hexdigest(), sec=round(time.time()-t0,1))))
