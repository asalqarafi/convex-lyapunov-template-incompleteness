# Generic incompleteness of convex piecewise-linear Lyapunov functions for switched linear systems

Code, exact certificates, raw results, figures and LaTeX sources for the article

> B. Almogadwy and A. Alqarafi, *Generic incompleteness of convex piecewise-linear Lyapunov functions for switched linear systems* (submitted).

The compiled manuscript is `manuscript/main.pdf` (Springer Nature LaTeX template, `sn-basic` reference style).

## What the code establishes

Linear programs that compute continuous piecewise-affine (CPA) Lyapunov functions on the standard triangulation can add convexity constraints. A convex certificate for the vertex matrices of a polytopic model is valid for every nonlinear system x+ = A(x)x (or dx/dt = A(x)x) with A(x) in their convex hull, so the question reduces to the switched linear system of the vertices. The scripts here compute the template values with and without these constraints, produce exact rational certificates (Farkas certificates of infeasibility, exact primal certificates), certify an integer covering of SO(3) used in the proof of the explicit counterexample, and check the two constructions that restore a convex certificate.

Levels of evidence follow the article: *exact* means integer or rational arithmetic; *numerical* means a floating-point linear program (SciPy HiGHS) and is evidence only.

## Contents

| Path | What it holds |
|---|---|
| `code/fans.py`, `code/tk_fan.py` | Fans: the standard fan `T_K` (boundary of the reflected Kuhn triangulation), Freudenthal and Union Jack fans; wall (convexity) rows |
| `code/lp_templates.py` | Free and convex template values by bisection on floating-point LPs (Fig. 2) |
| `code/exact_convex_bounds.py` | Exact Farkas lower bounds for the convex template and exact primal upper bounds for the free template (Table 1) |
| `code/audit_tk.py` | Checks that `T_K` equals the boundary of the standard triangulation (K <= 6) |
| `code/integer_cover.py`, `code/check_witnesses.py` | Integer covering certificate of SO(3) with words of length <= 24, and its independent re-check (explicit-certificate theorem) |
| `code/tk_ndim.py` | Templates on `T_K^n` in discrete time (n = 4) and in continuous time (Fig. 4) |
| `code/section_nd.py` | Exact check of the coordinate-section lemma (n = 4, 5) and of the irreducible family (n = 3..7) |
| `code/audits.py` | Interpolant convexity near the diagonal threshold, integer count of `LL^T` diagonal, exact continuous-time Farkas certificates |
| `code/predictor.py`, `code/interp_convexity.py` | Hessian-cone predictor and the registered tests (Fig. 6, Fig. 7) |
| `code/hull_recompile.py` | Exact recompilation of free certificates on hull fans (exact-recompilation theorem) |
| `code/metric_repair.py` | Metric-adapted convex certificate with global support and sphere checks (metric-adapted-certificate theorem) |
| `code/figure_data.py`, `code/make_figures.py` | Data for Figs. 1 and 3, and all figures from `results/raw` |
| `code/verify_paper.py` | Re-checks the computable claims printed in the article; prints ALL OK |
| `results/raw/` | All outputs used in the article (JSON lines / JSON / text) |

## Reproducing

```bash
pip install -r requirements.txt
cd code
python verify_paper.py                       # checks the article against results/raw
python make_figures.py ../results/raw ../manuscript/figures
python exact_convex_bounds.py 8 17/10 21/20 hk 2   # one exact certificate pair (K = 8)
python integer_cover.py 24 120               # covering certificate: about 5 min, about 4 GB RAM
python check_witnesses.py 24 120 out/witness_H24_g120.npy
python metric_repair.py 5000 1/1000 1000000 global
```

The usage line of each script is in its docstring. The witness file of the covering certificate (224 MB) is not stored here; `integer_cover.py` regenerates it deterministically, and its SHA-256 digest is `0c685417ccdd38d381324b9201d85532e52e0e112dfcb20ab636c2c0e8b483d8` (also in `results/raw/integer_cover.json`).

## License

MIT (see `LICENSE`).
