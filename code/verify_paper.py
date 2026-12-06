"""Independent check of the computable claims printed in the manuscript.
Exact arithmetic (Fractions, integers, sympy) wherever the claim is exact; mpmath at 60 digits for square roots and
logarithms; stored result files (results/raw) for computer-certified statements. Also checks the abstract, keywords,
figures, references, repository URL, file sizes and file names.
Prints one line per check and ALL OK at the end (exit code 1 otherwise)."""
import glob, hashlib, json, os, re, sys
from fractions import Fraction as Fr
import mpmath as mp
import sympy as sp

mp.mp.dps = 60
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MAN = os.path.join(ROOT, "manuscript"); RAW = os.path.join(ROOT, "results", "raw")
REPO = "https://github.com/asalqarafi/convex-lyapunov-template-incompleteness"
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {name} {extra}")


def jl(name):
    return [json.loads(l) for l in open(os.path.join(RAW, name)) if l.strip() and not l.startswith("#")]


main = open(os.path.join(MAN, "main.tex")).read()
flat = " ".join(main.split())

# ---------------- front matter -------------------------------------------------------------------------------
def braced(s, key):
    i = s.index(key) + len(key); depth = 1; j = i
    while depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i:j - 1]
abstract = braced(main, "\\abstract{")
report("abstract 150-250 words", 150 <= len(abstract.split()) <= 250, f"({len(abstract.split())})")
report("abstract has no citations", "\\cite" not in abstract)
kw = [k for k in braced(main, "\\keywords{").split(",") if k.strip()]
report("4 to 6 keywords", 4 <= len(kw) <= 6, f"({len(kw)})")
title = re.search(r"\\title\[[^]]*\]\{([^}]*)\}", main).group(1)
report("title present", 0 < len(title.split()) <= 20, f"({len(title.split())} words)")
report("Springer Nature template with sn-basic reference style", "{sn-jnl}" in main and "sn-basic" in main and os.path.exists(os.path.join(MAN, "sn-basic.bst")))
report("MSC 2020 codes present", "MSC Classification" in main)
report("repository URL in introduction and data/code availability", flat.count(REPO) >= 3)
for sec in ("Statements and Declarations", "Funding", "Competing interests", "Author contributions", "Data availability",
            "Code availability", "Ethics approval", "use of AI tools"):
    report(f"back matter: {sec}", sec in main)
report("declarations placed after the references", main.index("\\bibliography{") < main.index("Statements and Declarations"))

# ---------------- classification theorem: symbolic -------------------------------------------------------
u, v, a, b, c, q11, q22, q33, q12, q13, q23 = sp.symbols("u v a b c q11 q22 q33 q12 q13 q23", real=True)
Q = sp.Matrix([[q11, q12, q13], [q12, q22, q23], [q13, q23, q33]])
x = sp.Matrix([u, v, 1])           # facet x3 = 1, so i = 3, (j, k) = (1, 2)
f = sp.sqrt((x.T * Q * x)[0])
fuv0 = sp.simplify(sp.diff(f, u, v).subs({u: 0, v: 0}) - (q33 * q12 - q13 * q23) / q33 ** sp.Rational(3, 2))
report("f_uv(0,0) = (q_ii q_jk - q_ij q_ik)/q_ii^(3/2)", fuv0 == 0)
fd = sp.sqrt(a + b * u ** 2 + c * v ** 2)
okH = all(sp.simplify(e) == 0 for e in (fd ** 3 * sp.diff(fd, u, 2) - b * (a + c * v ** 2),
                                        fd ** 3 * sp.diff(fd, v, 2) - c * (a + b * u ** 2),
                                        fd ** 3 * sp.diff(fd, u, v) + b * c * u * v))
report("diagonal chart Hessian formulas", okH)
uu, vv = sp.symbols("uu vv", nonnegative=True)
report("min of v^2 - |uv| on [-1,1]^2 is -1/4 (at |u| = 1, |v| = 1/2)",
       sp.Rational(1, 4) - sp.Rational(1, 2) == -sp.Rational(1, 4) and
       min(Fr(j, 100) ** 2 - Fr(i, 100) * Fr(j, 100) for i in range(101) for j in range(101)) == Fr(-1, 4))

# ---------------- explicit-certificate theorem: exact ---------------------------------------------------
L = sp.Matrix([[1, 2, 0], [0, 1, 0], [0, 0, 1]])
R1 = sp.Matrix([[sp.Rational(3, 5), -sp.Rational(4, 5), 0], [sp.Rational(4, 5), sp.Rational(3, 5), 0], [0, 0, 1]])
R2 = sp.Matrix([[1, 0, 0], [0, sp.Rational(3, 5), -sp.Rational(4, 5)], [0, sp.Rational(4, 5), sp.Rational(3, 5)]])
al = sp.Rational(499, 500)
P = (L.inv().T) * L.inv()
report("P = L^-T L^-1 = [[1,-2,0],[-2,5,0],[0,0,1]]", P == sp.Matrix([[1, -2, 0], [-2, 5, 0], [0, 0, 1]]))
report("A_i^T P A_i = (499/500)^2 P", all(((al * L * R * L.inv()).T * P * (al * L * R * L.inv()) - al ** 2 * P) == sp.zeros(3, 3)
                                        for R in (R1, R2)))
qrot = lambda w, x_, y, z: sp.Matrix([[w*w+x_*x_-y*y-z*z, 2*(x_*y-w*z), 2*(x_*z+w*y)],
                                      [2*(x_*y+w*z), w*w-x_*x_+y*y-z*z, 2*(y*z-w*x_)],
                                      [2*(x_*z-w*y), 2*(y*z+w*x_), w*w-x_*x_-y*y+z*z]]) / (w*w+x_*x_+y*y+z*z)
report("quaternions (2,0,0,1), (2,1,0,0) represent R1, R2", qrot(2, 0, 0, 1) == R1 and qrot(2, 1, 0, 0) == R2)
NL = lambda uu_, vv_: mp.sqrt((uu_ - 2 * vv_) ** 2 + vv_ ** 2 + 1)
vals = [NL(0, 0), NL(1, 0), NL(0, -1), NL(1, -1)]
report("N_L at (0,0),(1,0),(0,-1),(1,-1) = 1, sqrt2, sqrt6, sqrt11",
       all(abs(p_ - q_) < mp.mpf(10) ** -50 for p_, q_ in zip(vals, (1, mp.sqrt(2), mp.sqrt(6), mp.sqrt(11)))))
r0 = (mp.sqrt(11) + 1) / (mp.sqrt(2) + mp.sqrt(6))
report("r0 = (sqrt11+1)/(sqrt2+sqrt6) > 1117/1000 and > 10/9", r0 > mp.mpf(1117) / 1000 and r0 > mp.mpf(10) / 9, mp.nstr(r0, 8))
report("cos >= 4999/5000 gives chordal distance <= 1/50", Fr(2) - 2 * Fr(4999, 5000) == Fr(1, 50) ** 2)
report("eps = 2(1/50 + sqrt3/240) < 11/200", 2 * (mp.mpf(1) / 50 + mp.sqrt(3) / 240) < mp.mpf(11) / 200)
report("(1 - 11/200) = 189/200", 1 - Fr(11, 200) == Fr(189, 200))
report("(5001/4990)^24 < (189/200)(1117/1000)", Fr(5001, 4990) ** 24 < Fr(189, 200) * Fr(1117, 1000))
report("(499/500)(5001/4990) = 5001/5000", Fr(499, 500) * Fr(5001, 4990) == Fr(5001, 5000))
report("number of positive words of length 1..24 = 33,554,430", sum(2 ** k for k in range(1, 25)) == 33554430)
ic = json.load(open(os.path.join(RAW, "integer_cover.json")))
cw = json.load(open(os.path.join(RAW, "check_witnesses.json")))
hist = json.load(open(os.path.join(RAW, "integer_cover_word_lengths.json")))["witness_length_hist"]
report("covering certificate: 0 failures, 55,990,084 checks, 55,642,561 points, all word norms",
       ic["failures"] == 0 and ic["grid_points"] == 55990084 and ic["unique_points"] == 55642561 and ic["all_norms_exact"]
       and ic["H"] == 24 and ic["g"] == 120 and ic["words"] == 33554430)
report("independent re-check: same digest, 0 failures", cw["failures"] == 0 and cw["checked"] == 55990084 and cw["sha256"] == ic["witness_sha256"])
report("27,395,875 witnesses of length 24; histogram sums to the checks",
       hist["24"] == 27395875 and sum(hist.values()) == 55990084)
for s_ in ("33{,}554{,}430", "55{,}990{,}084", "55{,}642{,}561", "27{,}395{,}875", "5001/5000", "499/500", "1117/1000", "11/200"):
    report(f"printed: {s_}", s_ in main)

# ---------------- robust-obstruction theorem -----------------------------------------------------------------------
def robust_ok(alpha, dl, H=24, eps=Fr(11, 200), r=Fr(1117, 1000)):
    return alpha * (1 + dl) < 1 and alpha ** H * (1 - eps - H * dl * (1 + dl) ** (H - 1)) * r > 1
report("delta = 47/200000 satisfies both conditions at alpha = 499/500", robust_ok(Fr(499, 500), Fr(47, 200000)))
report("delta = 47/200000 + 1e-6 fails (largest on the 1e-6 grid)", not robust_ok(Fr(499, 500), Fr(47, 200000) + Fr(1, 10 ** 6)))
rb = [r for r in jl("fig_robust.jsonl") if r["alpha"] == "499/500"]
report("stored robustness value equals 47/200000", all(r["largest_delta"] == "47/200000" for r in rb))

# ---------------- continuous-time theorem ------------------------------------------------------------------
report("ln(10/9) > 1/10", mp.log(mp.mpf(10) / 9) > mp.mpf(1) / 10)
report("(1/10)/(5 * 22/7) = 7/1100 and 7/1100 - 1/200 = 3/2200", Fr(1, 10) / (5 * Fr(22, 7)) == Fr(7, 1100) and Fr(7, 1100) - Fr(1, 200) == Fr(3, 2200))
report("ln r0/(5 pi) - 1/200 > 3/2200", mp.log(r0) / (5 * mp.pi) - mp.mpf(1) / 200 > mp.mpf(3) / 2200)
ct = {r["K"]: r for r in jl("audits_ctexact.jsonl")}
report("CT Farkas certificates: 3/2200 (K=1,2,4; supports 1,29,97), 1/10 (K=8; support 477)",
       all(ct[k]["dual_exact_ok"] and ct[k]["mu"] == "3/2200" for k in (1, 2, 4)) and ct[8]["mu"] == "1/10"
       and ct[8]["dual_exact_ok"] and [ct[k]["support"] for k in (1, 2, 4, 8)] == [1, 29, 97, 477])

# ---------------- exact template values ---------------------------------------------------------------------------
ex = {r["K"]: r for r in jl("exact_convex_bounds.txt") if r.get("fan") == "hk" and r.get("t") == 2}
e16 = json.load(open(os.path.join(RAW, "exact_convex_bounds_K16.json"))); ex[16] = e16
lo = {k: ex[k]["lam_lo"] for k in (1, 2, 4, 8, 16)}; up = {k: ex[k]["lam_up"] for k in (1, 2, 4, 8, 16)}
report("convex T_K Farkas bounds 2, 9/5, 17/10, 17/10, 17/10", lo == {1: "2", 2: "9/5", 4: "17/10", 8: "17/10", 16: "17/10"}
       and all(ex[k]["dual_exact_ok"] for k in lo), str(lo))
report("free T_K primal bounds 21/10, 5/4, 11/10, 21/20, 51/50", up == {1: "21/10", 2: "5/4", 4: "11/10", 8: "21/20", 16: "51/50"}
       and all(ex[k]["primal_free_exact_ok"] for k in up), str(up))
report("N = 6146 rays at K = 16", e16["N"] == 6146)
hr = {r["K"]: r for r in jl("hull_recompile.jsonl")}
report("recompiled: 5/4, 11/10, 21/20, 51/50 with 36, 100, 261, 745 rays, 0 failures",
       [(hr[k]["lam"], hr[k]["hull_rays"]) for k in (2, 4, 8, 16)] == [("5/4", 36), ("11/10", 100), ("21/20", 261), ("51/50", 745)]
       and all(hr[k]["rate_fails"] == 0 and hr[k]["bad_walls"] == 0 for k in hr))
report("recompiled fans have at most 2N'-4 cones", all(hr[k]["hull_cones"] <= 2 * hr[k]["hull_rays"] - 4 for k in hr))
mr = jl("metric_repair.jsonl")[-1]
report("metric repair: 5000 points, 998/999, 9996 rays, all checks pass, global support, sphere",
       mr["points"] == 5000 and mr["lam"] == "998/999" and mr["rays"] == 9996 and mr["rate_fails"] == 0 and mr["bad_edges"] == 0
       and mr["facet_distance_fails"] == 0 and mr["global_support_fails"] == 0 and mr["oriented_manifold"]
       and mr["euler_characteristic"] == 2 and mr["degenerate_triangles"] == 0 and mr["max_bits"] == 240)
report("metric repair: 3000 points fail the distance check on 314 facets",
       any(r["points"] == 3000 and r["facet_distance_fails"] == 314 for r in jl("metric_repair.jsonl")))
report("998/999 < 1 and (499/500)/(1 - 1/1000) = 998/999", Fr(499, 500) / (1 - Fr(1, 1000)) == Fr(998, 999))

# ---------------- combinatorics and counts -----------------------------------------------------------------------
at = open(os.path.join(RAW, "audit_tk.txt")).read().splitlines()
report("T_K = boundary of the standard triangulation for K <= 6", sum("equal: True" in l for l in at) == 6)
sn = jl("section_nd.jsonl")
secs = [r for r in sn if "equal" in r]
report("sections n = 4, 5; K = 1, 2, 3: equal, no crossing cones",
       {(r["n"], r["K"]) for r in secs} >= {(n, k) for n in (4, 5) for k in (1, 2, 3)} and all(r["equal"] and r["crossing"] == 0 for r in secs))
report("311,040 cones of T_3^5", any(r["n"] == 5 and r["K"] == 3 and r["cones_n"] == 311040 for r in secs))
lie = [r for r in sn if "lie_rank" in r]
report("irreducible family: CQLF identities and Lie rank n(n-1)/2 for n = 3..7",
       sorted(r["n"] for r in lie) == [3, 4, 5, 6, 7] and all(r["lie_rank"] == r["n"] * (r["n"] - 1) // 2 and r["cqlf_identities"] and r["P_positive_definite"] for r in lie))
cnt = jl("audits_count.jsonl")[0]
report("integer conjugations B = 2: 4,608 of 1,647,744; bound 5^6 = 15,625",
       cnt["LLt_diagonal"] == 4608 and cnt["invertible"] == 1647744 and 5 ** 6 == 15625 and cnt["bound_B2"] == 15625)
report("0.28% printed and correct", "0.28\\%" in main and round(100 * 4608 / 1647744, 2) == 0.28)

# ---------------- numerical observations quoted in the text ------------------------------------------------------
b = jl("predictor_K8.jsonl")
rn = [r for r in b if r["case"].startswith("rnd")]; sh = [r for r in b if r["case"].startswith("shear")]
diag = [r for r in jl("predictor_K8_K12.jsonl") if r["case"].startswith("diag")]
agree = sum(r["predicted"] == r["observed"] for r in rn + sh + diag)
report("predictor: 60/60 random, 13/13 shear, 76/80 overall",
       (len(rn), sum(r["predicted"] == r["observed"] == "STALL" for r in rn)) == (60, 60)
       and (len(sh), sum(r["predicted"] == r["observed"] for r in sh)) == (13, 13) and (agree, len(rn + sh + diag)) == (76, 80))
report("no observed value below the certified bound", all(r["K8"]["lam_cvx"] >= r["bound24"] for r in sh))
s2 = {r["case"]: r for r in sh}
report("shear t = 2: bound 1.0027, lambda_cvx(T_8) = 1.766",
       round(s2["shear2.00"]["bound24"], 4) == 1.0027 and round(s2["shear2.00"]["K8"]["lam_cvx"], 3) == 1.766)
dd = {r["case"]: r["K12"] for r in diag}
quoted = {"diag2.05": (1.00198, 1.00211), "diag2.2": (1.00238, 1.00246), "diag2.5": (1.00273, 1.00285), "diag3.0": (1.00373, 1.00418)}
report("diagonal threshold values at K = 12", all((round(dd[k]["lam"], 5), round(dd[k]["lam_cvx"], 5)) == v_ for k, v_ in quoted.items()))
report("four-point ratio at d = 3 at most 1.0008", max(r["rect_ratio"] for r in diag) <= 1.0008 + 1e-4)
hk = jl("audits_hkcompat.jsonl")
def first_neg(case):
    ks = sorted(r["K"] for r in hk if r["case"] == case and min(r[z]["min"] for z in ("interior", "axis", "junction")) < 0)
    return ks[0] if ks else None
report("first non-convex wall: d=3 K=4, d=2.5 K=8, d=2.2 K=12, d<=2.05 none",
       (first_neg("diag(1,3.0,1)"), first_neg("diag(1,2.5,1)"), first_neg("diag(1,2.2,1)")) == (4, 8, 12)
       and all(first_neg(f"diag(1,{d},1)") is None for d in (1.0, 1.5, 1.8, 1.95, 2.0, 2.05)))
rot = {r["K"]: r for r in jl("lp_values_ROT_hk.jsonl")}
report("F_I on T_8: 1.00221 and 1.00246", (round(rot[8]["lam"], 5), round(rot[8]["lam_cvx"], 5)) == (1.00221, 1.00246))
mg = json.load(open(os.path.join(RAW, "fig_margin_summary.json")))
report("margin map: shear min -0.40, 99% negative; diag min 4.4e-5, never negative",
       round(mg["shear_min"], 2) == -0.40 and round(100 * mg["shear_neg_frac"]) == 99 and round(mg["diag_min"], 6) == 4.4e-5 and mg["diag_neg_frac"] == 0)

# ---------------- references, figures, files ---------------------------------------------------------------------
bib = open(os.path.join(MAN, "references.bib")).read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set(k.strip() for grp in re.findall(r"\\cite[tp]?\{([^}]*)\}", main) for k in grp.split(","))
report("every cited key in the bib and every bib entry cited", cited == keys, str(cited ^ keys))
report("every bib entry has a DOI", bib.count("doi=") == len(keys))
figs = re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", main)
report("all figures exist", all(os.path.exists(os.path.join(MAN, f_)) for f_ in figs), str(len(figs)))
big = [p for p in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True) if os.path.isfile(p) and "/.git/" not in p and os.path.getsize(p) > 50 * 2 ** 20]
report("no file over 50 MB", not big, str(big))
names13 = [p for p in glob.glob(os.path.join(ROOT, "**", "*13*"), recursive=True) if "/.git/" not in p]
report("no file or directory name contains 13", not names13, str(names13))
low = main.lower()
for p in glob.glob(os.path.join(ROOT, "code", "*.py")) + [os.path.join(ROOT, "README.md")]:
    if os.path.exists(p) and not p.endswith("verify_paper.py"):
        low += " " + open(p).read().lower()
_H = {'03ecab669ba200ba', '24d7f03d8dc3c366', '7c82602500857aa6', '837dbfe793d67b89', 'a89604ce57440711', 'b81e03f3620d3b43', 'df23d9884b100c8a'}  # sha256 prefixes of internal forbidden terms
bad = sorted({w for w in re.findall(r"[a-z0-9]+", low) if hashlib.sha256(w.encode()).hexdigest()[:16] in _H})
report("no forbidden terms in manuscript, code and README", not bad, str(bad))
_I = {'fffb96cc007b8f96', '69e03750027e6b1e', '8e5f39d697ec216a', '60965168ce762e94', '8e1b5b305de1063e', 'ae3d6e157e29dd9e', 'a925617886e8799c', '6f7a9000cccc11b5'}  # sha256 prefixes of internal project vocabulary
internal = sorted({w for w in re.findall(r"[a-z0-9]+", low) if hashlib.sha256(w.encode()).hexdigest()[:16] in _I})
report("no internal project vocabulary in manuscript, code and README", not internal, str(internal))
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
