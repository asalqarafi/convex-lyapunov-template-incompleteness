"""Figures of the paper, drawn only from the files in results/raw (no new computation).
Usage: python make_figures.py RAWDIR OUTDIR"""
import os, sys, json
from fractions import Fraction as Fr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import TwoSlopeNorm

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2, "lines.markersize": 4,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7",
     "grey": "#666666", "sky": "#56B4E9"}
W1 = 3.35   # one two-column journal column, inches


def jl(name):
    return [json.loads(l) for l in open(os.path.join(RAW, name)) if l.strip() and not l.startswith("#")]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig)


# Fig 1: template values for the sheared family F_2 on three fans
fig, ax = plt.subplots(figsize=(W1, 2.3))
for fan, col, lab in (("hk", C["blue"], r"$T_K$ (standard)"), ("freud", C["orange"], "Freudenthal"),
                      ("ujack", C["green"], "Union Jack")):
    d = jl(f"lp_values_ROT_S2_{fan}.jsonl"); K = [r["K"] for r in d]
    ax.plot(K, [r["lam_cvx"] - 1 for r in d], "-o", color=col, label=lab + r", convex $\lambda^*_{\rm cvx}$")
    ax.plot(K, [r["lam"] - 1 for r in d], "--", marker="s", mfc="none", color=col, label=lab + r", free $\lambda^*$")
ex = [r for r in jl("exact_convex_bounds.txt") if r.get("fan") == "hk"] + [json.load(open(os.path.join(RAW, "exact_convex_bounds_K16.json")))]
ax.plot([r["K"] for r in ex], [float(Fr(r["lam_lo"])) - 1 for r in ex], "v", color="k", ms=5,
        label=r"exact lower bound on $\lambda^*_{\rm cvx}(T_K)$")
ax.plot([r["K"] for r in ex], [float(Fr(r["lam_up"])) - 1 for r in ex], "^", color="k", mfc="none", ms=5,
        label=r"exact upper bound on $\lambda^*(T_K)$")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel(r"mesh parameter $K$")
ax.set_ylabel(r"template value $-\,1$  (JSR $=1$)")
ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=5.5)
save(fig, "fig_values.pdf")

# Fig 2: Hessian-cone margin on the facet x3 = 1
z = np.load(os.path.join(RAW, "fig_margin.npz")); g = z["grid"]
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.75), constrained_layout=True)
lim = float(max(np.nanmax(np.abs(z["shear"])), np.nanmax(np.abs(z["diag"]))))
norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
for ax, key, title in ((axs[0], "shear", r"$L=I+2e_1e_2^\top$"), (axs[1], "diag", r"$L=\mathrm{diag}(1,1.5,1)$")):
    im = ax.pcolormesh(g, g, z[key], cmap="RdBu", norm=norm, shading="auto", rasterized=True)
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal"); ax.set_title(title); ax.set_xlabel("$u$")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
axs[0].set_ylabel("$v$")
cb = fig.colorbar(im, ax=axs, shrink=0.85); cb.set_label("cone margin", fontsize=7)
save(fig, "fig_margin.pdf")

# Fig 3: diagonal threshold
hk = jl("audits_hkcompat.jsonl")
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.9), constrained_layout=True)
ds = [1.5, 1.8, 2.0, 2.05, 2.2, 2.5, 3.0]
cols = [C["blue"], C["sky"], C["green"], C["orange"], C["red"], C["purple"], "k"]
for d, col in zip(ds, cols):
    rr = sorted([r for r in hk if r["case"] == f"diag(1,{d},1)"], key=lambda r: r["K"])
    K = [r["K"] for r in rr]; m = [min(r["interior"]["min"], r["axis"]["min"], r["junction"]["min"]) for r in rr]
    axs[0].plot(K, m, "-o", color=col, ms=3, label=f"$d={d}$")
axs[0].axhline(0, color=C["grey"], lw=0.6); axs[0].set_yscale("symlog", linthresh=1e-5)
axs[0].set_xscale("log", base=2); axs[0].set_xticks([2, 4, 8, 16]); axs[0].set_xticklabels(["2", "4", "8", "16"])
axs[0].set_xlabel("$K$"); axs[0].set_ylabel("min. relative wall slack")
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=5.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
pr = [r for r in jl("predictor_K8_K12.jsonl") if r["case"].startswith("diag")]
dd = [float(r["case"][4:]) for r in pr]; gap = [r["K12"]["lam_cvx"] - r["K12"]["lam"] for r in pr]
axs[1].plot(dd, gap, "o", color=C["blue"]); axs[1].axvline(2, color=C["red"], lw=0.8, ls="--")
axs[1].set_yscale("log"); axs[1].set_xlabel("$d$"); axs[1].set_ylabel(r"$\lambda^*_{\rm cvx}-\lambda^*$ at $K=12$")
save(fig, "fig_threshold.pdf")

# Fig 4: generic incompleteness (shear curve and random conjugations), K = 8
b = jl("predictor_K8.jsonl")
sh = sorted([r for r in b if r["case"].startswith("shear")], key=lambda r: float(r["case"][5:]))
rn = [r for r in b if r["case"].startswith("rnd")]
fig, axs = plt.subplots(1, 2, figsize=(W1, 1.9), constrained_layout=True)
t = [float(r["case"][5:]) for r in sh]
axs[0].plot(t, [r["K8"]["lam_cvx"] for r in sh], "-o", color=C["red"], ms=3, label=r"$\lambda^*_{\rm cvx}(T_8)$")
axs[0].plot(t, [r["K8"]["lam"] for r in sh], "-s", color=C["blue"], ms=3, mfc="none", label=r"$\lambda^*(T_8)$")
axs[0].plot(t, [max(r["bound24"], 1.0) for r in sh], ":", color="k", label="certified bound")
axs[0].set_xlabel("shear $t$"); axs[0].set_ylabel("template value"); axs[0].legend(frameon=False, fontsize=6)
axs[1].plot([r["cond"] for r in rn], [r["K8"]["lam_cvx"] - r["K8"]["lam"] for r in rn], "o", color=C["red"], ms=3, mfc="none")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel(r"$\kappa_2(L)$")
axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[1].set_ylabel(r"$\lambda^*_{\rm cvx}-\lambda^*$ at $K=8$")
save(fig, "fig_generic.pdf")

# Fig 5: continuous time
e6 = jl("tk_ndim_ct_n3.jsonl"); cte = jl("audits_ctexact.jsonl")
fig, ax = plt.subplots(figsize=(W1, 2.0))
K = [r["K"] for r in e6]
beta = 1 / 200      # the template rates of A_i - beta I are those of A_i minus beta (exact identity)
ax.plot(K, [r["mu_cvx"] - beta for r in e6], "-o", color=C["red"], label=r"$\mu^*_{\rm cvx}$ (convex, float LP)")
ax.plot(K, [r["mu"] - beta for r in e6], "-s", color=C["blue"], mfc="none", label=r"$\mu^*$ (free, float LP)")
ax.plot([r["K"] for r in cte], [float(Fr(r["mu"])) for r in cte], "v", color="k",
        label=r"exact infeasibility level")
ax.axhline(3 / 2200, color=C["grey"], ls=":", lw=0.8)
ax.text(1.05, 3 / 2200 * 1.25, r"analytic bound $3/2200$", fontsize=6, color=C["grey"])
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
ax.set_xlabel("$K$"); ax.set_ylabel("logarithmic rate"); ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.02, 0.45))
save(fig, "fig_ct.pdf")

# Fig 6: remedies, rays versus certified rate (unscaled F_2, JSR = 1; metric repair is for 0.998 F_2)
fig, ax = plt.subplots(figsize=(W1, 2.1))
exk = {r["K"]: r for r in ex}
Nk = {1: 26, 2: 98, 4: 386, 8: 1538, 16: 6146}
ks = [2, 4, 8, 16]
ax.plot([Nk[k] for k in ks], [float(Fr(exk[k]["lam_lo"])) - 1 for k in ks], "v-", color=C["red"],
        label=r"convex $T_K$: exact lower bound")
ax.plot([Nk[k] for k in ks], [float(Fr(exk[k]["lam_up"])) - 1 for k in ks], "^-", color=C["blue"], mfc="none",
        label=r"free $T_K$: exact upper bound")
hr = jl("hull_recompile.jsonl")
ax.plot([r["hull_rays"] for r in hr], [float(Fr(r["lam"])) - 1 for r in hr], "o-", color=C["green"],
        label="recompiled convex certificate (exact)")
for r in hr:
    ax.annotate(f"$K={r['K']}$", (r["hull_rays"], float(Fr(r["lam"])) - 1), textcoords="offset points", xytext=(4, 3), fontsize=5.5, ha="left")
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of rays"); ax.set_ylabel(r"certified rate $-\,1$")
ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
save(fig, "fig_remedies.pdf")

# Fig 7: robustness region
rb = [r for r in jl("fig_robust.jsonl") if r["largest_delta"] is not None and r["alpha"] != "499/500"]
fig, ax = plt.subplots(figsize=(W1, 1.7))
al = [float(Fr(r["alpha"])) for r in rb]; dl = [r["largest_delta_float"] for r in rb]
ax.fill_between(al, 0, dl, color=C["sky"], alpha=0.5, lw=0)
ax.plot(al, dl, color=C["blue"])
ax.plot([0.998], [47 / 200000], "o", color=C["red"]); ax.annotate(r"$(499/500,\ 47/200000)$", (0.998, 47 / 200000),
                                                                 textcoords="offset points", xytext=(6, -4), fontsize=6)
ax.set_xticks([0.9976, 0.998, 0.9985, 0.999, 0.9995]); ax.set_xticklabels(["0.9976", "0.998", "0.9985", "0.999", "0.9995"])
ax.set_xlabel(r"scale $\alpha$"); ax.set_ylabel(r"admissible $\delta$")
save(fig, "fig_robust.pdf")
print("figures written to", OUT)
