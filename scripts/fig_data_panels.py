"""Data figures 3-6, publication style (bioinformatics conventions)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

RES = r"G:\ai_paper\experiment2_fm_time\results_vitl14_jbi_r6_authoritative"
EXP = r"G:\ai_paper\experiment2_fm_time\results\expand\pda"
PDA = r"G:\ai_paper\experiment2_fm_time\results\covsub_pda"
OUT = r"G:\ai_paper\experiment2_fm_time\papers\BIB_Original\figures_v28"
MM = 1 / 25.4
FONT = "Arial" if "Arial" in {f.name for f in fm.fontManager.ttflist} else "DejaVu Sans"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
    "font.size": 6.4, "axes.titlesize": 6.4, "axes.labelsize": 6.4,
    "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "legend.fontsize": 6.0,
    "axes.linewidth": 0.55, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
})
C = dict(blue="#0072B2", sky="#8EC5E8", grey="#4D4D4D", lgrey="#BFBFBF",
         red="#D55E00", orange="#E69F00")
LT = dict(fontsize=8.2, fontweight="bold")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600)
    plt.close(fig)
    print("wrote", name)


def panel(fig, rect, tag):
    ax = fig.add_axes(rect)
    ax.text(-0.16, 1.05, tag, transform=ax.transAxes, **LT, va="bottom", ha="left")
    return ax


def dotplot(ax, pts, sz, cmap, vmin, vmax, cbl, smin=6, smax=95,
            xtl=None, ytl=None, xlab="", ylab="", annot=None):
    """pts: list of (x, y, value)"""
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; vs = [p[2] for p in pts]
    s = smin + (np.asarray(vs) - vmin) / max(vmax - vmin, 1e-9) * (smax - smin)
    sc = ax.scatter(xs, ys, s=s, c=vs, cmap=cmap, vmin=vmin, vmax=vmax,
                    edgecolors="#333333", linewidths=0.35, zorder=3)
    ax.set_xticks(range(len(xtl))); ax.set_xticklabels(xtl)
    ax.set_yticks(range(len(ytl))); ax.set_yticklabels(ytl)
    ax.set_xlim(-0.55, len(xtl) - 0.45); ax.set_ylim(-0.55, len(ytl) - 0.45)
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    for gx in range(len(xtl)):
        ax.axvline(gx, lw=0.3, color="#E5E5E5", zorder=0)
    for gy in range(len(ytl)):
        ax.axhline(gy, lw=0.3, color="#E5E5E5", zorder=0)
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.055, pad=0.035)
    cb.set_label(cbl, fontsize=6.0); cb.ax.tick_params(labelsize=5.6, width=0.5, length=1.6)
    cb.outline.set_linewidth(0.4)
    if annot:
        for a in annot:
            x, y, t = a[0], a[1], a[2]
            dx, dy = (a[3], a[4]) if len(a) > 4 else (0, 0)
            ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="center", va="center", fontsize=5.8, zorder=4)
    return sc


L = lambda p, f: pd.read_csv(os.path.join(p, f))
d_nocov = L(RES, "frozen_nocov/ALL_proteomics_results.csv")
d_cov = L(RES, "frozen_cov/ALL_proteomics_results.csv")
d_covsub = L(RES, "frozen_covsub/ALL_proteomics_results.csv")
d_trans = L(RES, "trans_nocov/ALL_proteomics_results.csv")
d_null = L(RES, "frozen_nocov_caseshuffle/ALL_proteomics_results.csv")
d_pool_cov = L(RES, "pooled_cov/ALL_proteomics_results.csv")
d_pool_covsub = L(RES, "pooled_covsub_r2/ALL_proteomics_results.csv")
d_pda_all = L(EXP, "full_nocov/PDA_proteomics_results.csv")
d_pda2 = L(PDA, "lvl2_full_nocov/PDA_proteomics_results.csv")
d_pda3 = L(PDA, "lvl3_full_compcov/PDA_proteomics_results.csv")
H = lambda d: set(d.loc[d.q_value < 0.05, "target"])
Hn = {k: H(v) for k, v in dict(nocov=d_nocov, cov=d_cov, covsub=d_covsub, trans=d_trans,
                               pool_cov=d_pool_cov, pool_covsub=d_pool_covsub,
                               pda_all=d_pda_all, pda2=d_pda2, pda3=d_pda3).items()}

# =============================================================== FIG 3
fig = plt.figure(figsize=(142 * MM, 54 * MM))
ax = panel(fig, [0.065, 0.20, 0.46, 0.70], "A")
q = d_null["q_value"].fillna(1.0).values
qs = np.sort(q)
y = -np.log10(np.maximum(qs, 1e-4))
nrej = int((q < 0.05).sum())
ax.plot(np.arange(len(y)), y, lw=0.75, color=C["grey"], zorder=3)
ax.fill_between(np.arange(len(y)), 0, y, where=np.arange(len(y)) < nrej,
                color=C["sky"], alpha=0.45, lw=0, zorder=2)
ax.axhline(-np.log10(0.05), ls=(0, (2.5, 2)), lw=0.6, color=C["red"], zorder=1)
ax.text(1990, -np.log10(0.05) + 0.12, "q = 0.05", fontsize=5.8, ha="right", color=C["red"])
ax.annotate(f"{nrej} / {len(q)} targets\n= {100*nrej/len(q):.2f}% rejection\n(not an FDR estimate)",
            xy=(nrej, 1.45), xytext=(560, 3.55), fontsize=5.8, color=C["grey"], linespacing=1.45)
ax.set_xlabel("Targets ranked by q value (n = 2,000)")
ax.set_ylabel("−log$_{10}$(q)")
ax.set_xlim(0, 2000); ax.set_ylim(0, 5.9)
ax.set_xticks([0, 500, 1000, 1500, 2000])

axb = panel(fig, [0.70, 0.19, 0.26, 0.72], "B")
vals = [96, 239]; cols = [C["lgrey"], C["blue"]]
for i, (v, c) in enumerate(zip(vals, cols)):
    axb.plot([i, i], [0, v], lw=1.1, color=c, zorder=2)
    axb.scatter([i], [v], s=30, color=c, edgecolor="#333333", lw=0.45, zorder=3)
    axb.text(i + (0.10 if i == 0 else 0.12), v + (0 if i == 0 else 0), f"{v}", fontsize=6.2,
             ha=("left" if i == 0 else "left"), va="center")
axb.annotate("", xy=(1, 239), xytext=(0, 96),
             arrowprops=dict(arrowstyle="-|>", lw=0.5, color=C["grey"], ls=(0, (3, 2)), mutation_scale=5))
axb.text(0.50, 150, "−143\n(−59.8%)", fontsize=5.8, ha="center", va="center", color=C["grey"], linespacing=1.3,
         bbox=dict(fc="white", ec="none", pad=1.0))
axb.set_xticks([0, 1]); axb.set_xticklabels(["Fold level\nmean-r t", "Pooled OOF\nPearson + BH"])
axb.set_xlim(-0.5, 1.5); axb.set_ylim(0, 290)
axb.set_ylabel("Targets with q < 0.05"); axb.set_xlabel("Statistical protocol (A1)")
axb.text(0.02, 0.97, "19 / 239 sign reversals (7.9%)\nF1 trigger not met", transform=axb.transAxes,
         fontsize=5.8, va="top", linespacing=1.45)
save(fig, "Fig3_null_control")

# =============================================================== FIG 4
fig = plt.figure(figsize=(159 * MM, 88 * MM))

# A diverging composition
ax = panel(fig, [0.115, 0.585, 0.335, 0.375], "A")
rows = [(len(Hn["nocov"]), 207, 32, "No adjustment", "239"),
        (len(Hn["cov"]), 16, 21, "+ Age, sex", "37  (−84.5%)"),
        (len(Hn["covsub"]), 16, 18, "+ Subtype", "34  (−8.1%)")]
for yy, (_, neg, pos, _, _) in zip([2, 1, 0], rows):
    ax.barh(yy, -neg, color=C["grey"], height=0.46, zorder=2)
    ax.barh(yy, pos, color=C["blue"], height=0.46, zorder=2)
    ax.text(-6 if neg >= 40 else -neg - 4, yy, f"{neg}", va="center", ha="right", fontsize=5.8,
            color=("white" if neg >= 40 else C["grey"]), zorder=4)
    ax.text(pos + 6, yy, f"{pos}", va="center", ha="left", fontsize=5.8, color=C["blue"])
for yy, r in zip([2, 1, 0], rows):
    ax.text(80, yy, r[4], va="center", ha="left", fontsize=6.0, fontweight="bold")
ax.axvline(0, lw=0.55, color="#333333")
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([r[3] for r in rows])
ax.set_xlim(-235, 245); ax.set_ylim(-0.55, 2.55)
ax.set_xticks([-200, -150, -100, -50, 0, 50])
ax.set_xticklabels(["200", "150", "100", "50", "0", "50"])
ax.set_xlabel("Nominal hits (q < 0.05)   ← negative r | positive r →")
ax.tick_params(axis="y", pad=2)

# B scatter of shared hits
axb = panel(fig, [0.625, 0.585, 0.325, 0.375], "B")
common = sorted(Hn["nocov"] & Hn["trans"])
ra = d_nocov.set_index("target").loc[common, "pearson"].values
rb = d_trans.set_index("target").loc[common, "pearson"].values
axb.plot([-0.75, 0.6], [-0.75, 0.6], ls=(0, (3, 2)), lw=0.55, color=C["grey"], zorder=1)
axb.axhline(0, lw=0.45, color=C["lgrey"], zorder=0); axb.axvline(0, lw=0.45, color=C["lgrey"], zorder=0)
axb.scatter(ra, rb, s=9, c=C["blue"], lw=0, alpha=0.9, zorder=2)
axb.set_xlim(-0.75, 0.6); axb.set_ylim(-0.75, 0.6)
axb.set_xlabel("Pearson r, frozen dictionary"); axb.set_ylabel("Pearson r, transductive")
axb.text(0.03, 0.97, f"{len(common)} shared of 239 / 168 hits\nJaccard 0.131 · r = {np.corrcoef(ra, rb)[0,1]:.2f} · sign 47/47",
         transform=axb.transAxes, va="top", fontsize=5.7, linespacing=1.5)

# C dot plot feature type x covariate
axc = panel(fig, [0.095, 0.115, 0.315, 0.345], "C")
pts = [(0, 0, len(Hn["cov"])), (1, 0, len(Hn["covsub"])),
       (0, 1, len(Hn["pool_cov"])), (1, 1, len(Hn["pool_covsub"]))]
ov0 = 100 * len(Hn["cov"] & Hn["pool_cov"]) / len(Hn["cov"] | Hn["pool_cov"])
ov1 = 100 * len(Hn["covsub"] & Hn["pool_covsub"]) / len(Hn["covsub"] | Hn["pool_covsub"])
dotplot(axc, pts, None, "Blues", 0, 110, "Nominal hits",
        xtl=["Age, sex", "Age, sex,\nsubtype"], ytl=["Spatial\n(230-d)", "Pooling\n(1,024-d)"],
        xlab="Covariate stratum", ylab="Feature type",
        annot=[(0, 0.40, f"shared {ov0:.1f}%"), (1, 0.40, f"shared {ov1:.1f}%")])
# D lollipop by modality
axd = panel(fig, [0.625, 0.115, 0.29, 0.345], "D")
mods = ["Protein", "RNA", "Phospho"]; hits = [37, 55, 0]; tot = [2000, 500, 500]
cols = [C["blue"], C["orange"], C["lgrey"]]
for i, (h, t, c) in enumerate(zip(hits, tot, cols)):
    rr = 100 * h / t
    axd.plot([i, i], [0, rr], lw=1.1, color=c, zorder=2)
    axd.scatter([i], [rr], s=30, color=c, edgecolor="#333333", lw=0.45, zorder=3)
    axd.text(i, rr + 0.45, f"{h:,} / {t:,}", fontsize=5.8, ha="center", va="bottom")
axd.set_xticks(range(3)); axd.set_xticklabels(mods)
axd.set_xlim(-0.5, 2.5); axd.set_ylim(0, 14.5)
axd.set_ylabel("Hits per 100 targets (%)")
axd.set_xlabel("Outcome modality, same covariate endpoint")
save(fig, "Fig4_nsclc_axes")

# =============================================================== FIG 5
fig = plt.figure(figsize=(159 * MM, 78 * MM))

ax = panel(fig, [0.175, 0.615, 0.30, 0.315], "A")
lv = [len(Hn["pda_all"]), len(Hn["pda2"]), len(Hn["pda3"])]
tags = ["66 / 1,619", "8 / 1,409", "0 / 1,409"]
cols = [C["grey"], C["blue"], C["sky"]]
for yy, v, t, c in zip([2, 1, 0], lv, tags, cols):
    if v > 0:
        ax.plot([0, v], [yy, yy], lw=1.1, color=c, zorder=2)
    ax.scatter([v], [yy], s=28, color=c, edgecolor="#333333", lw=0.45, zorder=3)
    ax.annotate(t, (v, yy), xytext=(9, 0), textcoords="offset points", va="center", fontsize=5.9)
ax.set_yticks([2, 1, 0])
ax.set_yticklabels(["139 pts,\nno cov.", "73 pts,\nno cov.", "73 pts,\n+ comp."])
ax.tick_params(axis="y", pad=2)
ax.set_xlim(0, 95); ax.set_ylim(-0.55, 2.55)
ax.set_xlabel("Nominal hits (q < 0.05)")
ax.axhline(1.5, ls=(0, (2.5, 2)), lw=0.5, color=C["red"], zorder=1)
ax.text(93, 1.58, "cohort + panel change", fontsize=5.4, color=C["red"], ha="right", va="bottom")
ax.set_xticks([0, 20, 40, 60, 80])

axb = panel(fig, [0.63, 0.60, 0.33, 0.315], "B")
tgt = d_pda2.loc[d_pda2.q_value < 0.05].set_index("target")
order_t = tgt["pearson"].sort_values().index.tolist()
y2 = tgt.loc[order_t, "pearson"].values
y3 = d_pda3.set_index("target").loc[order_t, "pearson"].values
yy = np.arange(len(order_t))
for i in range(len(order_t)):
    axb.plot([y2[i], y3[i]], [yy[i], yy[i]], lw=0.6, color=C["lgrey"], zorder=1)
axb.scatter(y2, yy, s=12, c=C["blue"], zorder=3, label="No covariates")
axb.scatter(y3, yy, s=12, c=C["red"], marker="s", zorder=3, label="+ Composition score")
axb.axvline(0, lw=0.45, color=C["grey"], zorder=0)
axb.set_yticks(yy); axb.set_yticklabels(order_t)
axb.set_xlabel("Pearson r"); axb.set_xlim(-0.85, 0.75)
axb.set_ylim(-0.6, len(order_t) - 0.4)
axb.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=2,
           handletextpad=0.15, columnspacing=0.8, borderaxespad=0.0, fontsize=5.8)

axc = panel(fig, [0.175, 0.135, 0.30, 0.275], "C")
axc.barh([0], [3], color=C["blue"], height=0.40)
axc.barh([0], [5], left=[3], color=C["orange"], height=0.40)
axc.text(1.5, 0, "3", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")
axc.text(5.5, 0, "5", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")
axc.text(0.15, 0.36, "composition: CAVIN1, IAPP, VCAN", fontsize=5.2, va="bottom")
axc.text(0.15, -0.44, "arrangement: FHL1, IGFBP3, SFN,\nSLC12A2, UGT2B7", fontsize=5.2, va="top", linespacing=1.45)
axc.set_yticks([]); axc.set_xlim(0, 8.6); axc.set_ylim(-1.20, 0.70)
axc.set_xlabel("Hits surviving within-slide permutation")

axd = panel(fig, [0.63, 0.135, 0.32, 0.275], "D")
pts = [(0, 0, len(Hn["pda2"])), (1, 0, len(Hn["pda3"])),
       (0, 1, 30), (1, 1, 12)]
dotplot(axd, pts, None, "Blues", 0, 30, "Nominal hits", smin=8, smax=95,
        xtl=["No covariates", "+ Composition"], ytl=["Spatial\n(230-d)", "Pooling\n(1,024-d)"],
        xlab="Covariate stratum", ylab="Feature type",
        annot=[(0, 0, "8", 0, -11), (1, 0, "0", 0, -11), (0, 1, "30", 0, 12), (1, 1, "12", 0, 12)])
save(fig, "Fig5_pda")

# =============================================================== FIG 6
D = r"G:\ai_paper\experiment2_fm_time\data"
z = {t: np.load(os.path.join(D, f"_slpi_{t}.npz")) for t in ["TD1", "TD2", "TD3"]}
EXT = [("SD-16", "GSM8427429_LM_SD_16"), ("SD-2", "GSM8427431_LM_SD_2"),
       ("SD-8", "GSM8427437_LM_SD_1216_8"), ("SD-15", "GSM8427443_LM_SD_15")]
ze = {k: np.load(os.path.join(D, f"_ext_{v}.npz")) for k, v in EXT}
cx = np.load(os.path.join(D, "_ext_cross.npz"), allow_pickle=True)

fig = plt.figure(figsize=(159 * MM, 58 * MM))
ax = panel(fig, [0.035, 0.175, 0.235, 0.685], "A")
xd, yd = z["TD1"]["c"][:, 0], z["TD1"]["c"][:, 1]
v = z["TD1"]["x"]
sc = ax.scatter((xd - xd.min()) / 1000, (yd.max() - yd) / 1000, c=v, s=2.6, cmap="magma_r",
                lw=0, vmin=0, vmax=9.5, rasterized=True)
ax.set_aspect("equal")
ax.set_xlabel("x (10³ px)"); ax.set_ylabel("y (10³ px)")
xm = (xd.max() - xd.min()) / 1000
ax.plot([0.035, 0.035 + 1.0 / xm], [0.035, 0.035], transform=ax.transAxes, lw=1.6, color="black",
        solid_capstyle="butt", zorder=5)
ax.text(0.035 + 0.5 / xm, 0.055, "1 ×10³ px", transform=ax.transAxes, fontsize=4.8, ha="center",
        va="bottom", zorder=5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
cb.set_label("SLPI, log1p(CPM)", fontsize=6.0); cb.ax.tick_params(labelsize=5.6, width=0.5, length=1.6)
cb.outline.set_linewidth(0.4)
ax.text(0.02, 0.985, f"n = {len(v):,} spots · I = {z['TD1']['I']:.3f} · p = 0.001", transform=ax.transAxes,
        fontsize=5.3, va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))

axb = panel(fig, [0.405, 0.20, 0.245, 0.66], "B")
lab = ["TD1", "TD2", "TD3", "SD-16", "SD-2", "SD-8", "SD-15"]
vals = [float(z[t]["I"]) for t in ["TD1", "TD2", "TD3"]] + [float(ze[k]["I"]) for k, _ in EXT]
cols = [C["blue"]] * 3 + [C["red"]] * 4
for i, (vv, c) in enumerate(zip(vals, cols)):
    axb.plot([i, i], [0, vv], lw=1.0, color=c, zorder=2)
    axb.scatter([i], [vv], s=22, color=c, edgecolor="#333333", lw=0.4, zorder=3)
    axb.text(i, vv + 0.010, f"{vv:.2f}", ha="center", fontsize=5.0, va="bottom")
axb.axvline(2.5, ls=(0, (2.5, 2)), lw=0.5, color=C["grey"])
axb.text(1.0, 1.02, "GSE189487", transform=axb.get_xaxis_transform(), ha="center", fontsize=5.6, color=C["blue"])
axb.text(5.0, 1.02, "GSE273378", transform=axb.get_xaxis_transform(), ha="center", fontsize=5.6, color=C["red"])
axb.set_xticks(range(7)); axb.set_xticklabels(lab, rotation=45, ha="right")
axb.set_ylim(0, 0.37); axb.set_ylabel("Moran's I (k = 6)")
axb.set_xlabel("Section, stage-I LUAD")

axc = panel(fig, [0.715, 0.175, 0.25, 0.685], "C")
axc.scatter(cx["td"], cx["ext"], s=1.1, c=C["lgrey"], lw=0, alpha=0.5, rasterized=True)
axc.plot([0, 0.36], [0, 0.36], ls=(0, (3, 2)), lw=0.55, color=C["grey"], zorder=2)
g = list(cx["genes"]); si = g.index("SLPI")
axc.scatter([cx["td"][si]], [cx["ext"][si]], s=15, c=C["red"], zorder=4, lw=0)
axc.annotate("SLPI", (cx["td"][si], cx["ext"][si]), xytext=(7, 1), textcoords="offset points",
             fontsize=6.2, color=C["red"], fontweight="bold")
axc.set_xlim(0, 0.37); axc.set_ylim(-0.01, 0.46)
axc.set_xlabel("Moran's I, GSE189487 TD1")
axc.set_ylabel("Mean Moran's I, GSE273378")
axc.text(0.04, 0.96, f"{len(g):,} genes · Spearman ρ = {float(cx['rho']):.2f}",
         transform=axc.transAxes, va="top", fontsize=5.8)
save(fig, "Fig6_slpi")
print("done")



