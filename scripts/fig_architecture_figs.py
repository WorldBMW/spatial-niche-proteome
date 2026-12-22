"""Architecture figures 1-2: clean stacked style, auto height."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.font_manager as fm

OUT = r"G:\ai_paper\experiment2_fm_time\papers\BIB_Original\figures_v28"
MM = 1 / 25.4
FONT = "Arial" if "Arial" in {f.name for f in fm.fontManager.ttflist} else "DejaVu Sans"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
FILL, EDGE, INK = "#E9F2FA", "#8FA9BF", "#333333"
VB = 200.0


class Sheet:
    def __init__(self):
        self.fig = plt.figure(figsize=(159 * MM, VB * MM))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, 159); self.ax.set_ylim(0, VB); self.ax.axis("off")
        self.y = VB - 3.0
        self.x0, self.w = 7, 145
        self.bottom = self.y

    def box(self, lines, fill="white", bold_first=False, fs=6.4, x=None, w=None):
        x = self.x0 if x is None else x
        w = self.w if w is None else w
        lh, pad = 2.95, 2.7
        h = 2 * pad + lh * len(lines)
        self.ax.add_patch(FancyBboxPatch((x, self.y - h), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                         fc=fill, ec=EDGE, lw=0.65, zorder=2))
        for i, ln in enumerate(lines):
            self.ax.text(x + w / 2, self.y - pad - lh * (i + 0.5) + 0.3, ln, ha="center", va="center",
                         fontsize=fs, color=INK, zorder=3,
                         fontweight=("bold" if (bold_first and i == 0) else "normal"))
        self.y -= h
        self.bottom = min(self.bottom, self.y)
        return h

    def arrow(self, x, y_from, y_to):
        self.ax.add_patch(FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>", mutation_scale=6.5,
                                          lw=0.65, color="#767676", shrinkA=0, shrinkB=0, zorder=1))

    def gap_arrow(self, g=5.0):
        self.arrow(self.x0 + self.w / 2, self.y, self.y - g)
        self.y -= g

    def split(self, gap=2.4, drop=2.4, inset=2.0, pad_mid=3.0):
        wHalf = (self.w - 2 * inset - pad_mid) / 2
        xL = self.x0 + inset
        xR = xL + wHalf + pad_mid
        self.ax.plot([xL + wHalf / 2, xR + wHalf / 2], [self.y - gap, self.y - gap], lw=0.65, color="#767676", zorder=1)
        self.ax.plot([self.x0 + self.w / 2] * 2, [self.y, self.y - gap], lw=0.65, color="#767676", zorder=1)
        self.arrow(xL + wHalf / 2, self.y - gap, self.y - gap - drop)
        self.arrow(xR + wHalf / 2, self.y - gap, self.y - gap - drop)
        self.y -= gap + drop
        return xL, xR, wHalf

    def pair(self, left, right, fill_left="white", gap=4.6):
        """Two side-by-side boxes fed by a split; both pushed by arrows into the next row."""
        xL, xR, wHalf = self.split()
        yTop = self.y
        self.box(left, fill=fill_left, bold_first=True, x=xL, w=wHalf)
        hgt = yTop - self.y
        self.y = yTop
        self.box(right, bold_first=True, x=xR, w=wHalf)
        yBot = yTop - hgt
        self.bottom = min(self.bottom, yBot)
        self.y = yBot - gap
        self.arrow(xL + wHalf / 2, yBot + gap, yBot + 0.4)
        self.arrow(xR + wHalf / 2, yBot + gap, yBot + 0.4)

    def finish(self, name, bottom_pad=2.5):
        top = VB
        low = self.bottom - bottom_pad
        self.ax.set_ylim(low, top)
        self.fig.set_size_inches(159 * MM, (top - low) * MM)
        self.fig.savefig(os.path.join(OUT, name + ".pdf"))
        self.fig.savefig(os.path.join(OUT, name + ".png"), dpi=600)
        plt.close(self.fig)
        print("wrote", name)


# ------------------------------------------------------------------ FIG 1
s = Sheet()
s.box(["H&E whole-slide images at 20×  —  CPTAC NSCLC 203 · PDA 139 (73 with composition score) · UCEC 98 · GBM 100"])
s.gap_arrow(4.6)
s.box(["Non-overlapping 224 × 224 px tiles  →  DINOv2 ViT-L/14 patch embedding (1,024-d per tile)"], fill=FILL)
s.gap_arrow(4.6)
s.box(["Frozen k = 10 morphological dictionary (TCGA-fit)  →  one niche label per tile"], fill=FILL)
s.gap_arrow(4.6)
s.box(["Seven spatial statistic families  →  230-d niche-composition vector",
       "Abundance 10 · Diversity/entropy 14 · Ripley's K 40 · CAF 10 · Transition matrix 100",
       "Pairwise correlation 45 · Tumour–immune interface 11"], fill=FILL)
s.pair(["Spatial arm (primary analysis)", "230-d features, arrangement retained"],
       ["Pooling arm (A4 control)", "1,024-d mean pooling, arrangement discarded"], fill_left=FILL)
s.box(["Per-target Pearson r over 2,000 protein targets  →  BH q < 0.05 (nominal)",
       "five-axis QC of association robustness (Fig. 2)"])
s.finish("Fig1_two_routes", bottom_pad=3.0)

# ------------------------------------------------------------------ FIG 2
s = Sheet()
s.box(["Input: 230-d spatial features + matched bulk proteome from the same patient"])
s.gap_arrow(4.4)
s.box(["A1   Statistical protocol",
       "fold-level mean-r t test vs pooled-OOF Pearson + BH  ·  trigger: ≥2× hits or sign reversal ≥50%"],
      fill=FILL, bold_first=True)
s.gap_arrow(4.4)
s.box(["A2   Covariate ladder",
       "+ age, sex  →  + histological subtype  →  + pathologist composition score",
       "nominal ladder + patient-permutation calibration, q re-mapped in target order"], fill=FILL, bold_first=True)
s.gap_arrow(4.4)
s.box(["A3   Dictionary provenance",
       "frozen vs transductive dictionary  ·  k sensitivity k = 5–20  ·  trigger: overlap <50%"], fill=FILL, bold_first=True)
s.gap_arrow(4.4)
s.box(["A4   Feature type",
       "spatial 230-d vs pooled 1,024-d on the same targets  ·  five-subset ablation  ·  trigger: overlap <30%"],
      fill=FILL, bold_first=True)
s.pair(["A5a   Patient permutation", "null floor: false hits per target"],
       ["A5b   Within-slide permutation", "composition kept, arrangement broken"])
s.arrow(s.x0 + s.w / 2, s.y + 4.6, s.y + 0.4)
s.box(["A5b output at the covariate level:  37 hits  →  1 composition-retained (SLITRK2) + 36 arrangement-dependent",
       "27 of 37 survive the cov ∩ covsub intersection (26 arrangement-dependent + SLITRK2)"], fill="white")
s.gap_arrow(4.4)
s.box(["F1–F6   reproducibility checkpoints",
       "fold-vs-pooled consistency · NaN covariates silencing residualisation · ignored CLI flag",
       "feature-file mismatch · covariate configuration change · branch no-op"], bold_first=True)
s.gap_arrow(4.4)
s.box(["Preset verdicts: pass / review / fail",
       "nominal q < 0.05 is a sensitivity reading only; inference needs permutation calibration (Fig. 3)"], fill=FILL)
s.finish("Fig2_protocol_flow", bottom_pad=3.0)

