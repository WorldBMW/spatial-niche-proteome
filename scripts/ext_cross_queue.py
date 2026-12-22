import numpy as np, os, sys
from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding='utf-8')
D = r"G:\ai_paper\experiment2_fm_time\data"
td = np.load(os.path.join(D, "_moran_all_TD1.npz"), allow_pickle=True)
sym_td, Is_td, good_td = td["sym"].astype(str), td["Is"], td["expr"]
ext = ["GSM8427429_LM_SD_16", "GSM8427431_LM_SD_2", "GSM8427437_LM_SD_1216_8", "GSM8427443_LM_SD_15"]
maps = {}
for e in ext:
    z = np.load(os.path.join(D, f"_ext_{e}.npz"), allow_pickle=True)
    s = z["sym"].astype(str)
    m = dict(zip(s, z["Is"]))
    maps[e] = m
    common = [(g, Is_td[i], m[g]) for i, g in enumerate(sym_td)
              if good_td[i] and g in m and np.isfinite(m[g])]
    a = np.array([c[1] for c in common]); b = np.array([c[2] for c in common])
    rho, p = spearmanr(a, b)
    top_td = set(np.array([c[0] for c in common])[np.argsort(a)[-500:]])
    top_ex = set(np.array([c[0] for c in common])[np.argsort(b)[-500:]])
    print(f"{e}\tn={len(common)}\trho={rho:.3f}\tp={p:.1e}\ttop500 overlap={len(top_td & top_ex)}/500 "
          f"({100*len(top_td & top_ex)/500:.1f}%)")

# mean external I per gene (aligned to TD1 genes)
rows, genes, tdv = [], [], []
for i, g in enumerate(sym_td):
    if not good_td[i]:
        continue
    vals = [maps[e][g] for e in ext if g in maps[e] and np.isfinite(maps[e][g])]
    if len(vals) == 4:
        rows.append(np.mean(vals)); genes.append(g); tdv.append(Is_td[i])
genes = np.array(genes, dtype=object); rows = np.array(rows); tdv = np.array(tdv)
rho, p = spearmanr(tdv, rows)
print(f"TD1 vs external mean: n={len(genes)} rho={rho:.3f} p={p:.1e}")
si = int(np.where(genes == "SLPI")[0][0])
print("SLPI: TD1 I=%.3f  ext mean I=%.3f  ext mean pct=%.1f" %
      (tdv[si], rows[si], 100 * (rows < rows[si]).mean()))
np.savez(os.path.join(D, "_ext_cross.npz"), genes=genes, td=tdv, ext=rows, rho=rho)

