"""Recompute SLPI / whole-transcriptome Moran's I on an external Visium LUAD cohort
   (GSE273378, stage-I LUAD, independent institution) with the identical S1.8 pipeline."""
import gzip, os, sys, time
import numpy as np, pandas as pd, scipy.io as sio, scipy.sparse as sp
from scipy.spatial import cKDTree

sample = sys.argv[1]                      # e.g. GSM8427429_LM_SD_16
root = r"G:\ai_paper\experiment2_fm_time\data\ext_GSE273378"
outdir = r"G:\ai_paper\experiment2_fm_time\data"
t0 = time.time()

feats = pd.read_csv(os.path.join(root, f"{sample}_features.tsv.gz"), sep="\t", header=None)
bars = pd.read_csv(os.path.join(root, f"{sample}_barcodes.tsv.gz"), sep="\t", header=None)
pos = pd.read_csv(os.path.join(root, f"{sample}_tissue_positions_list.csv.gz"), header=None,
                  names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]).set_index("barcode")
M = sio.mmread(os.path.join(root, f"{sample}_matrix.mtx.gz")).tocsr()   # genes x spots
sym = feats[1].astype(str).values
bc = bars[0].astype(str).values
pos = pos.loc[bc]
keep = pos["in_tissue"].values == 1
coords = pos[["pxl_col", "pxl_row"]].values.astype(float)[keep]
M = M[:, keep]
n = M.shape[1]

tree = cKDTree(coords)
_, idx = tree.query(coords, k=7)
rows = np.repeat(np.arange(n), 6); cols = idx[:, 1:].ravel()
W = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W

lib = np.asarray(M.sum(0)).ravel().astype(float)
libs = np.where(lib > 0, lib, 1.0)
Is = np.empty(M.shape[0])
for s in range(0, M.shape[0], 2000):
    X = M[s:s + 2000].toarray().astype(float)
    X = np.log1p(X * 1e6 / libs[None, :])
    Z = X - X.mean(1, keepdims=True)
    WZ = (W @ Z.T).T
    num = (Z * WZ).sum(1); den = (Z * Z).sum(1)
    Is[s:s + 2000] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

gi = int(np.where(sym == "SLPI")[0][0])
x = np.log1p(M[gi, :].toarray().ravel() * 1e6 / libs)
z = x - x.mean()
I_slpi = float((n / W.sum()) * (z @ (W @ z)) / (z ** 2).sum())
rng = np.random.default_rng(42)
perm = np.array([float((lambda zp: (n / W.sum()) * (zp @ (W @ zp)) / (z ** 2).sum())(rng.permutation(z)))
                 for _ in range(999)])
p_perm = (1 + (perm >= I_slpi).sum()) / 1000

med_expr = np.asarray(M.mean(1)).ravel()
good = np.isfinite(Is) & (med_expr > 0)
pct = 100.0 * (Is[good] < I_slpi).mean()
print(f"{sample}\tspots={n}\tSLPI I={I_slpi:.4f}\tp={p_perm:.3f}\t"
      f"pct={pct:.1f}\tmedianI={np.nanmedian(Is[good]):.4f}\tp95={np.nanpercentile(Is[good],95):.4f}\t"
      f"zero={(x==0).mean():.3f}\tmax={x.max():.2f}\tgenes={good.sum()}\t{time.time()-t0:.0f}s")
np.savez(os.path.join(outdir, f"_ext_{sample}.npz"), x=x, c=coords, I=I_slpi, p=p_perm,
         Is=Is, sym=sym, good=good)

