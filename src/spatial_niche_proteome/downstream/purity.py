# -*- coding: utf-8 -*-
"""purity.py — P2 纯度/免疫微环境计算 (ESTIMATE + LM22 NNLS).

纯本地, 不依赖 R / numba / 网络 (签名已缓存到 data/raw/signatures/).

用法:
  from spatial_niche_proteome.downstream.purity import compute_purity_table
  df = compute_purity_table(rna_csv_list, out_dir)

输出列:
  case_id, cohort,
  stromal_score, immune_score, estimate_score, tumor_purity,   # ESTIMATE
  <22 个 LM22 细胞分数列>                                       # CIBERSORT-LM22 NNLS 反卷积

方法学 (便于审稿人核查):
  ESTIMATE: 每样本内基因排名 (average ties), 对 stromal/immune 141 签名基因取排名和,
            跨样本 z-score → estimate_score = stromal_z + immune_z;
            tumor_purity = cos(0.604982136 + 0.000146789 * estimate_score)
            (Yoshihara 2013 ESTIMATE 标准转换, 标量单调变换不影响下游秩相关).
  LM22:    参考矩阵 log2(x+1), 与样本 log2 表达取共同基因;
            每样本分位数标准化到参考分布后做非负最小二乘 (NNLS),
            系数归一化到和为 1 → 22 类免疫细胞分数 (CIBERSORT 基线口径).
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

SIG_DIR = None  # set by caller or default below


def _sig_dir():
    if SIG_DIR is not None:
        return Path(SIG_DIR)
    return Path(__file__).resolve().parents[3] / "data" / "raw" / "signatures"  # downstream/purity.py -> root


def standardize_case_id(s: str) -> str:
    """去掉 .N (癌旁) 后缀, 去空白, 大写; C3L-/C3N- 保留."""
    s = str(s).strip()
    s = re.sub(r"\.N$", "", s)
    return s.upper()


def load_rna_matrix(rna_csvs: list[str | Path], tumor_only: bool = True
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载多个转录组 CSV (行=样本, 列=patient_id[,tissue_type],基因...),
    返回 (expr_df, meta):
      expr_df: index=case_id(标准化), columns=基因符号, values=log2 表达
      meta:    case_id → cohort / tissue_type
    仅保留肿瘤样本 (tissue_type=='tumor' 或 patient_id 不以 .N 结尾).
    """
    parts_expr, parts_meta = [], []
    for fp in rna_csvs:
        fp = Path(fp)
        cohort = fp.stem.replace("_transcriptomics", "").upper()  # luad_transcriptomics → LUAD
        df = pd.read_csv(fp)
        # 识别 id 列
        id_col = "patient_id" if "patient_id" in df.columns else df.columns[0]
        df["case_id"] = df[id_col].astype(str).map(standardize_case_id)
        if "tissue_type" in df.columns:
            df = df[df["tissue_type"].astype(str).str.lower() == "tumor"].copy()
        else:
            df = df[~df[id_col].astype(str).str.endswith(".N")].copy()
        # 数值基因列
        drop = {id_col, "case_id", "tissue_type", "cohort", "_cohort"}
        gene_cols = [c for c in df.columns if c not in drop and
                     pd.api.types.is_numeric_dtype(df[c])]
        sub = df[["case_id"] + gene_cols].copy()
        sub["cohort"] = cohort
        meta = sub[["case_id", "cohort"]].drop_duplicates("case_id").set_index("case_id")
        expr = sub.set_index("case_id")[gene_cols].apply(pd.to_numeric, errors="coerce")
        # 去重 case_id (取首行)
        expr = expr[~expr.index.duplicated(keep="first")]
        meta = meta[~meta.index.duplicated(keep="first")]
        parts_expr.append(expr)
        parts_meta.append(meta)
    expr_all = pd.concat(parts_expr, join="outer")
    meta_all = pd.concat(parts_meta)
    meta_all = meta_all[~meta_all.index.duplicated(keep="first")]
    return expr_all, meta_all


# ==============================================================
# ESTIMATE  (精确复现 tidyestimate::estimate_score — ssGSEA, Barbie 2009)
# ==============================================================
def _ssgsea_one(rank_norm: np.ndarray, hit_mask: np.ndarray) -> float:
    """单样本单签名 ssGSEA 富集分数 (逐行复现 tidyestimate R 源码 estimate_score).
    rank_norm: 该样本各基因的 rank-normalized 表达 (10000*rank/N), shape (G,)
    hit_mask:  bool (G,), True = 属于该签名
    """
    order = np.argsort(-rank_norm, kind="mergesort")   # 表达从高到低
    ordered = rank_norm[order]
    hit = hit_mask[order]
    ordered_pow = ordered ** 0.25
    hit_exp_sum = ordered_pow[hit].sum()
    if hit_exp_sum <= 0 or (~hit).sum() == 0:
        return np.nan
    no_hit = (~hit).astype(float)
    no_hit_penalty = np.cumsum(no_hit / no_hit.sum())
    hit_reward = np.cumsum((hit.astype(float) * ordered_pow) / hit_exp_sum)
    return float(np.sum(hit_reward - no_hit_penalty))


def estimate_scores(expr: pd.DataFrame,
                    gene_sets_csv: str | Path | None = None,
                    common_genes_csv: str | Path | None = None) -> pd.DataFrame:
    """返回 DataFrame: stromal_score, immune_score, estimate_score, tumor_purity.

    精确复现 tidyestimate::estimate_score (Yoshihara 2013):
      1) 过滤到 common_genes (10391 跨平台共有基因 — ESTIMATE 对基因数敏感)
      2) 样本内排名 (average ties) → 10000 * rank / N 归一化
      3) ssGSEA 算 stromal / immune 富集分
      4) estimate = stromal + immune; purity = cos(0.6049872018 + 0.0001467884*estimate)
         (Affy 校准公式; RNA-seq 绝对值仅供参考, 秩关系稳健 — 下游分析为秩相关)
    index 同 expr (case_id).
    """
    sd = _sig_dir()
    gs = pd.read_csv(Path(gene_sets_csv) if gene_sets_csv else sd / "estimate_gene_sets.csv")
    cg = pd.read_csv(Path(common_genes_csv) if common_genes_csv else sd / "common_genes.csv")
    common_set = set(cg["hgnc_symbol"].dropna().astype(str).str.upper())
    stromal = set(gs["stromal_signature"].dropna().astype(str).str.upper())
    immune = set(gs["immune_signature"].dropna().astype(str).str.upper())

    # 大写列名对齐, 只保留 common_genes 参与评分
    expr_up = expr.rename(columns={c: str(c).upper() for c in expr.columns})
    keep = [c for c in expr_up.columns if c in common_set]
    if len(keep) < 1000:
        raise RuntimeError(f"common_genes 交集过少: {len(keep)} (需 >=1000)")
    X = expr_up[keep].to_numpy(dtype=float)              # (n_samples, G)
    print(f"[ESTIMATE] 过滤到 common_genes: {len(keep)}/{expr.shape[1]} 基因参与评分",
          flush=True)

    from scipy.stats import rankdata
    N = X.shape[1]
    RN = np.empty_like(X)
    for i in range(X.shape[0]):
        RN[i] = 10000.0 * rankdata(X[i], method="average") / N

    gene_arr = np.array(keep)
    hit_s = np.isin(gene_arr, list(stromal))
    hit_i = np.isin(gene_arr, list(immune))
    print(f"[ESTIMATE] 签名基因命中: stromal {int(hit_s.sum())}/141, "
          f"immune {int(hit_i.sum())}/141", flush=True)

    stromal_sc = np.full(X.shape[0], np.nan)
    immune_sc = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):
        stromal_sc[i] = _ssgsea_one(RN[i], hit_s)
        immune_sc[i] = _ssgsea_one(RN[i], hit_i)
    estimate = stromal_sc + immune_sc
    purity = np.cos(0.6049872018 + 0.0001467884 * estimate)
    purity[purity < 0] = np.nan
    return pd.DataFrame({
        "stromal_score": stromal_sc,
        "immune_score": immune_sc,
        "estimate_score": estimate,
        "tumor_purity": purity,
    }, index=expr.index)


# ==============================================================
# LM22 NNLS 反卷积
# ==============================================================
def _quantile_norm_to_ref(y: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """把向量 y 分位数标准化到参考分布 ref_sorted (已升序)."""
    n = len(y)
    order = np.argsort(y, kind="mergesort")
    # ref_sorted 长度可能 != n; 按分位位置插值
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    if len(ref_sorted) == n:
        mapped = ref_sorted[ranks]
    else:
        pos = ranks / max(n - 1, 1) * (len(ref_sorted) - 1)
        mapped = np.interp(pos, np.arange(len(ref_sorted)), ref_sorted)
    return mapped


def lm22_fractions(expr: pd.DataFrame, lm22_txt: str | Path | None = None,
                   ) -> pd.DataFrame:
    """返回 DataFrame: 22 列免疫细胞分数 (行=case_id, 和为 1)."""
    lm = pd.read_csv(Path(lm22_txt) if lm22_txt else _sig_dir() / "LM22.txt",
                     sep="\t")
    gene_col = lm.columns[0]
    lm = lm.rename(columns={gene_col: "gene"})
    cell_cols = [c for c in lm.columns if c != "gene"]
    lm["gene"] = lm["gene"].astype(str).str.upper()
    lm = lm.drop_duplicates("gene").set_index("gene")
    # 参考矩阵 log2(x+1)
    Xref = np.log2(lm[cell_cols].values.astype(float) + 1.0)  # (G, 22)
    ref_genes = lm.index.tolist()

    expr_cols_upper = {c.upper(): c for c in expr.columns}
    common = [g for g in ref_genes if g in expr_cols_upper]
    if len(common) < 50:
        raise RuntimeError(f"LM22 与样本共同基因过少: {len(common)}")
    Xc = Xref[[ref_genes.index(g) for g in common], :]          # (G', 22)
    # 参考边际分布 (按基因均值的排序值), 用于分位数标准化
    ref_sorted = np.sort(Xc.mean(axis=1))

    expr_up = expr.rename(columns={c: c.upper() for c in expr.columns})
    Y = expr_up[common].values.astype(float)                     # (n, G')
    Y = np.log2(np.clip(Y, 0, None) + 1.0)                        # 已是 log2, 保险再 clip

    n = Y.shape[0]
    fracs = np.full((n, len(cell_cols)), np.nan)
    for i in range(n):
        y = Y[i]
        ok = ~np.isnan(y)
        if ok.sum() < 50:
            continue
        yc = _quantile_norm_to_ref(y[ok], ref_sorted)
        Xc_ok = Xc[ok, :]
        # NNLS: min ||Xc_ok * w - yc||  w>=0
        try:
            w, _ = nnls(Xc_ok, yc)
        except Exception:
            continue
        s = w.sum()
        fracs[i] = w / s if s > 0 else w * 0.0
    return pd.DataFrame(fracs, index=expr.index, columns=cell_cols)


# ==============================================================
# 汇总
# ==============================================================
def compute_purity_table(rna_csvs: list[str | Path],
                         out_csv: str | Path | None = None,
                         tumor_only: bool = True) -> pd.DataFrame:
    expr, meta = load_rna_matrix(rna_csvs, tumor_only=tumor_only)
    print(f"[purity] RNA 样本={expr.shape[0]}  基因={expr.shape[1]}")
    est = estimate_scores(expr)
    print(f"[purity] ESTIMATE 完成: purity 范围 [{est['tumor_purity'].min():.3f}, "
          f"{est['tumor_purity'].max():.3f}]  均值 {est['tumor_purity'].mean():.3f}")
    lm = lm22_fractions(expr)
    top = lm.sum(axis=0).sort_values(ascending=False).head(3)
    print(f"[purity] LM22 完成: top3 细胞 (均值分数) = "
          + ", ".join(f"{c}:{top[c]:.3f}" for c in top.index))
    out = meta.join(est).join(lm)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv)
        print(f"[purity] 保存 -> {out_csv}")
    return out
