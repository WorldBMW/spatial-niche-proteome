# -*- coding: utf-8 -*-
"""Reproducibility regression test — 重构/改动后必须能复现权威基准的逐靶数据.

默认 skip (跑约 3min, 依赖外部特征矩阵). 运行:
    RUN_REPRO=1 pytest tests/test_reproducibility.py
判据: n_valid 逐靶全等; pearson 与权威基准 corr>0.999.
"""
import os, sys, subprocess, tempfile
from pathlib import Path
import pytest

import spatial_niche_proteome.config as config

ROOT = Path(config.ROOT)
PY = sys.executable
FEAT = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned_frozen.csv"
BASE = ROOT / "results_vitl14_jbi_r5_master" / "frozen_q" / "frozen_nocov_frozen_q.csv"

RUN = os.environ.get("RUN_REPRO") == "1"


@pytest.mark.skipif(not RUN, reason="slow reproducibility test; set RUN_REPRO=1 to run")
def test_refactor_reproduces_authoritative_baseline():
    import pandas as pd, numpy as np
    assert FEAT.exists(), "frozen feature matrix missing"
    assert BASE.exists(), "authoritative baseline missing"

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"; out.mkdir()
        cmd = [PY, "-u", "-m", "spatial_niche_proteome.downstream.omics",
               "--features", str(FEAT), "--cohort", "ALL",
               "--modalities", "proteomics", "--targets-top-k", "60",
               "--seeds", "3", "--no-permutation", "--no-cov",
               "--out-dir", str(out)]
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-1500:]
        new = pd.read_csv(out / "ALL_proteomics_results.csv", encoding="latin-1")

    base = pd.read_csv(BASE, encoding="latin-1")
    for col in ["n_valid", "pearson"]:
        base[col] = pd.to_numeric(base[col], errors="coerce")
        new[col] = pd.to_numeric(new[col], errors="coerce")
    m = new.merge(base[["target", "n_valid", "pearson"]], on="target", suffixes=("_new", "_base"))
    assert len(m) == 60, f"matched {len(m)}/60 targets"
    # n_valid 必须全等 (数据加载/交集逻辑正确)
    assert (m["n_valid_new"].round(6) == m["n_valid_base"].round(6)).all(), "n_valid mismatch"
    # pearson 必须高度一致 (计算逻辑未变)
    corr = m["pearson_new"].corr(m["pearson_base"])
    assert corr > 0.999, f"pearson corr={corr} (expected >0.999)"
