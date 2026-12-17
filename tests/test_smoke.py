# -*- coding: utf-8 -*-
"""Smoke tests — verify the reorganized package keeps original functionality.

Run:  pytest  (from project root; package installed via `pip install -e .`)
"""
import pytest
from pathlib import Path

import spatial_niche_proteome as pkg
import spatial_niche_proteome.config as config
from spatial_niche_proteome.downstream.purity import standardize_case_id
from spatial_niche_proteome.downstream.omics import (
    load_cptac_omics, unify_patient_ids, load_morphology_features,
    build_morphology_matrix, run_modality)


def test_package_version():
    assert pkg.__version__ == "0.1.0"


def test_config_paths_resolve_to_project_root():
    # config.py moved 2 levels deeper; ROOT must still be the project root
    root = Path(config.ROOT)
    assert (root / "pyproject.toml").exists(), f"ROOT wrong: {root}"
    assert config.DATA_RAW.exists()
    assert (config.DATA_RAW / "CPTAC" / "omics").exists(), "authoritative NSCLC omics missing"


def test_standardize_case_id():
    # 去 .N (癌旁) 后缀 / 去空白 / 大写; C3L-/C3N- 保留
    assert standardize_case_id("C3L-00123.N") == "C3L-00123"
    assert standardize_case_id("  c3n-00456 ") == "C3N-00456"
    assert standardize_case_id("11LU013") == "11LU013"


def test_load_cptac_omics_nsclc_shape():
    """权威好数据: NSCLC proteomics 加载 + ID 归一化后应有 case_id 列."""
    omics = load_cptac_omics(modalities=["proteomics"], cohort="ALL")
    omics = unify_patient_ids(omics)
    df = omics["proteomics"]
    assert len(df) >= 100, f"NSCLC proteomics cases too few: {len(df)}"
    assert "case_id" in df.columns
    assert (df.columns != "case_id").sum() > 1000, "protein targets missing"


def test_downstream_one_target_runs(tmp_path):
    """单靶端到端 (subprocess): 迁移后 CLI 仍能跑通完整 pipeline 并落盘结果."""
    import sys, subprocess
    import numpy as np, pandas as pd
    feat = config.ROOT / "results_vitl14_jbi" / "all_features_omics_aligned_frozen.csv"
    if not feat.exists():
        pytest.skip("frozen feature matrix not present locally")

    out_dir = tmp_path / "omics_out"
    cmd = [sys.executable, "-u", "-m", "spatial_niche_proteome.downstream.omics",
           "--features", str(feat), "--cohort", "ALL",
           "--modalities", "proteomics", "--targets-top-k", "1",
           "--seeds", "1", "--no-permutation", "--no-cov",
           "--out-dir", str(out_dir)]
    r = subprocess.run(cmd, cwd=str(config.ROOT), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"downstream failed:\n{r.stderr[-1500:]}"

    df = pd.read_csv(out_dir / "ALL_proteomics_results.csv", encoding="latin-1")
    assert len(df) == 1
    for col in ["target", "n_valid", "pearson", "permutation_p"]:
        assert col in df.columns, f"missing column {col}"
    r_val = float(pd.to_numeric(df["pearson"], errors="coerce").iloc[0])
    assert np.isfinite(r_val)
