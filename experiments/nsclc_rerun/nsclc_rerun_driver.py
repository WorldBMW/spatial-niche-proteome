# -*- coding: utf-8 -*-
"""experiments/nsclc_rerun/nsclc_rerun_driver.py (串行版, 归档)
并行版见 nsclc_rerun_driver_parallel.py (推荐, 服务器 128 核).
"""
import subprocess, sys, time, json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
FEAT_FROZEN = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned_frozen.csv"
FEAT_TRANS = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned.csv"
OUT = ROOT / "results_vitl14_jbi_r6_authoritative"
MOD = "spatial_niche_proteome.downstream.omics"

RUNS = [
    ("frozen_nocov", FEAT_FROZEN, ["--no-cov"]),
    ("frozen_cov", FEAT_FROZEN, []),
    ("frozen_covsub", FEAT_FROZEN, ["--adjust-subtype"]),
    ("trans_nocov", FEAT_TRANS, ["--no-cov"]),
    ("frozen_cov_shuf", FEAT_FROZEN, ["--shuffle-trans"]),
    ("frozen_covsub_shuf", FEAT_FROZEN, ["--adjust-subtype", "--shuffle-trans"]),
]

def run_one(name, feat, extra):
    outd = OUT / name; outd.mkdir(parents=True, exist_ok=True)
    if (outd/"DONE").exists(): print(f"[skip] {name}"); return 0
    cmd = [str(PY),"-u","-m",MOD,"--features",str(feat),"--cohort","ALL","--modalities","proteomics",
           "--targets-top-k","2000","--seeds","3","--no-permutation","--out-dir",str(outd)]+extra
    print(f"[{name}] START", flush=True); t0=time.time()
    with open(outd/"driver.log","w",encoding="utf-8") as log:
        r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=str(ROOT))
    dt=(time.time()-t0)/60; print(f"[{name}] exit={r.returncode} {dt:.1f}min",flush=True)
    (outd/("DONE" if r.returncode==0 else "FAILED")).write_text(f"{dt:.1f}min\n")
    return r.returncode

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name,feat,extra in RUNS: run_one(name,feat,extra)
    print(">>> all done; run finalize in parallel driver or freeze_q_values.py")

if __name__=="__main__":
    main()
