# -*- coding: utf-8 -*-
"""experiments/nsclc_rerun/nsclc_rerun_driver_parallel.py
NSCLC 主队列权威重跑 (P0): 并行跑 6 个配置, 跑完统一 freeze_q + A5 分解.
依赖包已安装 (pip install -e .), 通过 `python -m spatial_niche_proteome.downstream.omics` 调用.
"""
import subprocess, sys, time, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # experiments/nsclc_rerun/ -> project root
PY = sys.executable
FEAT_FROZEN = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned_frozen.csv"
FEAT_TRANS = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned.csv"
OUT = ROOT / "results_vitl14_jbi_r6_authoritative"
MOD = "spatial_niche_proteome.downstream.omics"

RUNS = [
    ("frozen_nocov",       FEAT_FROZEN, ["--no-cov"]),
    ("frozen_cov",         FEAT_FROZEN, []),
    ("frozen_covsub",      FEAT_FROZEN, ["--adjust-subtype"]),
    ("trans_nocov",        FEAT_TRANS,  ["--no-cov"]),
    ("frozen_cov_shuf",    FEAT_FROZEN, ["--shuffle-trans"]),
    ("frozen_covsub_shuf", FEAT_FROZEN, ["--adjust-subtype", "--shuffle-trans"]),
]
ENV_THREADS = 6

def build_cmd(feat, extra, outd):
    return [str(PY), "-u", "-m", MOD,
            "--features", str(feat), "--cohort", "ALL",
            "--modalities", "proteomics", "--targets-top-k", "2000",
            "--seeds", "3", "--no-permutation",
            "--out-dir", str(outd)] + extra

def make_env():
    e = os.environ.copy()
    for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        e[k] = str(ENV_THREADS)
    return e

def bh_fdr(p):
    import numpy as np
    p=np.asarray(p,float); ok=np.isfinite(p); q=np.full(p.shape,np.nan)
    pv=p[ok]; n=len(pv)
    if n==0: return q
    order=np.argsort(pv); ranked=pv[order]
    qv=np.minimum.accumulate((ranked*n/np.arange(1,n+1))[::-1])[::-1]
    q[ok]=qv[np.argsort(order)]; return q

def main():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    env = make_env()
    procs = {}
    for name, feat, extra in RUNS:
        outd = OUT / name; outd.mkdir(parents=True, exist_ok=True)
        if (outd / "DONE").exists():
            print(f"[skip] {name} already DONE", flush=True); continue
        logf = open(outd / "driver.log", "w", encoding="utf-8")
        cmd = build_cmd(feat, extra, outd)
        print(f"[launch] {name}", flush=True)
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
        procs[name] = (p, logf)
    print(f"\n>>> {len(procs)} runs parallel (each {ENV_THREADS} threads)", flush=True)
    t0 = time.time()
    while procs:
        time.sleep(30)
        for name,(p,logf) in list(procs.items()):
            if p.poll() is not None:
                logf.close(); dt=(time.time()-t0)/60; outd=OUT/name
                (outd/("DONE" if p.returncode==0 else "FAILED")).write_text(f"rc={p.returncode} {dt:.1f}min\n")
                print(f"[{'DONE' if p.returncode==0 else 'FAILED'}] {name} ({dt:.1f}min)", flush=True)
                del procs[name]
        if procs:
            print(f"  [{(time.time()-t0)/60:.0f}min] running: {list(procs.keys())}", flush=True)
    finalize()

def finalize():
    import pandas as pd, numpy as np, json
    FQ = OUT / "frozen_q"; FQ.mkdir(exist_ok=True)
    rows=[]
    for name, feat, extra in RUNS:
        fp = OUT / name / "ALL_proteomics_results.csv"
        if not fp.exists(): continue
        df = pd.read_csv(fp, encoding="latin-1")
        pp = pd.to_numeric(df.get("permutation_p"), errors="coerce").fillna(1.0).values
        df["q_frozen"]=bh_fdr(pp); r=pd.to_numeric(df.get("pearson"),errors="coerce"); sig=df["q_frozen"]<0.05
        df["sig_q05"]=sig; df["sig_r_ge_0.30"]=sig&(r.abs()>=0.30); df["sig_r_ge_0.25"]=sig&(r.abs()>=0.25)
        df.to_csv(FQ/f"{name}_frozen_q.csv", index=False)
        rows.append({"label":name,"n_targets":len(df),"sig_q05":int(sig.sum()),
                     "sig_|r|>=0.30":int(df["sig_r_ge_0.30"].sum()),"sig_|r|>=0.25":int(df["sig_r_ge_0.25"].sum())})
    pd.DataFrame(rows).to_csv(FQ/"ladder_summary.csv", index=False)
    print(pd.read_csv(FQ/"ladder_summary.csv").to_string(index=False))
    def hits(n):
        fp=FQ/f"{n}_frozen_q.csv"; 
        return set(pd.read_csv(fp).loc[lambda d:d["q_frozen"]<0.05,"target"]) if fp.exists() else set()
    cov_h,shuf_h=hits("frozen_cov"),hits("frozen_cov_shuf")
    comp,arr=cov_h&shuf_h,cov_h-shuf_h
    print(f"\nA5: cov={len(cov_h)} shuf={len(shuf_h)} composition={len(comp)} arrangement={len(arr)}")
    covsub_h=hits("frozen_covsub"); covsub_shuf_h=hits("frozen_covsub_shuf")
    print(f"SLPI in arrangement? {'SLPI' in arr}")
    (FQ/"a5_decomposition.json").write_text(json.dumps(
        {"cov_hits":len(cov_h),"cov_shuf_hits":len(shuf_h),"composition_driven":len(comp),
         "arrangement_candidates":len(arr),"arrangement_list":sorted(arr)[:50],
         "covsub_hits":len(covsub_h),"covsub_shuf_hits":len(covsub_shuf_h),
         "SLPI_in_arrangement":"SLPI" in arr}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f">>> ALL DONE -> {FQ}")

if __name__ == "__main__":
    main()
