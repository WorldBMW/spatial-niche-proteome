# -*- coding: utf-8 -*-
"""snptest — unified CLI for the spatial-niche-proteome five-axis protocol.

Subcommands invoke the pipeline modules via `python -m spatial_niche_proteome.*`
so the package layout (src-layout, functional subpackages) is used consistently.
All commands run from the project root (two levels up from this file) so
relative data paths resolve correctly.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

__version__ = "0.1.0"

# cli.py lives at src/spatial_niche_proteome/cli.py -> project root is 3 levels up
ROOT = Path(__file__).resolve().parents[2]

# script-name -> module dotted path (for `python -m ...`)
MODULES = {
    "downstream_omics": "spatial_niche_proteome.downstream.omics",
    "downstream_tcga":  "spatial_niche_proteome.downstream.tcga",
    "run_cptac":        "spatial_niche_proteome.data.run_cptac",
    "summary":          "spatial_niche_proteome.downstream.summary",
}


def _run(module_dot: str, argv: list[str]) -> int:
    cmd = [sys.executable, "-u", "-m", module_dot, *argv]
    print(f"[snptest] cd {ROOT}")
    print(f"[snptest] {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def cmd_run_omics(args):
    return _run(MODULES["downstream_omics"],
                _pass(args, ["features","cohort","modalities","targets_top_k","seeds",
                             "out_dir","no_cov","adjust_subtype","shuffle_trans","no_permutation"]))

def cmd_run_tcga(args):
    return _run(MODULES["downstream_tcga"], sys.argv[3:])

def cmd_build_features(args):
    return _run(MODULES["run_cptac"], sys.argv[3:])

def cmd_summarize(args):
    return _run(MODULES["summary"], sys.argv[3:])

def cmd_demo(args):
    """Minimal CPU demo: 5 targets, shipped 203-case feature matrix, no GPU."""
    feat = ROOT / "results_vitl14_jbi" / "all_features_omics_aligned_frozen.csv"
    if not feat.exists():
        print(f"[snptest][demo] feature matrix not found: {feat}")
        print("  (expected to ship with the repository)")
        return 2
    out = ROOT / "demo_out"
    argv = ["--features", str(feat), "--cohort", "ALL",
            "--modalities", "proteomics", "--targets-top-k", "5",
            "--seeds", "1", "--no-permutation", "--no-cov",
            "--out-dir", str(out)]
    rc = _run(MODULES["downstream_omics"], argv)
    if rc == 0:
        import pandas as pd
        f = out / "ALL_all_modalities_summary.csv"
        if f.exists():
            df = pd.read_csv(f)
            print(f"\n[snptest][demo] DONE -> {out}")
            print(f"  targets tested = {len(df)}")
            if "q_value" in df.columns:
                df["q_value"] = pd.to_numeric(df["q_value"], errors="coerce")
                print(f"  BH q<0.05 hits = {int((df['q_value']<0.05).sum())}  (demo: 5 targets, expect ~0)")
    return rc


def _pass(args, keys):
    out = []
    for k in keys:
        v = getattr(args, k, None)
        if v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out.append(flag)
        else:
            out += [flag, str(v)]
    return out


def build_parser():
    p = argparse.ArgumentParser(prog="snptest", description="Five-axis spatial-niche-proteome protocol CLI")
    p.add_argument("--version", action="version", version=f"snptest {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    po = sub.add_parser("run-omics", help="downstream morphology->omics association (CPTAC)")
    po.add_argument("--features", required=True)
    po.add_argument("--cohort", default="ALL")
    po.add_argument("--modalities", default="proteomics")
    po.add_argument("--targets-top-k", type=int, default=2000)
    po.add_argument("--seeds", type=int, default=3)
    po.add_argument("--out-dir", default="results/omics")
    po.add_argument("--no-cov", action="store_true")
    po.add_argument("--adjust-subtype", action="store_true")
    po.add_argument("--shuffle-trans", action="store_true")
    po.add_argument("--no-permutation", action="store_true")
    po.set_defaults(func=cmd_run_omics)

    pt = sub.add_parser("run-tcga", help="downstream TCGA RNA association")
    pt.set_defaults(func=cmd_run_tcga)

    pb = sub.add_parser("build-features", help="embed WSI patches + align to omics (GPU)")
    pb.set_defaults(func=cmd_build_features)

    ps = sub.add_parser("summarize", help="aggregate result tables into hit summaries")
    ps.set_defaults(func=cmd_summarize)

    pd = sub.add_parser("demo", help="minimal CPU reproduction (5 targets, shipped features)")
    pd.set_defaults(func=cmd_demo)

    pv = sub.add_parser("version", help="print version")
    pv.set_defaults(func=lambda a: (print(f"snptest {__version__}"), 0)[1])
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
