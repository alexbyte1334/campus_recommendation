#!/usr/bin/env python3
"""
将项目整理为“严格论文路”：
- 固化主模型口径：twotower_cl_re（当前应来自 re_aucacc_tune_05）
- 归档冗余中间实验文件到 output/archive，不做删除
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "output" / "archive" / "paper_track_cleanup"


def mv_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Archive non-canonical artifacts for paper track")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    patterns = {
        ROOT / "output" / "metrics": [
            "twotower_cl_re_tune_*_metrics.json",
            "re_targeted_tune_*_metrics.json",
            "re_aucacc_tune_*_metrics.json",
            "re_aucacc_refine_*_metrics.json",
            "twotower_cl_re_s*_metrics.json",
            "twotower_cl_s*_metrics.json",
        ],
        ROOT / "output" / "predictions": [
            "twotower_cl_re_tune_*_val_predictions.csv",
            "twotower_cl_re_tune_*_test_predictions.csv",
            "re_targeted_tune_*_val_predictions.csv",
            "re_targeted_tune_*_test_predictions.csv",
            "re_aucacc_tune_*_val_predictions.csv",
            "re_aucacc_tune_*_test_predictions.csv",
            "re_aucacc_refine_*_val_predictions.csv",
            "re_aucacc_refine_*_test_predictions.csv",
            "twotower_cl_re_s*_val_predictions.csv",
            "twotower_cl_re_s*_test_predictions.csv",
            "twotower_cl_s*_val_predictions.csv",
            "twotower_cl_s*_test_predictions.csv",
        ],
        ROOT / "models": [
            "twotower_cl_re_tune_*.pt",
            "twotower_cl_re_tune_*_preprocess.pkl",
            "re_targeted_tune_*.pt",
            "re_targeted_tune_*_preprocess.pkl",
            "re_aucacc_tune_*.pt",
            "re_aucacc_tune_*_preprocess.pkl",
            "re_aucacc_refine_*.pt",
            "re_aucacc_refine_*_preprocess.pkl",
            "twotower_cl_re_s*.pt",
            "twotower_cl_re_s*_preprocess.pkl",
            "twotower_cl_s*.pt",
            "twotower_cl_s*_preprocess.pkl",
        ],
        ROOT / "output" / "metrics" / "tuning": [
            "twotower_cl_re_tuning_results.json",
            "twotower_cl_re_tuning_results.csv",
            "re_targeted_tuning_results.json",
            "re_targeted_tuning_results.csv",
        ],
    }

    moved = 0
    for base, globs in patterns.items():
        for g in globs:
            for src in sorted(base.glob(g)):
                dst = ARCHIVE / src.relative_to(ROOT)
                if args.dry_run:
                    print("[dry-run]", src, "->", dst)
                else:
                    if mv_if_exists(src, dst):
                        moved += 1
                        print("moved", src.relative_to(ROOT), "->", dst.relative_to(ROOT))

    if args.dry_run:
        print("dry-run done.")
    else:
        print("archive done. moved files:", moved)
        print("archive root:", ARCHIVE)


if __name__ == "__main__":
    main()
