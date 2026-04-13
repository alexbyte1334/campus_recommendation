#!/usr/bin/env python3
"""
Two-Tower + CL + RE 专用入口（线上唯一新模型）：

A. 不使用 *_ratio，启用画像/分档聚合特征；
B. 用户向量去坍塌正则；
C. 软标签监督；
D. 训练期显式去热门（logit 校正 + 热门正则 + 重加权）并调到稳定区间。

基线（无 RE）：`06_train_twotower_cl.py --artifact-prefix twotower_cl --pop-debias-beta 0`。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "06_train_twotower_cl.py"),
        "--artifact-prefix",
        "twotower_cl_re",
        "--pop-debias-beta",
        "0.85",
        "--pop-debias-f",
        "logit",
        "--pop-rank-reg-lambda",
        "0.05",
        "--pop-reweight-pop-pos",
        "0.76",
        "--pop-reweight-rare-pos",
        "1.20",
        "--use-profile-agg-features",
        "--soft-label-lambda",
        "0.16",
        "--soft-label-temperature",
        "0.70",
        "--soft-label-pos-mass",
        "0.82",
        "--user-div-reg-lambda",
        "0.04",
        "--top-spend-loss-lambda",
        "0.02",
    ]
    cmd.extend(sys.argv[1:])
    raise SystemExit(subprocess.call(cmd, cwd=ROOT))


if __name__ == "__main__":
    main()
