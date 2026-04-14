#!/usr/bin/env python3
"""
多随机种子稳健性评估入口：
- 每个 seed 重新切分用户
- 训练并评估 twotower_cl / twotower_cl_re
- 汇总均值与标准差
"""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "output" / "metrics"


def parse_args():
    p = argparse.ArgumentParser(description="Run multi-seed robustness evaluation")
    p.add_argument("--seeds", default="42,52,62,72,82")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def call(cmd):
    return subprocess.call(cmd, cwd=ROOT)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for seed in seeds:
        print("=== seed", seed, "===")
        cmds = [
            [sys.executable, str(ROOT / "scripts" / "03_split_dataset.py"), "--seed", str(seed), "--stratify-col", "major"],
            [sys.executable, str(ROOT / "scripts" / "06_train_twotower_cl.py"), "--artifact-prefix", f"twotower_cl_s{seed}", "--pop-debias-beta", "0"],
            [sys.executable, str(ROOT / "scripts" / "06_train_twotower_cl.py"), "--artifact-prefix", f"twotower_cl_re_s{seed}",
             "--pop-debias-beta", "0.85", "--pop-debias-f", "logit", "--pop-rank-reg-lambda", "0.05",
             "--pop-reweight-pop-pos", "0.76", "--pop-reweight-rare-pos", "1.20", "--use-profile-agg-features",
             "--soft-label-lambda", "0.16", "--soft-label-temperature", "0.70", "--soft-label-pos-mass", "0.82",
             "--user-div-reg-lambda", "0.04", "--top-spend-loss-lambda", "0.02"],
        ]
        status = "ok"
        if not args.dry_run:
            for c in cmds:
                if call(c) != 0:
                    status = "failed"
                    break
        if args.dry_run or status != "ok":
            rows.append({"seed": seed, "status": "dry_run" if args.dry_run else "failed"})
            continue
        m_cl = load_json(METRIC_DIR / f"twotower_cl_s{seed}_metrics.json")
        m_re = load_json(METRIC_DIR / f"twotower_cl_re_s{seed}_metrics.json")
        rows.append({
            "seed": seed,
            "status": "ok",
            "p3_cl": float(m_cl["test"]["Precision@3"]),
            "p3_cl_re": float(m_re["test"]["Precision@3"]),
            "ndcg_cl": float(m_cl["test"]["NDCG@3"]),
            "ndcg_cl_re": float(m_re["test"]["NDCG@3"]),
            "delta_p3": float(m_re["test"]["Precision@3"] - m_cl["test"]["Precision@3"]),
            "delta_ndcg": float(m_re["test"]["NDCG@3"] - m_cl["test"]["NDCG@3"]),
        })

    ok = [r for r in rows if r.get("status") == "ok"]
    summary = {}
    for k in ("delta_p3", "delta_ndcg"):
        vals = np.array([r[k] for r in ok], dtype=float) if ok else np.array([], dtype=float)
        summary[k] = {"mean": float(np.mean(vals)) if len(vals) else None, "std": float(np.std(vals)) if len(vals) else None}

    out_json = METRIC_DIR / "multiseed_robustness.json"
    out_csv = METRIC_DIR / "multiseed_robustness.csv"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "summary": summary}, f, ensure_ascii=False, indent=2)
    fields = sorted({k for r in rows for k in r.keys()}) if rows else ["seed", "status"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("saved:", out_json)
    print("saved:", out_csv)
    print("summary:", summary)


if __name__ == "__main__":
    main()
