#!/usr/bin/env python3
"""
严格单变量消融：在固定主配置上逐项关闭一个机制。
"""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "output" / "metrics"


def parse_args():
    p = argparse.ArgumentParser(description="Controlled ablation runs for CL+RE")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_cmd(cmd):
    return subprocess.call(cmd, cwd=ROOT)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    args = parse_args()
    base = [
        "--pop-debias-beta", "0.85",
        "--pop-debias-f", "logit",
        "--pop-rank-reg-lambda", "0.05",
        "--pop-reweight-pop-pos", "0.76",
        "--pop-reweight-rare-pos", "1.20",
        "--use-profile-agg-features",
        "--soft-label-lambda", "0.16",
        "--soft-label-temperature", "0.70",
        "--soft-label-pos-mass", "0.82",
        "--user-div-reg-lambda", "0.04",
        "--top-spend-loss-lambda", "0.02",
    ]
    runs = [
        ("ablation_base", []),
        ("ablation_no_soft_label", ["--soft-label-lambda", "0.0"]),
        ("ablation_no_user_div", ["--user-div-reg-lambda", "0.0"]),
        ("ablation_no_pop_rank", ["--pop-rank-reg-lambda", "0.0"]),
        ("ablation_no_top_spend", ["--top-spend-loss-lambda", "0.0"]),
    ]

    rows = []
    for prefix, override in runs:
        cmd = [sys.executable, str(ROOT / "scripts" / "06_train_twotower_cl.py"), "--artifact-prefix", prefix] + base + override
        print("run:", prefix)
        print(" ", " ".join(cmd))
        if args.dry_run:
            rows.append({"prefix": prefix, "status": "dry_run"})
            continue
        code = run_cmd(cmd)
        metric_path = METRIC_DIR / f"{prefix}_metrics.json"
        if code != 0 or not metric_path.exists():
            rows.append({"prefix": prefix, "status": "failed"})
            continue
        m = load_json(metric_path)
        rows.append({
            "prefix": prefix,
            "status": "ok",
            "p3_test": float(m["test"]["Precision@3"]),
            "ndcg3_test": float(m["test"]["NDCG@3"]),
            "auc_test": float(m["test"]["AUC"]),
            "top_spend_hit_test": float(m.get("top_spend_hit_rate_test", 0.0)),
            "uniq_topk_test": int(m.get("ranking_diversity_test", {}).get("unique_topk_patterns", 0)),
        })

    out_json = METRIC_DIR / "ablation_controlled_results.json"
    out_csv = METRIC_DIR / "ablation_controlled_results.csv"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, ensure_ascii=False, indent=2)
    fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else ["prefix", "status"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print("saved:", out_json)
    print("saved:", out_csv)


if __name__ == "__main__":
    main()
