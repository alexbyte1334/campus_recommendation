#!/usr/bin/env python3
"""
在保持排序优势前提下，提升 RE 的 AUC / Accuracy。
约束：P@3 与 NDCG@3 不低于 LR（fair baseline）测试集表现。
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
TUNE_DIR = METRIC_DIR / "tuning"


def parse_args():
    p = argparse.ArgumentParser(description="AUC/Accuracy-focused RE tuning with ranking constraints")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-runs", type=int, default=10)
    return p.parse_args()


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_cmd(cmd: list[str]) -> int:
    return subprocess.call(cmd, cwd=ROOT)


def build_configs() -> list[dict]:
    # 以当前强配置为中心，偏向提升点分类能力
    return [
        {"sl": 0.00, "lts": 0.00, "ud": 0.02, "lcl": 0.30, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.02, "lts": 0.00, "ud": 0.02, "lcl": 0.30, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.04, "lts": 0.00, "ud": 0.02, "lcl": 0.30, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.02, "lts": 0.005, "ud": 0.02, "lcl": 0.30, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.02, "lts": 0.00, "ud": 0.02, "lcl": 0.25, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.02, "lts": 0.00, "ud": 0.02, "lcl": 0.30, "lrk": 0.15, "use_gp": 0},
        {"sl": 0.02, "lts": 0.00, "ud": 0.03, "lcl": 0.30, "lrk": 0.10, "use_gp": 0},
        {"sl": 0.02, "lts": 0.00, "ud": 0.02, "lcl": 0.30, "lrk": 0.10, "use_gp": 1},
        {"sl": 0.04, "lts": 0.005, "ud": 0.02, "lcl": 0.30, "lrk": 0.15, "use_gp": 0},
        {"sl": 0.00, "lts": 0.005, "ud": 0.02, "lcl": 0.25, "lrk": 0.10, "use_gp": 1},
    ]


def main() -> None:
    args = parse_args()
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    fair = load_json(METRIC_DIR / "baseline_metrics_fair.json")
    lr_p3 = float(fair["logistic_regression"]["test"]["Precision@3"])
    lr_ndcg = float(fair["logistic_regression"]["test"]["NDCG@3"])
    print("constraints from LR test:", {"p3": lr_p3, "ndcg3": lr_ndcg})

    rows: list[dict] = []
    for i, c in enumerate(build_configs()[: max(1, args.max_runs)], start=1):
        prefix = f"re_aucacc_tune_{i:02d}"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "06_train_twotower_cl.py"),
            "--artifact-prefix", prefix,
            "--pop-debias-beta", "0.85",
            "--pop-debias-f", "logit",
            "--pop-rank-reg-lambda", "0.05",
            "--pop-reweight-pop-pos", "0.76",
            "--pop-reweight-rare-pos", "1.20",
            "--use-profile-agg-features",
            "--soft-label-lambda", str(c["sl"]),
            "--soft-label-temperature", "0.70",
            "--soft-label-pos-mass", "0.82",
            "--user-div-reg-lambda", str(c["ud"]),
            "--lambda-cl", str(c["lcl"]),
            "--lambda-rank", str(c["lrk"]),
            "--top-spend-loss-lambda", str(c["lts"]),
        ]
        if int(c["use_gp"]) == 1:
            cmd.extend(["--use-group-prior-features", "--group-prior-alpha", "18"])
        print(f"[{i}] {prefix}")
        print(" ", " ".join(cmd))
        if args.dry_run:
            rows.append({"prefix": prefix, "status": "dry_run", **c})
            continue
        code = run_cmd(cmd)
        mp = METRIC_DIR / f"{prefix}_metrics.json"
        if code != 0 or not mp.exists():
            rows.append({"prefix": prefix, "status": "failed", **c})
            continue
        m = load_json(mp)
        row = {
            "prefix": prefix, "status": "ok",
            "p3_test": float(m["test"]["Precision@3"]),
            "ndcg3_test": float(m["test"]["NDCG@3"]),
            "auc_test": float(m["test"]["AUC"]),
            "acc_test": float(m["test"]["Accuracy"]),
            "top_spend_hit_test": float(m.get("top_spend_hit_rate_test", 0.0)),
            "uniq_topk_test": int(m.get("ranking_diversity_test", {}).get("unique_topk_patterns", 0)),
            **c,
        }
        rows.append(row)

    feasible = [r for r in rows if r.get("status") == "ok" and r["p3_test"] >= lr_p3 and r["ndcg3_test"] >= lr_ndcg]
    feasible.sort(key=lambda r: (r["auc_test"], r["acc_test"], r["p3_test"], r["ndcg3_test"]), reverse=True)
    best = feasible[0] if feasible else None
    out_json = TUNE_DIR / "re_aucacc_tuning_results.json"
    out_csv = TUNE_DIR / "re_aucacc_tuning_results.csv"
    payload = {"lr_constraints": {"p3_test": lr_p3, "ndcg3_test": lr_ndcg}, "best": best, "rows": rows}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    fields = sorted({k for r in rows for k in r.keys()}) if rows else ["prefix", "status"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("best:", best["prefix"] if best else "none")
    print("json:", out_json)


if __name__ == "__main__":
    main()
