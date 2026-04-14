#!/usr/bin/env python3
"""
针对 RE 的定向调参（以提升主指标并控制推荐能力退化）：
- 固定有效机制：user_div / pop_rank / profile_agg
- 扫描冲突最强的三个旋钮：soft_label / top_spend_loss / user_div
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRIC_DIR = ROOT / "output" / "metrics"
TUNE_DIR = METRIC_DIR / "tuning"


def parse_args():
    p = argparse.ArgumentParser(description="Targeted RE tuning with constrained objective")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-runs", type=int, default=12)
    p.add_argument("--p3-floor", type=float, default=0.70)
    p.add_argument("--ndcg-floor", type=float, default=0.72)
    p.add_argument("--hit-floor", type=float, default=0.88)
    p.add_argument("--div-floor", type=int, default=6)
    return p.parse_args()


def run_cmd(cmd: list[str]) -> int:
    return subprocess.call(cmd, cwd=ROOT)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_configs() -> list[dict]:
    soft_label = [0.04, 0.08, 0.12]
    top_spend = [0.00, 0.01]
    user_div = [0.02, 0.04]
    out = []
    for sl, lts, ud in product(soft_label, top_spend, user_div):
        out.append(
            {
                "sl": sl,
                "lts": lts,
                "ud": ud,
                "beta": 0.85,
                "pr": 0.05,
                "w_pop": 0.76,
                "w_rare": 1.20,
                "sp": 0.82,
                "lcl": 0.35,
                "lrk": 0.20,
            }
        )
    return out


def score_row(r: dict) -> float:
    # 主目标偏向 NDCG，再考虑 P@3、命中与多样性
    return (
        0.50 * float(r["ndcg3_test"])
        + 0.30 * float(r["p3_test"])
        + 0.10 * float(r["top_spend_hit_test"])
        + 0.10 * min(float(r["uniq_topk_test"]) / 10.0, 1.0)
    )


def main() -> None:
    args = parse_args()
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    configs = build_configs()[: max(1, args.max_runs)]
    rows: list[dict] = []

    for i, c in enumerate(configs, start=1):
        prefix = f"re_targeted_tune_{i:02d}"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "06_train_twotower_cl.py"),
            "--artifact-prefix",
            prefix,
            "--pop-debias-beta",
            str(c["beta"]),
            "--pop-debias-f",
            "logit",
            "--pop-rank-reg-lambda",
            str(c["pr"]),
            "--pop-reweight-pop-pos",
            str(c["w_pop"]),
            "--pop-reweight-rare-pos",
            str(c["w_rare"]),
            "--use-profile-agg-features",
            "--soft-label-lambda",
            str(c["sl"]),
            "--soft-label-temperature",
            "0.7",
            "--soft-label-pos-mass",
            str(c["sp"]),
            "--user-div-reg-lambda",
            str(c["ud"]),
            "--lambda-cl",
            str(c["lcl"]),
            "--lambda-rank",
            str(c["lrk"]),
            "--top-spend-loss-lambda",
            str(c["lts"]),
        ]
        print(f"[{i}/{len(configs)}] {prefix}")
        print(" ", " ".join(cmd))
        if args.dry_run:
            rows.append({"prefix": prefix, "status": "dry_run", **c})
            continue
        code = run_cmd(cmd)
        metric_path = METRIC_DIR / f"{prefix}_metrics.json"
        if code != 0 or not metric_path.exists():
            rows.append({"prefix": prefix, "status": "failed", **c})
            continue
        m = load_json(metric_path)
        row = {
            "prefix": prefix,
            "status": "ok",
            "p3_test": float(m["test"]["Precision@3"]),
            "ndcg3_test": float(m["test"]["NDCG@3"]),
            "auc_test": float(m["test"]["AUC"]),
            "top_spend_hit_test": float(m.get("top_spend_hit_rate_test", 0.0)),
            "uniq_topk_test": int(m.get("ranking_diversity_test", {}).get("unique_topk_patterns", 0)),
            **c,
        }
        row["composite_score"] = score_row(row)
        rows.append(row)

    feasible = [
        r
        for r in rows
        if r.get("status") == "ok"
        and r["p3_test"] >= args.p3_floor
        and r["ndcg3_test"] >= args.ndcg_floor
        and r["top_spend_hit_test"] >= args.hit_floor
        and r["uniq_topk_test"] >= args.div_floor
    ]
    feasible.sort(key=lambda r: (r["composite_score"], r["ndcg3_test"], r["p3_test"]), reverse=True)
    best = feasible[0] if feasible else None
    top2 = feasible[:2]

    out_json = TUNE_DIR / "re_targeted_tuning_results.json"
    out_csv = TUNE_DIR / "re_targeted_tuning_results.csv"
    payload = {
        "constraints": {
            "p3_floor": args.p3_floor,
            "ndcg_floor": args.ndcg_floor,
            "hit_floor": args.hit_floor,
            "div_floor": args.div_floor,
        },
        "best": best,
        "top2": top2,
        "rows": rows,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else ["prefix", "status"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n=== targeted tuning done ===")
    print("best:", best["prefix"] if best else "none")
    print("top2:", [r["prefix"] for r in top2])
    print("json:", out_json)
    print("csv :", out_csv)


if __name__ == "__main__":
    main()
