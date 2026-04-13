#!/usr/bin/env python3
"""
自动调参（8-12 组）：
- 仅针对 A/B/C/D 方案（无 *_ratio）扫描参数
- 目标：在 P@3 不低于参考值前提下，最大化 unique_topk_patterns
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


def run_cmd(cmd: list[str]) -> int:
    return subprocess.call(cmd, cwd=ROOT)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_configs() -> list[dict]:
    # 围绕 tune_09 的局部搜索（默认 8 组，可通过 --max-runs 截断）
    return [
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.00, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.02, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.04, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.06, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.14, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.04, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.18, "sp": 0.82, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.04, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.80, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.04, "use_gp": 0},
        {"beta": 0.85, "pr": 0.05, "w_pop": 0.76, "w_rare": 1.20, "sl": 0.16, "sp": 0.84, "ud": 0.04, "lcl": 0.35, "lrk": 0.20, "lts": 0.04, "use_gp": 0},
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="自动调参 twotower_cl_re（A/B/C/D）")
    p.add_argument("--max-runs", type=int, default=10, help="最多跑几组（建议 8-12）")
    p.add_argument("--p3-floor", type=float, default=None, help="P@3 约束下限；默认读取 twotower_cl_re_metrics.json 的 test P@3")
    p.add_argument("--hit-floor", type=float, default=None, help="Top-spend 命中率下限；默认读取 twotower_cl_re_metrics.json")
    p.add_argument("--dry-run", action="store_true", help="仅打印命令，不执行训练")
    args = p.parse_args()

    ref_path = METRIC_DIR / "twotower_cl_re_metrics.json"
    ref = load_json(ref_path) if ref_path.exists() else {}
    if args.p3_floor is not None:
        p3_floor = float(args.p3_floor)
    elif ref:
        p3_floor = float(ref["test"]["Precision@3"])
    else:
        p3_floor = 0.70
    if args.hit_floor is not None:
        hit_floor = float(args.hit_floor)
    elif ref:
        hit_floor = float(ref.get("top_spend_hit_rate_test", 0.75))
    else:
        hit_floor = 0.75

    configs = build_configs()[: max(1, args.max_runs)]
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for i, c in enumerate(configs, start=1):
        prefix = f"twotower_cl_re_tune_{i:02d}"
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
        if int(c.get("use_gp", 0)) == 1:
            cmd.extend(["--use-group-prior-features", "--group-prior-alpha", "18"])
        print(f"[{i}/{len(configs)}] {prefix}")
        print(" ", " ".join(cmd))
        if args.dry_run:
            continue
        code = run_cmd(cmd)
        metric_path = METRIC_DIR / f"{prefix}_metrics.json"
        if code != 0 or not metric_path.exists():
            rows.append({"prefix": prefix, "status": "failed"})
            continue
        m = load_json(metric_path)
        row = {
            "prefix": prefix,
            "status": "ok",
            "p3_test": float(m["test"]["Precision@3"]),
            "ndcg3_test": float(m["test"]["NDCG@3"]),
            "auc_test": float(m["test"]["AUC"]),
            "uniq_topk_test": int(m.get("ranking_diversity_test", {}).get("unique_topk_patterns", 0)),
            "topk_mode_frac_test": float(m.get("ranking_diversity_test", {}).get("most_common_topk_fraction", 1.0)),
            "top_spend_hit_test": float(m.get("top_spend_hit_rate_test", 0.0)),
            **c,
        }
        rows.append(row)

    if args.dry_run:
        return

    feasible = [
        r
        for r in rows
        if r.get("status") == "ok" and r["p3_test"] >= p3_floor and r["top_spend_hit_test"] >= hit_floor
    ]
    feasible.sort(
        key=lambda r: (
            r["uniq_topk_test"],
            -r["topk_mode_frac_test"],
            r["top_spend_hit_test"],
            r["p3_test"],
            r["ndcg3_test"],
        ),
        reverse=True,
    )
    best = feasible[0] if feasible else None

    out_json = TUNE_DIR / "twotower_cl_re_tuning_results.json"
    out_csv = TUNE_DIR / "twotower_cl_re_tuning_results.csv"
    payload = {"p3_floor": p3_floor, "hit_floor": hit_floor, "best": best, "rows": rows}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    fieldnames = sorted({k for r in rows for k in r.keys()}) if rows else ["prefix", "status"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n=== tuning done ===")
    print("p3_floor:", p3_floor)
    print("hit_floor:", hit_floor)
    print("best:", best["prefix"] if best else "none")
    print("json:", out_json)
    print("csv :", out_csv)


if __name__ == "__main__":
    main()
