#!/usr/bin/env python3
"""
项目统一性与冗余检查：
- 文档口径是否引用公平基线与显著性结果
- 是否存在旧/重复配置文件与重复模型产物
- 输出可执行的精简建议，不做破坏性删除
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main() -> None:
    report = []
    readme = read_text(ROOT / "README.md")
    summary = read_text(ROOT / "项目总结.md")

    checks = {
        "readme_mentions_fair_baseline": "baseline_metrics_fair.json" in readme,
        "summary_mentions_significance": (
            "significance_re_vs_popular.json" in summary
            or "significance_re_vs_inverted.json" in summary
            or "significance_cl_vs_clre.json" in summary
        ),
        "summary_mentions_multiseed": "multiseed_robustness.json" in summary,
        "summary_has_duplicate_title": summary.count("# 项目总结") == 1,
    }
    for k, v in checks.items():
        report.append({"check": k, "pass": bool(v)})

    metrics_dir = ROOT / "output" / "metrics"
    legacy = sorted([p.name for p in metrics_dir.glob("twotower_cl_re_tune_*_metrics.json")])
    targeted = sorted([p.name for p in metrics_dir.glob("re_targeted_tune_*_metrics.json")])
    report.append({"check": "legacy_tune_metric_files", "count": len(legacy)})
    report.append({"check": "targeted_tune_metric_files", "count": len(targeted)})

    advice = [
        "将论文主文固定为 fair baseline + significance + multiseed + controlled ablation。",
        "将旧 twotower_cl_re_tune_* 结果降级到附录，主文使用 re_targeted_tune_*。",
        "训练结束后仅保留 top2 checkpoint，其他中间模型归档到 backup/ 或附录说明。",
        "统一通过 scripts/07_export_metrics_summary.py 生成主对比表，避免手写表格漂移。",
    ]

    out = {"checks": report, "advice": advice}
    out_path = ROOT / "output" / "metrics" / "project_consistency_report.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out_path)
    for row in report:
        print(row)


if __name__ == "__main__":
    main()
