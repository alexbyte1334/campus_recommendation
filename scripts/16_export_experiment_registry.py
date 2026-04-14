#!/usr/bin/env python3
"""
导出正式实验台账（Markdown）：
- 主线结果
- 归档实验全清单
- 关键脚本与产物映射
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "output" / "metrics"
ARCHIVE = ROOT / "output" / "archive" / "paper_track_cleanup"
OUT_MD = ROOT / "实验台账.md"


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def read_json(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_files(base: Path, pattern: str) -> list[Path]:
    if not base.exists():
        return []
    return sorted(base.glob(pattern))


def write_table(lines: list[str], headers: list[str], rows: list[list[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")


def main() -> None:
    lines: list[str] = []
    lines.append("# 实验台账（正式记录）")
    lines.append("")
    lines.append("本文件为论文提交版实验台账，记录当前主线模型、所有关键训练流程、以及归档的历史实验。")
    lines.append("")

    final_re = read_json(METRICS / "twotower_cl_re_metrics.json")
    fair = read_json(METRICS / "baseline_metrics_fair.json")
    cmp_json = METRICS / "all_models_comparison.json"
    lines.append("## 1. 主线模型（严格论文路）")
    lines.append("")
    if final_re:
        test = final_re.get("test", {})
        lines.append(f"- 主模型前缀：`{final_re.get('artifact_prefix', 'twotower_cl_re')}`")
        lines.append("- 主模型文件：`models/twotower_cl_re.pt`、`models/twotower_cl_re_preprocess.pkl`")
        lines.append(
            f"- 主模型测试指标：`P@3={test.get('Precision@3'):.4f}`、`NDCG@3={test.get('NDCG@3'):.4f}`、"
            f"`AUC={test.get('AUC'):.4f}`、`Accuracy={test.get('Accuracy'):.4f}`"
        )
    lines.append(f"- 主对比表：`{rel(cmp_json)}`")
    lines.append("")

    lines.append("## 2. 关键实验与结果文件映射")
    lines.append("")
    rows = [
        ["公平基线", "`scripts/04_train_baseline_fair.py`", "`output/metrics/baseline_metrics_fair.json`"],
        ["模型汇总", "`scripts/07_export_metrics_summary.py`", "`output/metrics/all_models_comparison.json`"],
        ["受控消融", "`scripts/12_run_controlled_ablation.py`", "`output/metrics/ablation_controlled_results.json`"],
        ["多种子稳健性", "`scripts/12_run_multiseed_eval.py`", "`output/metrics/multiseed_robustness.json`"],
        ["显著性（RE vs Popular）", "`scripts/12_significance_bootstrap.py`", "`output/metrics/significance_re_vs_popular.json`"],
        ["显著性（RE vs Inverted）", "`scripts/12_significance_bootstrap.py`", "`output/metrics/significance_re_vs_inverted.json`"],
        ["AUC/Acc 定向调参", "`scripts/14_tune_re_auc_acc.py`", "`output/metrics/tuning/re_aucacc_tuning_results.json`"],
        ["图表生成", "`scripts/11_generate_figures.py`", "`output/visualizations/generation_report.md`"],
        ["一致性检查", "`scripts/13_project_consistency_check.py`", "`output/metrics/project_consistency_report.json`"],
        ["归档整理", "`scripts/15_finalize_paper_track.py`", "`output/archive/paper_track_cleanup/`"],
    ]
    write_table(lines, ["实验模块", "执行脚本", "主要产物"], rows)
    lines.append("")

    lines.append("## 3. 当前激活 metrics 文件")
    lines.append("")
    active_metrics = [p for p in sorted(METRICS.glob("*.json"))]
    write_table(lines, ["文件", "说明"], [[f"`{rel(p)}`", "激活"] for p in active_metrics])
    lines.append("")

    lines.append("## 4. 历史实验归档清单（完整可追溯）")
    lines.append("")
    arch_metrics = list_files(ARCHIVE / "output" / "metrics", "*.json")
    arch_tuning = list_files(ARCHIVE / "output" / "metrics" / "tuning", "*.json")
    arch_models = list_files(ARCHIVE / "models", "*.pt")
    arch_preds = list_files(ARCHIVE / "output" / "predictions", "*_test_predictions.csv")
    lines.append(f"- 归档 metrics JSON 数量：**{len(arch_metrics) + len(arch_tuning)}**")
    lines.append(f"- 归档模型 checkpoint 数量：**{len(arch_models)}**")
    lines.append(f"- 归档测试预测 CSV 数量：**{len(arch_preds)}**")
    lines.append("")
    lines.append("### 4.1 归档 metrics 文件（按文件名）")
    lines.append("")
    for p in arch_metrics + arch_tuning:
        lines.append(f"- `{rel(p)}`")
    lines.append("")

    lines.append("### 4.2 归档模型文件（按文件名）")
    lines.append("")
    for p in arch_models:
        lines.append(f"- `{rel(p)}`")
    lines.append("")

    lines.append("## 5. 可复现实验命令（论文版）")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/04_train_baseline_fair.py")
    lines.append("python scripts/07_export_metrics_summary.py")
    lines.append("python scripts/07_export_cl_artifacts.py")
    lines.append("python scripts/12_significance_bootstrap.py --pred-a output/predictions/baseline_fair_test_predictions.csv --pred-b output/predictions/twotower_cl_re_test_predictions.csv --score-a popular_score --score-b twotower_cl_score")
    lines.append("cp output/metrics/significance_cl_vs_clre.json output/metrics/significance_re_vs_popular.json")
    lines.append("python scripts/12_significance_bootstrap.py --pred-a output/predictions/baseline_fair_test_predictions.csv --pred-b output/predictions/twotower_cl_re_test_predictions.csv --score-a inverted_popular_score --score-b twotower_cl_score")
    lines.append("cp output/metrics/significance_cl_vs_clre.json output/metrics/significance_re_vs_inverted.json")
    lines.append("python scripts/11_generate_figures.py")
    lines.append("python scripts/13_project_consistency_check.py")
    lines.append("```")
    lines.append("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved:", OUT_MD)


if __name__ == "__main__":
    main()
