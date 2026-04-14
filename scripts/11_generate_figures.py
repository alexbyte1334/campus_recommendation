#!/usr/bin/env python3
"""
统一生成论文/答辩图表（优先覆盖 P0，并尽量自动补齐 P1/P2）。

设计原则：
1) 只基于现有可复现实验产物作图，不伪造数据；
2) 对字段进行显式校验，缺失时给出可执行提示；
3) 输出 PNG + SVG（流程/结构图额外输出 Mermaid 源文件）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_VIS = ROOT / "output" / "visualizations"
P0_DIR = OUTPUT_VIS / "p0"
P1_DIR = OUTPUT_VIS / "p1"
P2_DIR = OUTPUT_VIS / "p2"
ASSETS_DIR = OUTPUT_VIS / "assets"
SCREENSHOT_DIR = OUTPUT_VIS / "screenshots"
METRIC_DIR = ROOT / "output" / "metrics"
PRED_DIR = ROOT / "output" / "predictions"


@dataclass
class FigureTaskResult:
    name: str
    status: str
    detail: str


def ensure_dirs() -> None:
    for d in (OUTPUT_VIS, P0_DIR, P1_DIR, P2_DIR, ASSETS_DIR, SCREENSHOT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict | list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_csv_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, out_prefix: Path) -> tuple[Path, Path]:
    png = out_prefix.with_suffix(".png")
    svg = out_prefix.with_suffix(".svg")
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return png, svg


def _to_float(value) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s == "" or s.lower() == "none":
        return float("nan")
    return float(s)


def _display_model_name(name: str) -> str:
    mapping = {
        "Two-Tower + CL（对比基线，无 RE）": "Two-Tower + CL (no RE)",
        "Two-Tower + CL + RE（线上）": "Two-Tower + CL + RE (online)",
    }
    return mapping.get(name, name)


def generate_model_comparison(split: str = "test") -> FigureTaskResult:
    src = METRIC_DIR / "all_models_comparison.json"
    if not src.exists():
        return FigureTaskResult("model_comparison_bar", "skipped", f"missing {src}")

    rows = load_json(src)
    if not isinstance(rows, list):
        return FigureTaskResult("model_comparison_bar", "error", "all_models_comparison.json is not a list")

    filtered = [r for r in rows if r.get("split") == split]
    if not filtered:
        return FigureTaskResult("model_comparison_bar", "error", f"no rows for split={split}")

    models = [_display_model_name(str(r["model"])) for r in filtered]
    p3 = [_to_float(r.get("Precision@3")) for r in filtered]
    ndcg3 = [_to_float(r.get("NDCG@3")) for r in filtered]
    auc = [_to_float(r.get("AUC")) for r in filtered]

    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12, 5.2))
    bars1 = ax.bar(x - width, p3, width, label="P@3")
    bars2 = ax.bar(x, ndcg3, width, label="NDCG@3")

    auc_safe = np.nan_to_num(np.array(auc), nan=0.0)
    bars3 = ax.bar(x + width, auc_safe, width, label="AUC", alpha=0.85)
    for i, val in enumerate(auc):
        if math.isnan(val):
            bars3[i].set_hatch("//")
            bars3[i].set_facecolor("#DDDDDD")
            ax.text(x[i] + width, 0.015, "N/A", ha="center", va="bottom", fontsize=8)

    ax.set_title(f"Model Comparison ({split})", fontsize=13)
    ax.set_ylabel("Metric value (ratio, 0-1)")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(ncols=3, loc="upper left")

    def annotate(bars):
        for b in bars:
            h = b.get_height()
            if h <= 0:
                continue
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    annotate(bars1)
    annotate(bars2)
    annotate(bars3)

    png, svg = save_fig(fig, P0_DIR / "model_comparison_bar")
    return FigureTaskResult("model_comparison_bar", "ok", f"{png.name}, {svg.name}")


def pareto_front(points: list[dict], x_key: str, y_key: str) -> list[dict]:
    sorted_pts = sorted(points, key=lambda r: (_to_float(r[x_key]), _to_float(r[y_key])), reverse=True)
    frontier = []
    best_y = -float("inf")
    for p in sorted_pts:
        y = _to_float(p[y_key])
        if y >= best_y:
            frontier.append(p)
            best_y = y
    frontier = sorted(frontier, key=lambda r: _to_float(r[x_key]))
    return frontier


def generate_tuning_scatter() -> FigureTaskResult:
    src_json = METRIC_DIR / "tuning" / "twotower_cl_re_tuning_results.json"
    src_csv = METRIC_DIR / "tuning" / "twotower_cl_re_tuning_results.csv"

    rows: list[dict]
    if src_json.exists():
        payload = load_json(src_json)
        rows = payload.get("rows", []) if isinstance(payload, dict) else []
    elif src_csv.exists():
        rows = load_csv_rows(src_csv)
    else:
        return FigureTaskResult("tuning_scatter_pareto", "skipped", "missing tuning results json/csv")

    rows = [r for r in rows if str(r.get("status", "ok")).lower() == "ok"]
    if not rows:
        return FigureTaskResult("tuning_scatter_pareto", "error", "no successful tuning rows")

    for k in ("p3_test", "uniq_topk_test", "ndcg3_test"):
        if any(k not in r for r in rows):
            return FigureTaskResult("tuning_scatter_pareto", "error", f"missing key: {k}")

    x = np.array([_to_float(r["uniq_topk_test"]) for r in rows])
    y = np.array([_to_float(r["p3_test"]) for r in rows])
    c = np.array([_to_float(r["ndcg3_test"]) for r in rows])
    labels = [str(r.get("prefix", f"run_{i+1}")) for i, r in enumerate(rows)]

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    sc = ax.scatter(x, y, c=c, s=120, cmap="viridis", edgecolors="black", linewidths=0.4, alpha=0.9)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("NDCG@3")

    pf = pareto_front(rows, "uniq_topk_test", "p3_test")
    pf_x = [_to_float(r["uniq_topk_test"]) for r in pf]
    pf_y = [_to_float(r["p3_test"]) for r in pf]
    ax.plot(pf_x, pf_y, color="crimson", linewidth=1.8, marker="o", label="Pareto frontier")

    for xi, yi, name in zip(x, y, labels):
        ax.annotate(name.replace("twotower_cl_re_tune_", "t"), (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8)

    ax.set_title("Tuning: Accuracy vs Diversity (test)")
    ax.set_xlabel("Diversity proxy: unique_topk_patterns (count)")
    ax.set_ylabel("Accuracy: Precision@3 (ratio)")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right")

    png, svg = save_fig(fig, P0_DIR / "tuning_scatter_pareto")
    return FigureTaskResult("tuning_scatter_pareto", "ok", f"{png.name}, {svg.name}")


def _write_mermaid(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _try_render_mermaid(mmd_path: Path, out_svg: Path) -> str:
    mmdc = shutil.which("mmdc")
    if not mmdc:
        return "mmdc not found; only .mmd generated"
    try:
        subprocess.run([mmdc, "-i", str(mmd_path), "-o", str(out_svg), "-b", "white"], check=True, cwd=ROOT)
        return f"rendered {out_svg.name}"
    except subprocess.CalledProcessError as e:
        return f"mmdc failed: {e}"


def generate_system_pipeline() -> FigureTaskResult:
    mmd = P0_DIR / "system_pipeline.mmd"
    svg = P0_DIR / "system_pipeline.svg"
    content = """flowchart LR
  A[Raw Data / KaggleHub] --> B[scripts/02_build_dataset.py]
  B --> C[scripts/03_split_dataset.py]
  C --> D[scripts/04_train_baseline.py]
  C --> E[scripts/05_train_twotower.py]
  C --> F[scripts/06_train_twotower_cl.py]
  C --> G[scripts/06_tune_twotower_cl_re.py]
  G --> H[scripts/06_train_twotower_cl_re.py]
  D --> I[output/metrics + output/predictions]
  E --> I
  F --> I
  H --> I
  H --> J[scripts/07_export_cl_artifacts.py]
  J --> K[deploy/artifacts/*]
  K --> L[recommend/deploy_predictor.py]
  L --> M[app.py + templates]
  M --> N[Web Demo / API]
"""
    _write_mermaid(mmd, content)
    detail = _try_render_mermaid(mmd, svg)
    return FigureTaskResult("system_pipeline", "ok", detail)


def generate_twotower_architecture() -> FigureTaskResult:
    mmd = P0_DIR / "twotowercl_architecture.mmd"
    svg = P0_DIR / "twotowercl_architecture.svg"
    content = """flowchart TD
  U1[User Categorical Features] --> UE[User Embedding Layers]
  U2[User Numerical Features] --> UC[Concat]
  UE --> UC
  UC --> UT1[User Tower: Linear -> ReLU -> Dropout -> Linear]
  UT1 --> UV[User Vector]

  I1[Item Categorical Features] --> IE[Item Embedding Layer]
  I2[Item Numerical Features] --> IC[Concat]
  IE --> IC
  IC --> IT1[Item Tower: Linear -> ReLU -> Dropout -> Linear]
  IT1 --> IV[Item Vector]

  UV --> DOT[Dot Product]
  IV --> DOT
  DOT --> LOGIT[Matching Logit]
  LOGIT --> LOSS1[BCE + Ranking losses]
  UV --> LOSS2[Contrastive Loss CL]
  IV --> LOSS2
"""
    _write_mermaid(mmd, content)
    detail = _try_render_mermaid(mmd, svg)
    return FigureTaskResult("twotowercl_architecture", "ok", detail)


def generate_curves_and_confusion(pred_file: Path) -> list[FigureTaskResult]:
    if not pred_file.exists():
        return [FigureTaskResult("roc_pr_confusion", "skipped", f"missing {pred_file}")]

    rows = load_csv_rows(pred_file)
    if not rows:
        return [FigureTaskResult("roc_pr_confusion", "error", "prediction file is empty")]

    colnames = rows[0].keys()
    label_col = "label" if "label" in colnames else None
    if label_col is None:
        return [FigureTaskResult("roc_pr_confusion", "error", "missing label column")]

    # 优先与离线评估脚本一致的模型分数字段，最后才回退到通用 score。
    score_candidates = ["twotower_cl_score", "lr_score", "score"]
    score_col = next((c for c in score_candidates if c in colnames), None)
    if score_col is None:
        return [FigureTaskResult("roc_pr_confusion", "error", "missing score column")]

    y_true = np.array([int(float(r[label_col])) for r in rows], dtype=np.int32)
    y_score = np.array([_to_float(r[score_col]) for r in rows], dtype=np.float64)
    pred_candidates = ["twotower_cl_pred", "lr_pred", "pred"]
    pred_col = next((c for c in pred_candidates if c in colnames), None)
    if pred_col is not None:
        y_pred = np.array([int(float(r[pred_col])) for r in rows], dtype=np.int32)
        pred_rule = f"use existing {pred_col}"
    else:
        # 仅在缺少显式预测标签时回退阈值规则；若分数非概率，使用 0 作为 logit 阈值。
        finite_score = y_score[np.isfinite(y_score)]
        is_prob = finite_score.size > 0 and np.min(finite_score) >= 0.0 and np.max(finite_score) <= 1.0
        threshold = 0.5 if is_prob else 0.0
        y_pred = (y_score >= threshold).astype(int)
        pred_rule = f"threshold={threshold:.2f} on {score_col}"

    cm = confusion_matrix(y_true, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)
    ax_cm.set_title("Confusion Matrix (threshold=0.5)")
    cm_png, cm_svg = save_fig(fig_cm, P1_DIR / "confusion_matrix")

    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax_roc, name="Model")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax_roc.set_title("ROC Curve")
    roc_png, roc_svg = save_fig(fig_roc, P1_DIR / "roc_curve")

    fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax_pr, name="Model")
    pos_rate = float(np.mean(y_true))
    ax_pr.axhline(pos_rate, linestyle="--", color="gray", linewidth=1.0, label=f"Prevalence={pos_rate:.3f}")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.legend(loc="lower left")
    pr_png, pr_svg = save_fig(fig_pr, P1_DIR / "pr_curve")

    return [
        FigureTaskResult("confusion_matrix", "ok", f"{cm_png.name}, {cm_svg.name}; {pred_rule}"),
        FigureTaskResult("roc_curve", "ok", f"{roc_png.name}, {roc_svg.name}; score={score_col}"),
        FigureTaskResult("pr_curve", "ok", f"{pr_png.name}, {pr_svg.name}; prevalence={pos_rate:.3f}"),
    ]


def generate_ablation_summary() -> FigureTaskResult:
    src = METRIC_DIR / "tuning" / "twotower_cl_re_tuning_results.json"
    if not src.exists():
        return FigureTaskResult("ablation_summary", "skipped", "missing tuning results json")

    payload = load_json(src)
    rows = payload.get("rows", []) if isinstance(payload, dict) else []
    rows = [r for r in rows if str(r.get("status", "ok")).lower() == "ok"]
    if not rows:
        return FigureTaskResult("ablation_summary", "error", "no valid tuning rows")

    sweep_keys = ["lts", "sl", "sp"]
    present_sweeps = [k for k in sweep_keys if len({_to_float(r.get(k)) for r in rows}) > 1]
    if not present_sweeps:
        return FigureTaskResult("ablation_summary", "skipped", "no varying ablation-like parameters")

    tune_keys = ["lts", "sl", "sp", "ud", "lcl", "lrk", "beta", "pr", "w_pop", "w_rare", "use_gp"]

    def _stable(v):
        fv = _to_float(v)
        return round(fv, 8) if not math.isnan(fv) else "nan"

    fig, axes = plt.subplots(1, len(present_sweeps), figsize=(5.2 * len(present_sweeps), 4.8), squeeze=False)
    axes = axes.ravel()
    used_any = False

    for ax, key in zip(axes, present_sweeps):
        control_keys = [k for k in tune_keys if k != key and all(k in r for r in rows)]
        strata = {}
        for r in rows:
            if key not in r:
                continue
            stratum = tuple((ck, _stable(r.get(ck))) for ck in control_keys)
            strata.setdefault(stratum, []).append(r)

        # 选择“控制变量基本固定”的最大分层，避免跨多配置平均引入混杂。
        best_group = []
        for candidates in strata.values():
            distinct_x = len({_stable(c.get(key)) for c in candidates})
            if distinct_x >= 2 and len(candidates) > len(best_group):
                best_group = candidates

        if not best_group:
            ax.set_title(f"Ablation on {key} (insufficient controlled runs)")
            ax.axis("off")
            continue

        used_any = True
        x_vals = sorted({_to_float(r[key]) for r in best_group})
        p3 = []
        ndcg = []
        div = []
        for xv in x_vals:
            subset = [r for r in best_group if abs(_to_float(r[key]) - xv) < 1e-10]
            p3.append(np.mean([_to_float(rr["p3_test"]) for rr in subset]))
            ndcg.append(np.mean([_to_float(rr["ndcg3_test"]) for rr in subset]))
            div.append(np.mean([_to_float(rr["uniq_topk_test"]) for rr in subset]))

        ax.plot(x_vals, p3, marker="o", label="P@3")
        ax.plot(x_vals, ndcg, marker="s", label="NDCG@3")
        div_scaled = np.array(div) / max(div) if max(div) > 0 else np.array(div)
        ax.plot(x_vals, div_scaled, marker="^", label="uniq_topk (normalized)")
        ax.set_title(f"Ablation on {key} (controlled slice)")
        ax.set_xlabel(key)
        ax.set_ylim(0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=8)

    if not used_any:
        plt.close(fig)
        return FigureTaskResult("ablation_summary", "skipped", "no controlled ablation slice found")

    fig.suptitle("Ablation Summary from Controlled Slices", y=1.02, fontsize=12)
    png, svg = save_fig(fig, P2_DIR / "ablation_summary")
    return FigureTaskResult("ablation_summary", "ok", f"{png.name}, {svg.name}")


def generate_re_vs_nonml_gain() -> FigureTaskResult:
    pop = METRIC_DIR / "significance_re_vs_popular.json"
    inv = METRIC_DIR / "significance_re_vs_inverted.json"
    if not pop.exists() or not inv.exists():
        return FigureTaskResult("re_vs_nonml_gain", "skipped", "missing significance_re_vs_popular/inverted json")

    pop_j = load_json(pop)
    inv_j = load_json(inv)
    labels = ["vs Popular", "vs Inverted"]
    means = [
        _to_float(pop_j["metric_diff_b_minus_a"]["P@3"]["mean"]),
        _to_float(inv_j["metric_diff_b_minus_a"]["P@3"]["mean"]),
    ]
    cis = [
        pop_j["metric_diff_b_minus_a"]["P@3"]["ci95"],
        inv_j["metric_diff_b_minus_a"]["P@3"]["ci95"],
    ]
    yerr_low = [means[i] - _to_float(cis[i][0]) for i in range(2)]
    yerr_high = [_to_float(cis[i][1]) - means[i] for i in range(2)]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=["#4C78A8", "#59A14F"], alpha=0.9)
    ax.errorbar(x, means, yerr=[yerr_low, yerr_high], fmt="none", ecolor="black", capsize=5, linewidth=1.3)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{means[i]:+.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Delta P@3 (RE - baseline)")
    ax.set_title("RE Gain over Non-ML Baselines (95% CI)")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    png, svg = save_fig(fig, P0_DIR / "re_vs_nonml_gain_p3")
    return FigureTaskResult("re_vs_nonml_gain", "ok", f"{png.name}, {svg.name}")


def write_report(results: Iterable[FigureTaskResult], pred_file: Path) -> Path:
    report = OUTPUT_VIS / "generation_report.md"
    lines = [
        "# 图表生成报告",
        "",
        "## 执行结果",
    ]
    for r in results:
        lines.append(f"- `{r.name}`: **{r.status}** - {r.detail}")

    lines.extend(
        [
            "",
            "## 科学严谨性说明",
            "- 模型对比图仅使用统一 `split`（默认 test）避免跨集合比较偏差。",
            "- 调参散点图用 `unique_topk_patterns` 作多样性代理，并显式标注帕累托前沿（在同一指标定义下比较）。",
            "- 混淆矩阵/ROC/PR 仅在存在逐样本 `label` 与 `score` 时生成，不做估算或插值替代。",
            "- 混淆矩阵优先使用现成 `*_pred` 列；若缺失再回退阈值规则，并在执行结果中记录判定方式。",
            "- 消融汇总仅使用控制变量固定的切片（controlled slice），降低混杂影响。",
            "",
            "## 仍需补齐的数据（脚本不会伪造）",
            "- 训练/验证 epoch 曲线：需训练脚本额外输出逐 epoch 日志 CSV。",
            "- LR 特征重要性：需保存 LR pipeline（或系数 + 特征名映射）。",
            "- Demo 页面截图：需启动本地服务并使用浏览器/Playwright 截图。",
            "",
            f"默认分类曲线来源：`{pred_file}`",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate project visualization figures")
    p.add_argument("--split", default="test", choices=["val", "test"], help="split for model comparison bar")
    p.add_argument(
        "--pred-file",
        default="twotower_cl_re_test_predictions.csv",
        help="prediction csv under output/predictions/ for confusion/ROC/PR",
    )
    p.add_argument("--skip-p1", action="store_true", help="skip p1 classification figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()

    results: list[FigureTaskResult] = []
    results.append(generate_model_comparison(split=args.split))
    results.append(generate_tuning_scatter())
    results.append(generate_system_pipeline())
    results.append(generate_twotower_architecture())

    pred_file = PRED_DIR / args.pred_file
    if not args.skip_p1:
        results.extend(generate_curves_and_confusion(pred_file))
    else:
        results.append(FigureTaskResult("p1_curves", "skipped", "--skip-p1 specified"))

    results.append(generate_ablation_summary())
    results.append(generate_re_vs_nonml_gain())
    report = write_report(results, pred_file)

    print("=== Figure Generation Finished ===")
    for r in results:
        print(f"[{r.status}] {r.name}: {r.detail}")
    print(f"[ok] report: {report}")


if __name__ == "__main__":
    main()
