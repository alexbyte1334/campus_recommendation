"""
汇总各模型 metrics JSON，生成论文可用的对比表（CSV + 统一 JSON）。

依赖：已运行 04_train_baseline.py、05_train_twotower.py、06_train_twotower_cl.py、
06_train_twotower_cl_re.py（若要生成线上 CL+RE 行）
（仅使用 Python 标准库，便于在无 pandas 环境下执行）
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRIC_DIR = os.path.join(ROOT, "output", "metrics")


def load_json(name):
    path = os.path.join(METRIC_DIR, name)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rows_from_baseline(data):
    rows = []
    baseline_models = [
        ("popular_baseline", "Popular Baseline"),
        ("inverted_popular_baseline", "Inverted-Popular (1-p)"),
        ("logistic_regression", "Logistic Regression"),
    ]
    for model_key, human in baseline_models:
        if model_key not in data:
            continue
        block = data[model_key]
        for split in ("val", "test"):
            m = block[split]
            row = {
                "model": human,
                "split": split,
                "Precision@3": m.get("Precision@3"),
                "Recall@3": m.get("Recall@3"),
                "NDCG@3": m.get("NDCG@3"),
                "AUC": m.get("AUC"),
                "Accuracy": m.get("Accuracy"),
            }
            rows.append(row)
    return rows


def rows_from_twotower(data, label):
    rows = []
    for split in ("val", "test"):
        m = data[split]
        row = {
            "model": label,
            "split": split,
            "Precision@3": m.get("Precision@3"),
            "Recall@3": m.get("Recall@3"),
            "NDCG@3": m.get("NDCG@3"),
            "AUC": m.get("AUC"),
            "Accuracy": m.get("Accuracy"),
        }
        rows.append(row)
    return rows


def main():
    os.makedirs(METRIC_DIR, exist_ok=True)

    baseline_name = "baseline_metrics_fair.json" if os.path.isfile(os.path.join(METRIC_DIR, "baseline_metrics_fair.json")) else "baseline_metrics.json"
    baseline = load_json(baseline_name)
    twotower = load_json("twotower_metrics.json")
    twotower_cl = load_json("twotower_cl_metrics.json")

    all_rows = []
    all_rows.extend(rows_from_baseline(baseline))
    all_rows.extend(rows_from_twotower(twotower, "Two-Tower"))
    all_rows.extend(rows_from_twotower(twotower_cl, "Two-Tower + CL（对比基线，无 RE）"))
    b_path = os.path.join(METRIC_DIR, "twotower_cl_re_metrics.json")
    if os.path.isfile(b_path):
        twotower_cl_re = load_json("twotower_cl_re_metrics.json")
        all_rows.extend(rows_from_twotower(twotower_cl_re, "Two-Tower + CL + RE（线上）"))

    fieldnames = ["model", "split", "Precision@3", "Recall@3", "NDCG@3", "AUC", "Accuracy"]

    csv_path = os.path.join(METRIC_DIR, "all_models_comparison.csv")
    json_path = os.path.join(METRIC_DIR, "all_models_comparison.json")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)

    print(f"baseline source: {baseline_name}")
    print("已写入：")
    print(" ", csv_path)
    print(" ", json_path)
    print("\n预览（test 集）：")
    for r in all_rows:
        if r["split"] == "test":
            print(r)


if __name__ == "__main__":
    main()
