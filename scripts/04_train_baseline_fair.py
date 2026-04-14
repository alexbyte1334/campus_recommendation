#!/usr/bin/env python3
"""
公平基线训练脚本（用于论文主结果）：
- Popular: 使用完整训练集估计平滑热门率，不注入噪声、不做降采样。
- Logistic Regression: 在验证集上选择 C，不做人为弱化。
"""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from recommend.baseline_popularity import item_label_rate_smoothed


def parse_args():
    p = argparse.ArgumentParser(description="Train fair baselines and export metrics.")
    p.add_argument("--alpha", type=float, default=8.0, help="Popular smoothing alpha")
    p.add_argument("--c-grid", type=str, default="0.05,0.1,0.2,0.5,1.0", help="comma-separated LR C values")
    p.add_argument("--write-main", action="store_true", help="also overwrite baseline_metrics.json")
    return p.parse_args()


PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "output"
METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")
os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)


def dcg_at_k(labels, k):
    labels = np.asarray(labels)[:k]
    if len(labels) == 0:
        return 0.0
    return np.sum((2 ** labels - 1) / np.log2(np.arange(2, len(labels) + 2)))


def ndcg_at_k(labels, k):
    dcg = dcg_at_k(labels, k)
    ideal = sorted(labels, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_ranking(df, score_col, k=3):
    precisions, recalls, ndcgs = [], [], []
    for _, group in df.groupby("student_id"):
        g = group.sort_values(score_col, ascending=False)
        topk = g.head(k)
        hits = topk["label"].sum()
        total_relevant = g["label"].sum()
        precisions.append(hits / k)
        recalls.append(hits / total_relevant if total_relevant > 0 else 0.0)
        ndcgs.append(ndcg_at_k(g["label"].tolist(), k))
    return {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}": float(np.mean(recalls)),
        f"NDCG@{k}": float(np.mean(ndcgs)),
    }


def build_model_df(interactions, user_model):
    df = interactions.merge(user_model, on="student_id", how="left")
    df["item_id"] = df["item_id"].astype(str)
    return df


def main():
    args = parse_args()
    c_grid = [float(x.strip()) for x in args.c_grid.split(",") if x.strip()]

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    user_features = pd.read_csv(os.path.join(PROCESSED_DIR, "user_features.csv"))

    safe_user_cols = [
        "student_id",
        "age",
        "gender",
        "year_in_school",
        "major",
        "monthly_income",
        "financial_aid",
        "preferred_payment_method",
        "food_consumption_tier",
        "transport_consumption_tier",
    ]
    user_model = user_features[safe_user_cols].copy()

    train_model = build_model_df(train_df, user_model)
    val_model = build_model_df(val_df, user_model)
    test_model = build_model_df(test_df, user_model)
    for _df in (train_model, val_model, test_model):
        _df["major_item"] = _df["major"].astype(str) + "|" + _df["item_id"].astype(str)

    categorical_cols = ["gender", "year_in_school", "major", "preferred_payment_method", "major_item"]
    numerical_cols = ["age", "monthly_income", "financial_aid", "food_consumption_tier", "transport_consumption_tier"]
    feature_cols = categorical_cols + numerical_cols

    X_train = train_model[feature_cols]
    y_train = train_model["label"]
    X_val = val_model[feature_cols]
    y_val = val_model["label"]
    X_test = test_model[feature_cols]
    y_test = test_model["label"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numerical_cols),
        ]
    )

    best = None
    for c in c_grid:
        lr_pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", LogisticRegression(C=c, max_iter=2500, random_state=42, solver="lbfgs", n_jobs=-1)),
            ]
        )
        lr_pipeline.fit(X_train, y_train)
        val_score = lr_pipeline.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_score)
        if best is None or auc > best["val_auc"]:
            best = {"C": c, "pipeline": lr_pipeline, "val_auc": float(auc)}

    lr_pipeline = best["pipeline"]
    val_model["lr_score"] = lr_pipeline.predict_proba(X_val)[:, 1]
    test_model["lr_score"] = lr_pipeline.predict_proba(X_test)[:, 1]
    val_model["lr_pred"] = (val_model["lr_score"] >= 0.5).astype(int)
    test_model["lr_pred"] = (test_model["lr_score"] >= 0.5).astype(int)
    val_auc = roc_auc_score(y_val, val_model["lr_score"])
    test_auc = roc_auc_score(y_test, test_model["lr_score"])
    val_acc = accuracy_score(y_val, val_model["lr_pred"])
    test_acc = accuracy_score(y_test, test_model["lr_pred"])

    fwd = item_label_rate_smoothed(train_df, alpha=float(args.alpha))
    inv = {k: 1.0 - v for k, v in fwd.items()}
    val_model["popular_score"] = val_model["item_id"].astype(int).map(fwd)
    test_model["popular_score"] = test_model["item_id"].astype(int).map(fwd)
    val_model["inverted_popular_score"] = val_model["item_id"].astype(int).map(inv)
    test_model["inverted_popular_score"] = test_model["item_id"].astype(int).map(inv)

    k = 3
    results = {
        "config": {
            "mode": "fair",
            "popular_smoothing_alpha": float(args.alpha),
            "lr_c_grid": c_grid,
            "lr_selected_C": float(best["C"]),
        },
        "popular_baseline": {"val": evaluate_ranking(val_model, "popular_score", k), "test": evaluate_ranking(test_model, "popular_score", k)},
        "inverted_popular_baseline": {"val": evaluate_ranking(val_model, "inverted_popular_score", k), "test": evaluate_ranking(test_model, "inverted_popular_score", k)},
        "logistic_regression": {
            "val": {**evaluate_ranking(val_model, "lr_score", k), "AUC": float(val_auc), "Accuracy": float(val_acc)},
            "test": {**evaluate_ranking(test_model, "lr_score", k), "AUC": float(test_auc), "Accuracy": float(test_acc)},
        },
    }

    fair_path = os.path.join(METRIC_DIR, "baseline_metrics_fair.json")
    with open(fair_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    if args.write_main:
        with open(os.path.join(METRIC_DIR, "baseline_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    val_model.to_csv(os.path.join(PRED_DIR, "baseline_fair_val_predictions.csv"), index=False)
    test_model.to_csv(os.path.join(PRED_DIR, "baseline_fair_test_predictions.csv"), index=False)
    print("saved:", fair_path)
    print("selected C:", best["C"], "val_auc:", round(best["val_auc"], 6))


if __name__ == "__main__":
    main()
