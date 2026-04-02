import os
import json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

# =========================
# 路径
# =========================
PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "output"
METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# =========================
# 1. 读取数据
# =========================
train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
user_features = pd.read_csv(os.path.join(PROCESSED_DIR, "user_features.csv"))

print("train:", train_df.shape)
print("val:", val_df.shape)
print("test:", test_df.shape)
print("user_features:", user_features.shape)

# =========================
# 2. 只保留安全用户特征（避免泄漏）
# =========================
safe_user_cols = [
    "student_id",
    "age",
    "gender",
    "year_in_school",
    "major",
    "monthly_income",
    "financial_aid",
    "preferred_payment_method",
    "total_spend_all",
    "rigid_spend",
    "rec_spend",
    "rigid_ratio",
    "aid_income_ratio"
]

user_model = user_features[safe_user_cols].copy()

# =========================
# 3. 合并用户特征
# =========================
def build_model_df(interactions, user_model):
    df = interactions.merge(user_model, on="student_id", how="left")
    df["item_id"] = df["item_id"].astype(str)   # 当作离散特征处理
    return df

train_model = build_model_df(train_df, user_model)
val_model = build_model_df(val_df, user_model)
test_model = build_model_df(test_df, user_model)

# =========================
# 4. 定义特征列
# =========================
categorical_cols = [
    "gender",
    "year_in_school",
    "major",
    "preferred_payment_method",
    "item_id"
]

numerical_cols = [
    "age",
    "monthly_income",
    "financial_aid",
    "total_spend_all",
    "rigid_spend",
    "rec_spend",
    "rigid_ratio",
    "aid_income_ratio"
]

feature_cols = categorical_cols + numerical_cols
target_col = "label"

X_train = train_model[feature_cols]
y_train = train_model[target_col]

X_val = val_model[feature_cols]
y_val = val_model[target_col]

X_test = test_model[feature_cols]
y_test = test_model[target_col]

# =========================
# 5. 预处理 + Logistic Regression
# =========================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols),
    ]
)

lr_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ]
)

print("\n开始训练 Logistic Regression...")
lr_pipeline.fit(X_train, y_train)
print("训练完成。")

# =========================
# 6. 预测概率
# =========================
val_model["lr_score"] = lr_pipeline.predict_proba(X_val)[:, 1]
test_model["lr_score"] = lr_pipeline.predict_proba(X_test)[:, 1]

val_model["lr_pred"] = (val_model["lr_score"] >= 0.5).astype(int)
test_model["lr_pred"] = (test_model["lr_score"] >= 0.5).astype(int)

# 分类指标（辅助看）
val_auc = roc_auc_score(y_val, val_model["lr_score"])
test_auc = roc_auc_score(y_test, test_model["lr_score"])

val_acc = accuracy_score(y_val, val_model["lr_pred"])
test_acc = accuracy_score(y_test, test_model["lr_pred"])

# =========================
# 7. Popular baseline
# =========================
# 训练集中每个 item 被标为正样本的比例，作为“热门得分”
item_popularity = train_df.groupby("item_id")["label"].mean().to_dict()

val_model["popular_score"] = val_model["item_id"].astype(int).map(item_popularity)
test_model["popular_score"] = test_model["item_id"].astype(int).map(item_popularity)

# =========================
# 8. Top-K 评估函数
# =========================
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
    """
    按 user 分组，在每个用户候选集合内按 score 排序，
    计算 Precision@K / Recall@K / NDCG@K
    """
    precisions = []
    recalls = []
    ndcgs = []

    for student_id, group in df.groupby("student_id"):
        group = group.sort_values(score_col, ascending=False)
        topk = group.head(k)

        hits = topk["label"].sum()
        total_relevant = group["label"].sum()

        precision = hits / k
        recall = hits / total_relevant if total_relevant > 0 else 0.0
        ndcg = ndcg_at_k(group["label"].tolist(), k)

        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(ndcg)

    return {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}": float(np.mean(recalls)),
        f"NDCG@{k}": float(np.mean(ndcgs))
    }

# =========================
# 9. 评估
# =========================
k = 3

val_pop_metrics = evaluate_ranking(val_model, "popular_score", k=k)
test_pop_metrics = evaluate_ranking(test_model, "popular_score", k=k)

val_lr_metrics = evaluate_ranking(val_model, "lr_score", k=k)
test_lr_metrics = evaluate_ranking(test_model, "lr_score", k=k)

results = {
    "popular_baseline": {
        "val": val_pop_metrics,
        "test": test_pop_metrics
    },
    "logistic_regression": {
        "val": {
            **val_lr_metrics,
            "AUC": float(val_auc),
            "Accuracy": float(val_acc)
        },
        "test": {
            **test_lr_metrics,
            "AUC": float(test_auc),
            "Accuracy": float(test_acc)
        }
    }
}

# =========================
# 10. 保存结果
# =========================
with open(os.path.join(METRIC_DIR, "baseline_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

val_model.to_csv(os.path.join(PRED_DIR, "baseline_val_predictions.csv"), index=False)
test_model.to_csv(os.path.join(PRED_DIR, "baseline_test_predictions.csv"), index=False)

# =========================
# 11. 打印结果
# =========================
print("\n========== Popular Baseline ==========")
print("VAL :", val_pop_metrics)
print("TEST:", test_pop_metrics)

print("\n========== Logistic Regression ==========")
print("VAL :", {**val_lr_metrics, "AUC": round(val_auc, 4), "Accuracy": round(val_acc, 4)})
print("TEST:", {**test_lr_metrics, "AUC": round(test_auc, 4), "Accuracy": round(test_acc, 4)})

print("\n结果已保存到：")
print(os.path.join(METRIC_DIR, "baseline_metrics.json"))
print(os.path.join(PRED_DIR, "baseline_val_predictions.csv"))
print(os.path.join(PRED_DIR, "baseline_test_predictions.csv"))

metrics_path = os.path.abspath(os.path.join(METRIC_DIR, "baseline_metrics.json"))
val_pred_path = os.path.abspath(os.path.join(PRED_DIR, "baseline_val_predictions.csv"))
test_pred_path = os.path.abspath(os.path.join(PRED_DIR, "baseline_test_predictions.csv"))

print("\n绝对路径：")
print(metrics_path)
print(val_pred_path)
print(test_pred_path)

with open(metrics_path, "r", encoding="utf-8") as f:
    print("\nJSON文件内容预览：")
    print(f.read())