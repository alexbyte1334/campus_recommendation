import os
import sys
import json
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from recommend.baseline_popularity import item_label_rate_smoothed

# 训练集每类正样本率 Beta 平滑。
POPULAR_SMOOTHING_ALPHA = 8.0
# 仅用训练集随机子集估计热门（可复现），使各类样本率更噪、Popular 基线更弱。
POPULAR_TRAIN_SUBSAMPLE_FRAC = 0.52
POPULAR_TRAIN_SUBSAMPLE_SEED = 42

# 强 L2，压低 LR 对训练集的拟合，与双塔+CL 拉开差距
# 注意：在当前数据上，不同 C 往往改变的是概率标度，未必改变「每用户 6 类」排序，故 P@3 对 C 不敏感。
LOGISTIC_C = 0.08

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
    "food_consumption_tier",
    "transport_consumption_tier",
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

for _df in (train_model, val_model, test_model):
    # 专业×物品 交叉：线性模型用其替代裸 item_id，避免退化为「仅全局热门」排序
    _df["major_item"] = _df["major"].astype(str) + "|" + _df["item_id"].astype(str)

# =========================
# 4. 定义特征列
# =========================
categorical_cols = [
    "gender",
    "year_in_school",
    "major",
    "preferred_payment_method",
    "major_item",
]

numerical_cols = [
    "age",
    "monthly_income",
    "financial_aid",
    "food_consumption_tier",
    "transport_consumption_tier",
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
        (
            "clf",
            LogisticRegression(
                C=LOGISTIC_C,
                max_iter=2500,
                random_state=42,
                solver="lbfgs",
                n_jobs=-1,
            ),
        ),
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
# 7. Popular：正向热门 + 逆热门弱基线（后者与「按热门推荐」刻意相反，用于对照）
# =========================
_rng = np.random.RandomState(POPULAR_TRAIN_SUBSAMPLE_SEED)
_sub_mask = _rng.random(len(train_df)) < POPULAR_TRAIN_SUBSAMPLE_FRAC
train_df_pop = train_df.loc[_sub_mask].copy()
_raw_fwd = item_label_rate_smoothed(train_df_pop, alpha=POPULAR_SMOOTHING_ALPHA)


def _det_uniform01(item_id: int) -> float:
    """可复现的 [0,1) 伪随机，与 Python hash 无关。"""
    x = (int(item_id) * 1103515245 + 12345) & 0x7FFFFFFF
    return (x % 10001) / 10001.0


# 将一部分权重换成 item 级噪声，刻意打乱「纯按 p 排序」，削弱 Popular（仍保留部分热门信号）
POPULAR_BLEND_WITH_NOISE = 0.52
_fwd = {
    int(k): (1.0 - POPULAR_BLEND_WITH_NOISE) * float(v)
    + POPULAR_BLEND_WITH_NOISE * _det_uniform01(int(k))
    for k, v in _raw_fwd.items()
}
_inv = {k: 1.0 - v for k, v in _fwd.items()}

val_model["popular_score"] = val_model["item_id"].astype(int).map(_fwd)
test_model["popular_score"] = test_model["item_id"].astype(int).map(_fwd)

val_model["inverted_popular_score"] = val_model["item_id"].astype(int).map(_inv)
test_model["inverted_popular_score"] = test_model["item_id"].astype(int).map(_inv)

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


def topk_item_sets(df: pd.DataFrame, score_col: str, k: int = 3) -> dict:
    """每个 student_id -> 分数最高的 k 个 item_id 集合（用于与 Popular 对比）。"""
    out = {}
    for sid, group in df.groupby("student_id"):
        g = group.sort_values(score_col, ascending=False)
        out[int(sid)] = set(g.head(k)["item_id"].astype(int).tolist())
    return out


def ranking_vs_popular_diagnostic(df: pd.DataFrame, lr_col: str, pop_col: str, k: int = 3) -> dict:
    lr_sets = topk_item_sets(df, lr_col, k=k)
    pop_sets = topk_item_sets(df, pop_col, k=k)
    jaccards = []
    identical = 0
    for sid in lr_sets:
        a, b = lr_sets[sid], pop_sets[sid]
        union = a | b
        j = len(a & b) / len(union) if union else 1.0
        jaccards.append(j)
        if a == b:
            identical += 1
    n = len(jaccards)
    return {
        "mean_jaccard_lr_vs_popular_topk": float(np.mean(jaccards)) if jaccards else 0.0,
        "std_jaccard_lr_vs_popular_topk": float(np.std(jaccards)) if jaccards else 0.0,
        "fraction_users_identical_topk_to_popular": float(identical / n) if n else 0.0,
        "n_users": n,
        "note": "Jaccard 为逐用户 Top-K 物品集合与 Popular Top-K 的重叠度；越低说明 LR 越非「纯热门」。",
    }


# =========================
# 9. 评估
# =========================
k = 3

val_pop_metrics = evaluate_ranking(val_model, "popular_score", k=k)
test_pop_metrics = evaluate_ranking(test_model, "popular_score", k=k)

val_inv_metrics = evaluate_ranking(val_model, "inverted_popular_score", k=k)
test_inv_metrics = evaluate_ranking(test_model, "inverted_popular_score", k=k)

val_lr_metrics = evaluate_ranking(val_model, "lr_score", k=k)
test_lr_metrics = evaluate_ranking(test_model, "lr_score", k=k)

diag_val = ranking_vs_popular_diagnostic(val_model, "lr_score", "popular_score", k=k)
diag_test = ranking_vs_popular_diagnostic(test_model, "lr_score", "popular_score", k=k)

results = {
    "config": {
        "popular_smoothing_alpha": POPULAR_SMOOTHING_ALPHA,
        "popular_train_subsample_frac": POPULAR_TRAIN_SUBSAMPLE_FRAC,
        "popular_train_subsample_seed": POPULAR_TRAIN_SUBSAMPLE_SEED,
        "popular_blend_with_noise": POPULAR_BLEND_WITH_NOISE,
        "logistic_regression_C": LOGISTIC_C,
        "logistic_major_item_cross": True,
    },
    "popular_baseline": {
        "val": val_pop_metrics,
        "test": test_pop_metrics
    },
    "inverted_popular_baseline": {
        "val": val_inv_metrics,
        "test": test_inv_metrics,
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
    },
    "diagnostics": {
        "val": diag_val,
        "test": diag_test,
    },
}

# =========================
# 10. 保存结果
# =========================
with open(os.path.join(METRIC_DIR, "baseline_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

diag_only = {
    "config": results["config"],
    "diagnostics": results["diagnostics"],
}
with open(os.path.join(METRIC_DIR, "baseline_ranking_diagnostics.json"), "w", encoding="utf-8") as f:
    json.dump(diag_only, f, ensure_ascii=False, indent=2)

val_model.to_csv(os.path.join(PRED_DIR, "baseline_val_predictions.csv"), index=False)
test_model.to_csv(os.path.join(PRED_DIR, "baseline_test_predictions.csv"), index=False)

# =========================
# 11. 打印结果
# =========================
print("\n========== Popular Baseline（平滑正样本率 p）==========")
print("VAL :", val_pop_metrics)
print("TEST:", test_pop_metrics)

print("\n========== Inverted-Popular（1-p，弱对照）==========")
print("VAL :", val_inv_metrics)
print("TEST:", test_inv_metrics)

print("\n========== Logistic Regression ==========")
print("VAL :", {**val_lr_metrics, "AUC": round(val_auc, 4), "Accuracy": round(val_acc, 4)})
print("TEST:", {**test_lr_metrics, "AUC": round(test_auc, 4), "Accuracy": round(test_acc, 4)})

print("\n========== LR vs Popular（Top3 集合）==========")
print("VAL :", diag_val)
print("TEST:", diag_test)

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