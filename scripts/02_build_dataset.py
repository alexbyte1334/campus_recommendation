import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from recommend.rec_items import RECOMMENDATION_ITEM_COLS, USER_BEHAVIOR_SPEND_COLS

RAW_PATH = "data/raw/student_spending.csv"
PROCESSED_DIR = "data/processed"

os.makedirs(PROCESSED_DIR, exist_ok=True)

# 1. 读取数据
df = pd.read_csv(RAW_PATH)

# 2. 删除无用列
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# 3. 添加 student_id
df = df.copy()
df["student_id"] = range(len(df))

# 4. 字段定义
rec_cols = list(RECOMMENDATION_ITEM_COLS)
item_map = {name: i for i, name in enumerate(rec_cols)}

# 5. 用户表：画像 + 餐饮/交通占比分档 -1/0/1（模型数值输入）+ 金额（仅演示）+ …
ALL_SPEND_FOR_TOTAL = [
    "tuition",
    "housing",
    "food",
    "transportation",
] + list(rec_cols)

user_features = df[
    [
        "student_id",
        "age",
        "gender",
        "year_in_school",
        "major",
        "monthly_income",
        "financial_aid",
        "preferred_payment_method",
    ]
].copy()

user_features["food_spend"] = df["food"].astype(float)
user_features["transportation_spend"] = df["transportation"].astype(float)

total_spend = df[ALL_SPEND_FOR_TOTAL].sum(axis=1).astype(float).clip(lower=1e-6)
food_share = df["food"].astype(float) / total_spend
transport_share = df["transportation"].astype(float) / total_spend
user_features["food_share_of_total"] = food_share
user_features["transport_share_of_total"] = transport_share


def _consumption_tier(share: pd.Series) -> pd.Series:
    """按占比在全样本三等分位：低/中/高 → -1 / 0 / 1（序数数值，供塔模型与基线作连续维）。"""
    r = share.rank(method="first")
    try:
        binned = pd.qcut(r, 3, labels=[-1, 0, 1])
        return binned.astype(int)
    except Exception:
        return pd.Series(0, index=share.index, dtype=int)


user_features["food_consumption_tier"] = _consumption_tier(food_share)
user_features["transport_consumption_tier"] = _consumption_tier(transport_share)

for c in rec_cols:
    user_features[f"{c}_spend"] = df[c].astype(float)

ratio_df = df[rec_cols].div(df[rec_cols].sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
for c in rec_cols:
    user_features[f"{c}_ratio"] = ratio_df[c]

user_features.to_csv(os.path.join(PROCESSED_DIR, "user_features.csv"), index=False)

# 6. item 特征（仅 6 个推荐类）
item_features = pd.DataFrame(
    {
        "item_id": [item_map[c] for c in rec_cols],
        "item_name": rec_cols,
        "item_type": ["discretionary_recommend"] * len(rec_cols),
        "mean_amount": [df[c].mean() for c in rec_cols],
        "std_amount": [df[c].std() for c in rec_cols],
        "mean_ratio": [ratio_df[c].mean() for c in rec_cols],
    }
)
item_features["popularity_rank"] = (
    item_features["mean_ratio"].rank(ascending=False, method="dense").astype(int)
)
item_features = item_features.sort_values("item_id").reset_index(drop=True)
item_features.to_csv(os.path.join(PROCESSED_DIR, "item_features.csv"), index=False)

# 7. 交互：仅在 6 个推荐类上构造标签（Top3 / Bottom3）
long_df = df[["student_id"] + rec_cols].melt(
    id_vars="student_id",
    var_name="item_name",
    value_name="amount",
)
long_df["item_id"] = long_df["item_name"].map(item_map)

sum_amount = long_df.groupby("student_id")["amount"].transform("sum")
long_df["ratio"] = long_df["amount"] / sum_amount.replace(0, np.nan)
long_df["ratio"] = long_df["ratio"].fillna(0.0)

long_df["rank_desc"] = long_df.groupby("student_id")["ratio"].rank(
    ascending=False,
    method="first",
)

n_items = len(rec_cols)
long_df["label"] = -1
long_df.loc[long_df["rank_desc"] <= 3, "label"] = 1
long_df.loc[long_df["rank_desc"] >= n_items - 2, "label"] = 0

interactions = long_df[long_df["label"] != -1].copy()
interactions["score"] = interactions["ratio"]
interactions = interactions[
    ["student_id", "item_id", "item_name", "amount", "ratio", "rank_desc", "label", "score"]
].sort_values(["student_id", "rank_desc"]).reset_index(drop=True)
interactions.to_csv(os.path.join(PROCESSED_DIR, "interactions.csv"), index=False)

# 8. 打印检查信息
print("recommendation items (n=%d):" % n_items, rec_cols)
print("user behavior spend (not items):", list(USER_BEHAVIOR_SPEND_COLS))
print("user_features shape:", user_features.shape)
print("item_features shape:", item_features.shape)
print("interactions shape:", interactions.shape)
print("\nlabel distribution:")
print(interactions["label"].value_counts())
print("\nper-student interaction count:")
print(interactions.groupby("student_id").size().value_counts().sort_index())
print("\nitem mapping:")
print(item_features[["item_id", "item_name"]])
print("\nSample interactions:")
print(interactions.head(12))
