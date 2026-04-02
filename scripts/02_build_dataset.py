import os
import pandas as pd
import numpy as np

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

# 4. 定义消费字段
all_spend_cols = [
    "tuition",
    "housing",
    "food",
    "transportation",
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous"
]

rec_cols = [
    "food",
    "transportation",
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous"
]

item_map = {
    "food": 0,
    "transportation": 1,
    "books_supplies": 2,
    "entertainment": 3,
    "personal_care": 4,
    "technology": 5,
    "health_wellness": 6,
    "miscellaneous": 7
}

# 5. 构建 user_features.csv
user_features = df[[
    "student_id",
    "age",
    "gender",
    "year_in_school",
    "major",
    "monthly_income",
    "financial_aid",
    "preferred_payment_method"
]].copy()

user_features["total_spend_all"] = df[all_spend_cols].sum(axis=1)
user_features["rigid_spend"] = df["tuition"] + df["housing"]
user_features["rec_spend"] = df[rec_cols].sum(axis=1)
user_features["rigid_ratio"] = user_features["rigid_spend"] / user_features["total_spend_all"]
user_features["aid_income_ratio"] = df["financial_aid"] / df["monthly_income"].clip(lower=1)

ratio_df = df[rec_cols].div(df[rec_cols].sum(axis=1), axis=0)

for col in rec_cols:
    user_features[f"{col}_ratio"] = ratio_df[col]

user_features.to_csv(os.path.join(PROCESSED_DIR, "user_features.csv"), index=False)

# 6. 构建 item_features.csv
item_features = pd.DataFrame({
    "item_id": [item_map[c] for c in rec_cols],
    "item_name": rec_cols,
    "item_type": ["discretionary"] * len(rec_cols),
    "mean_amount": [df[c].mean() for c in rec_cols],
    "std_amount": [df[c].std() for c in rec_cols],
    "mean_ratio": [ratio_df[c].mean() for c in rec_cols]
})

item_features["popularity_rank"] = (
    item_features["mean_ratio"]
    .rank(ascending=False, method="dense")
    .astype(int)
)

item_features = item_features.sort_values("item_id").reset_index(drop=True)
item_features.to_csv(os.path.join(PROCESSED_DIR, "item_features.csv"), index=False)

# 7. 构建 interactions.csv
long_df = df[["student_id"] + rec_cols].melt(
    id_vars="student_id",
    var_name="item_name",
    value_name="amount"
)

long_df["item_id"] = long_df["item_name"].map(item_map)

sum_amount = long_df.groupby("student_id")["amount"].transform("sum")
long_df["ratio"] = long_df["amount"] / sum_amount

long_df["rank_desc"] = long_df.groupby("student_id")["ratio"].rank(
    ascending=False,
    method="first"
)

n_items = len(rec_cols)
long_df["label"] = -1
long_df.loc[long_df["rank_desc"] <= 3, "label"] = 1
long_df.loc[long_df["rank_desc"] >= n_items - 2, "label"] = 0

interactions = long_df[long_df["label"] != -1].copy()
interactions["score"] = interactions["ratio"]

interactions = interactions[[
    "student_id",
    "item_id",
    "item_name",
    "amount",
    "ratio",
    "rank_desc",
    "label",
    "score"
]].sort_values(["student_id", "rank_desc"]).reset_index(drop=True)

interactions.to_csv(os.path.join(PROCESSED_DIR, "interactions.csv"), index=False)

# 8. 打印检查信息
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
print(interactions.head(20))