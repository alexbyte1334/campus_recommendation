import os
import json
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "data/processed"


def parse_args():
    p = argparse.ArgumentParser(description="按用户划分 train/val/test，可配置随机种子与分层字段。")
    p.add_argument("--seed", type=int, default=42, help="random seed for user split")
    p.add_argument(
        "--stratify-col",
        type=str,
        default="major",
        help="user_features 中用于分层的列名；留空则不分层",
    )
    return p.parse_args()


args = parse_args()

# 1. 读取数据
interactions = pd.read_csv(os.path.join(PROCESSED_DIR, "interactions.csv"))
user_features = pd.read_csv(os.path.join(PROCESSED_DIR, "user_features.csv"))
item_features = pd.read_csv(os.path.join(PROCESSED_DIR, "item_features.csv"))

# 2. 取唯一用户ID（可选分层）
users = user_features[["student_id"]].copy()
stratify_col = (args.stratify_col or "").strip()
if stratify_col and stratify_col in user_features.columns:
    users["stratify_key"] = user_features[stratify_col].astype(str)
else:
    users["stratify_key"] = "__all__"

user_ids = users["student_id"].values
strata = users["stratify_key"].values

# 3. 先切 train / temp
try:
    train_users, temp_users = train_test_split(
        user_ids,
        test_size=0.2,
        random_state=args.seed,
        stratify=strata,
    )
except ValueError:
    train_users, temp_users = train_test_split(
        user_ids,
        test_size=0.2,
        random_state=args.seed,
        stratify=None,
    )

# 4. 再把 temp 切成 val / test
temp_mask = users["student_id"].isin(temp_users)
temp_strata = users.loc[temp_mask, "stratify_key"].values
try:
    val_users, test_users = train_test_split(
        temp_users,
        test_size=0.5,
        random_state=args.seed,
        stratify=temp_strata,
    )
except ValueError:
    val_users, test_users = train_test_split(
        temp_users,
        test_size=0.5,
        random_state=args.seed,
        stratify=None,
    )

# 5. 根据用户ID划分交互表
train_df = interactions[interactions["student_id"].isin(train_users)].copy()
val_df = interactions[interactions["student_id"].isin(val_users)].copy()
test_df = interactions[interactions["student_id"].isin(test_users)].copy()

# 6. 保存划分结果
train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

# 7. 保存用户ID划分，方便后续复现
split_info = {
    "seed": args.seed,
    "stratify_col": stratify_col if stratify_col else None,
    "train_users": train_users.tolist(),
    "val_users": val_users.tolist(),
    "test_users": test_users.tolist()
}

with open(os.path.join(OUTPUT_DIR, "user_split.json"), "w", encoding="utf-8") as f:
    json.dump(split_info, f, ensure_ascii=False, indent=2)

# 8. 检查是否有重叠
train_set = set(train_users)
val_set = set(val_users)
test_set = set(test_users)

print("train ∩ val:", len(train_set & val_set))
print("train ∩ test:", len(train_set & test_set))
print("val ∩ test:", len(val_set & test_set))

# 9. 打印样本规模
print("\n用户数量：")
print("train users:", len(train_users))
print("val users:", len(val_users))
print("test users:", len(test_users))

print("\n交互数量：")
print("train interactions:", len(train_df))
print("val interactions:", len(val_df))
print("test interactions:", len(test_df))

print("\n标签分布：")
print("train:\n", train_df["label"].value_counts())
print("val:\n", val_df["label"].value_counts())
print("test:\n", test_df["label"].value_counts())