import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "data/processed"

# 1. 读取数据
interactions = pd.read_csv(os.path.join(PROCESSED_DIR, "interactions.csv"))
user_features = pd.read_csv(os.path.join(PROCESSED_DIR, "user_features.csv"))
item_features = pd.read_csv(os.path.join(PROCESSED_DIR, "item_features.csv"))

# 2. 取唯一用户ID
user_ids = user_features["student_id"].unique()

# 3. 先切 train / temp
train_users, temp_users = train_test_split(
    user_ids,
    test_size=0.2,
    random_state=42
)

# 4. 再把 temp 切成 val / test
val_users, test_users = train_test_split(
    temp_users,
    test_size=0.5,
    random_state=42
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