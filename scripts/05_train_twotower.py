import os
import sys
import json
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

# =========================
# 基础设置
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

PROCESSED_DIR = "data/processed"
MODEL_DIR = "models"
OUTPUT_DIR = "output"
METRIC_DIR = os.path.join(OUTPUT_DIR, "metrics")
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

print("Using device:", DEVICE)

# =========================
# 读取数据
# =========================
train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
user_features = pd.read_csv(os.path.join(PROCESSED_DIR, "user_features.csv"))
item_features = pd.read_csv(os.path.join(PROCESSED_DIR, "item_features.csv"))

# =========================
# 安全用户特征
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

item_cols = ["item_id"]

user_model = user_features[safe_user_cols].copy()
item_model = item_features[item_cols].copy()

# =========================
# 合并数据
# =========================
def build_model_df(interactions, user_model, item_model):
    df = interactions.merge(user_model, on="student_id", how="left")
    df = df.merge(item_model, on="item_id", how="left")
    return df

train_model = build_model_df(train_df, user_model, item_model)
val_model = build_model_df(val_df, user_model, item_model)
test_model = build_model_df(test_df, user_model, item_model)

# =========================
# 定义特征列
# =========================
user_cat_cols = [
    "gender",
    "year_in_school",
    "major",
    "preferred_payment_method",
]

user_num_cols = [
    "age",
    "monthly_income",
    "financial_aid",
    "food_consumption_tier",
    "transport_consumption_tier",
]

item_cat_cols = ["item_id"]

# 物品侧不用全样本汇总的数值（mean_ratio、popularity_rank、mean_amount、std_amount）：
# 它们对同一 item_id 为常数，会把「全局热门/金额层级」写进物品塔，排序易退化为热门序。
item_num_cols = []

target_col = "label"

# =========================
# 类别编码字典
# =========================
def build_vocab(series):
    uniq = sorted(series.astype(str).unique().tolist())
    vocab = {"__UNK__": 0}
    for i, v in enumerate(uniq, start=1):
        vocab[v] = i
    return vocab

vocabs = {}

for col in user_cat_cols:
    vocabs[col] = build_vocab(train_model[col])

vocabs["item_id"] = build_vocab(item_model["item_id"].astype(str))

def encode_col(series, vocab):
    return series.astype(str).map(lambda x: vocab.get(x, 0)).astype(int)

for df in [train_model, val_model, test_model]:
    for col in user_cat_cols:
        df[col] = encode_col(df[col], vocabs[col])
    df["item_id"] = encode_col(df["item_id"], vocabs["item_id"])

# =========================
# 数值标准化
# =========================
user_scaler = StandardScaler()
item_scaler = StandardScaler() if item_num_cols else None

train_model[user_num_cols] = user_scaler.fit_transform(train_model[user_num_cols])
val_model[user_num_cols] = user_scaler.transform(val_model[user_num_cols])
test_model[user_num_cols] = user_scaler.transform(test_model[user_num_cols])

if item_num_cols:
    train_model[item_num_cols] = item_scaler.fit_transform(train_model[item_num_cols])
    val_model[item_num_cols] = item_scaler.transform(val_model[item_num_cols])
    test_model[item_num_cols] = item_scaler.transform(test_model[item_num_cols])

# 保存预处理器
with open(os.path.join(MODEL_DIR, "twotower_preprocess.pkl"), "wb") as f:
    pickle.dump({
        "vocabs": vocabs,
        "user_scaler": user_scaler,
        "item_scaler": item_scaler,
        "user_cat_cols": user_cat_cols,
        "user_num_cols": user_num_cols,
        "item_cat_cols": item_cat_cols,
        "item_num_cols": item_num_cols
    }, f)

# =========================
# Dataset
# =========================
class InteractionDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

        self.user_cat = self.df[user_cat_cols].values.astype(np.int64)
        self.user_num = self.df[user_num_cols].values.astype(np.float32)
        self.item_cat = self.df[item_cat_cols].values.astype(np.int64)
        if item_num_cols:
            self.item_num = self.df[item_num_cols].values.astype(np.float32)
        else:
            self.item_num = np.empty((len(self.df), 0), dtype=np.float32)
        self.labels = self.df[target_col].values.astype(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return {
            "user_cat": torch.tensor(self.user_cat[idx], dtype=torch.long),
            "user_num": torch.tensor(self.user_num[idx], dtype=torch.float32),
            "item_cat": torch.tensor(self.item_cat[idx], dtype=torch.long),
            "item_num": torch.tensor(self.item_num[idx], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32)
        }

train_dataset = InteractionDataset(train_model)
val_dataset = InteractionDataset(val_model)
test_dataset = InteractionDataset(test_model)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

# =========================
# 模型定义
# =========================
class TwoTower(nn.Module):
    def __init__(
        self,
        user_vocab_sizes,
        item_vocab_sizes,
        user_num_dim,
        item_num_dim,
        emb_dim=8,
        tower_dim=32
    ):
        super().__init__()

        self.user_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim)
            for vocab_size in user_vocab_sizes
        ])

        self.item_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim)
            for vocab_size in item_vocab_sizes
        ])

        user_input_dim = len(user_vocab_sizes) * emb_dim + user_num_dim
        item_input_dim = len(item_vocab_sizes) * emb_dim + item_num_dim

        self.user_tower = nn.Sequential(
            nn.Linear(user_input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, tower_dim)
        )

        self.item_tower = nn.Sequential(
            nn.Linear(item_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, tower_dim)
        )

    def forward(self, user_cat, user_num, item_cat, item_num):
        user_emb_list = []
        for i, emb in enumerate(self.user_embeddings):
            user_emb_list.append(emb(user_cat[:, i]))
        user_emb = torch.cat(user_emb_list, dim=1)

        item_emb_list = []
        for i, emb in enumerate(self.item_embeddings):
            item_emb_list.append(emb(item_cat[:, i]))
        item_emb = torch.cat(item_emb_list, dim=1)

        user_x = torch.cat([user_emb, user_num], dim=1)
        item_x = torch.cat([item_emb, item_num], dim=1)

        user_vec = self.user_tower(user_x)
        item_vec = self.item_tower(item_x)

        logits = (user_vec * item_vec).sum(dim=1)
        return logits

user_vocab_sizes = [len(vocabs[col]) for col in user_cat_cols]
item_vocab_sizes = [len(vocabs["item_id"])]

model = TwoTower(
    user_vocab_sizes=user_vocab_sizes,
    item_vocab_sizes=item_vocab_sizes,
    user_num_dim=len(user_num_cols),
    item_num_dim=len(item_num_cols),
    emb_dim=8,
    tower_dim=32
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# =========================
# 评估函数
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

@torch.no_grad()
def predict_scores(model, loader):
    model.eval()
    all_scores = []
    all_labels = []

    for batch in loader:
        user_cat = batch["user_cat"].to(DEVICE)
        user_num = batch["user_num"].to(DEVICE)
        item_cat = batch["item_cat"].to(DEVICE)
        item_num = batch["item_num"].to(DEVICE)
        labels = batch["label"].cpu().numpy()

        logits = model(user_cat, user_num, item_cat, item_num)
        scores = torch.sigmoid(logits).cpu().numpy()

        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())

    return np.array(all_scores), np.array(all_labels)

def evaluate_all(model, df, loader, name="VAL", k=3):
    scores, labels = predict_scores(model, loader)
    out_df = df.copy().reset_index(drop=True)
    out_df["twotower_score"] = scores
    out_df["twotower_pred"] = (out_df["twotower_score"] >= 0.5).astype(int)

    auc = roc_auc_score(labels, out_df["twotower_score"])
    acc = accuracy_score(labels, out_df["twotower_pred"])
    rank_metrics = evaluate_ranking(out_df, "twotower_score", k=k)

    metrics = {
        **rank_metrics,
        "AUC": float(auc),
        "Accuracy": float(acc)
    }

    print(f"\n{name} METRICS:", metrics)
    return metrics, out_df

# =========================
# 训练循环
# =========================
best_val_ndcg = -1
best_state = None
best_epoch = 0

EPOCHS = 30

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0

    for batch in train_loader:
        user_cat = batch["user_cat"].to(DEVICE)
        user_num = batch["user_num"].to(DEVICE)
        item_cat = batch["item_cat"].to(DEVICE)
        item_num = batch["item_num"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        logits = model(user_cat, user_num, item_cat, item_num)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    val_metrics, _ = evaluate_all(model, val_model, val_loader, name=f"VAL Epoch {epoch}", k=3)

    if val_metrics["NDCG@3"] > best_val_ndcg:
        best_val_ndcg = val_metrics["NDCG@3"]
        best_state = model.state_dict()
        best_epoch = epoch

    print(f"Epoch {epoch}/{EPOCHS} - Train Loss: {avg_loss:.4f}")

# =========================
# 保存最优模型
# =========================
torch.save(best_state, os.path.join(MODEL_DIR, "twotower.pt"))
print(f"\nBest epoch: {best_epoch}, Best VAL NDCG@3: {best_val_ndcg:.4f}")

# =========================
# 最终评估
# =========================
model.load_state_dict(best_state)

val_metrics, val_pred_df = evaluate_all(model, val_model, val_loader, name="FINAL VAL", k=3)
test_metrics, test_pred_df = evaluate_all(model, test_model, test_loader, name="FINAL TEST", k=3)

results = {
    "best_epoch": best_epoch,
    "val": val_metrics,
    "test": test_metrics
}

with open(os.path.join(METRIC_DIR, "twotower_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

val_pred_df.to_csv(os.path.join(PRED_DIR, "twotower_val_predictions.csv"), index=False)
test_pred_df.to_csv(os.path.join(PRED_DIR, "twotower_test_predictions.csv"), index=False)

print("\n保存完成：")
print(os.path.join(MODEL_DIR, "twotower.pt"))
print(os.path.join(METRIC_DIR, "twotower_metrics.json"))
print(os.path.join(PRED_DIR, "twotower_val_predictions.csv"))
print(os.path.join(PRED_DIR, "twotower_test_predictions.csv"))