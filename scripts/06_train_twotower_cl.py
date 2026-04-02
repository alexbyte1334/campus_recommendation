import os
import json
import pickle
import random
import copy
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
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
# 特征列定义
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

item_cols = [
    "item_id",
    "mean_amount",
    "std_amount",
    "mean_ratio",
    "popularity_rank"
]

user_cat_cols = [
    "gender",
    "year_in_school",
    "major",
    "preferred_payment_method"
]

user_num_cols = [
    "age",
    "monthly_income",
    "financial_aid",
    "total_spend_all",
    "rigid_spend",
    "rec_spend",
    "rigid_ratio",
    "aid_income_ratio"
]

# item 直接使用原始 item_id，不做二次编码
item_cat_cols = ["item_id"]

item_num_cols = [
    "mean_amount",
    "std_amount",
    "mean_ratio",
    "popularity_rank"
]

target_col = "label"

user_model = user_features[safe_user_cols].copy()
item_model = item_features[item_cols].copy()

# =========================
# 构建 user 类别词表
# =========================
def build_vocab(series):
    uniq = sorted(series.astype(str).unique().tolist())
    vocab = {"__UNK__": 0}
    for i, v in enumerate(uniq, start=1):
        vocab[v] = i
    return vocab

train_user_ids = train_df["student_id"].unique()
train_user_model = user_model[user_model["student_id"].isin(train_user_ids)].copy()

vocabs = {}
for col in user_cat_cols:
    vocabs[col] = build_vocab(train_user_model[col])

def encode_col(series, vocab):
    return series.astype(str).map(lambda x: vocab.get(x, 0)).astype(int)

for col in user_cat_cols:
    user_model[col] = encode_col(user_model[col], vocabs[col])

# item_id 直接保留为 int，确保在 0~7 之间
item_model["item_id"] = item_model["item_id"].astype(int)

# =========================
# 数值标准化
# =========================
user_scaler = StandardScaler()
item_scaler = StandardScaler()

for col in user_num_cols:
    user_model[col] = user_model[col].astype(float)

for col in item_num_cols:
    item_model[col] = item_model[col].astype(float)

train_mask = user_model["student_id"].isin(train_user_ids)
non_train_mask = ~train_mask

train_scaled = user_scaler.fit_transform(
    user_model.loc[train_mask, user_num_cols]
)
user_model.loc[train_mask, user_num_cols] = train_scaled

non_train_scaled = user_scaler.transform(
    user_model.loc[non_train_mask, user_num_cols]
)
user_model.loc[non_train_mask, user_num_cols] = non_train_scaled

item_scaled = item_scaler.fit_transform(item_model[item_num_cols])
item_model.loc[:, item_num_cols] = item_scaled

# 保存预处理器
with open(os.path.join(MODEL_DIR, "twotower_cl_preprocess.pkl"), "wb") as f:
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
# 构建模型输入表
# =========================
def build_model_df(interactions, user_model, item_model):
    df = interactions.merge(user_model, on="student_id", how="left")
    df = df.merge(item_model, on="item_id", how="left")
    return df

train_model = build_model_df(train_df, user_model, item_model)
val_model = build_model_df(val_df, user_model, item_model)
test_model = build_model_df(test_df, user_model, item_model)

print("\ntrain item ids:", sorted(train_model["item_id"].dropna().astype(int).unique().tolist()))
print("item_model item ids:", sorted(item_model["item_id"].dropna().astype(int).unique().tolist()))

# 构建 item lookup：键直接用原始 item_id
item_lookup = {}
for _, row in item_model.iterrows():
    raw_item_id = int(row["item_id"])
    item_lookup[raw_item_id] = {
        "item_cat": np.array([raw_item_id], dtype=np.int64),
        "item_num": row[item_num_cols].values.astype(np.float32)
    }

print("item_lookup keys:", sorted(item_lookup.keys()))

# =========================
# 训练数据：正样本 + 同用户负样本
# =========================
train_pos = train_model[train_model["label"] == 1].copy()
train_neg = train_model[train_model["label"] == 0].copy()

# 这里直接用原始 item_id
user_neg_items = train_neg.groupby("student_id")["item_id"].apply(list).to_dict()

print("\nSample negative items:")
print(train_neg[["student_id", "item_id"]].head())

# =========================
# Dataset
# =========================
class TripletTrainDataset(Dataset):
    def __init__(self, pos_df, user_neg_items, item_lookup):
        self.df = pos_df.reset_index(drop=True)
        self.user_neg_items = user_neg_items
        self.item_lookup = item_lookup

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        student_id = int(row["student_id"])
        neg_item_id = int(random.choice(self.user_neg_items[student_id]))

        neg_item_feat = self.item_lookup[neg_item_id]

        return {
            "user_cat": torch.tensor(row[user_cat_cols].values.astype(np.int64), dtype=torch.long),
            "user_num": torch.tensor(row[user_num_cols].values.astype(np.float32), dtype=torch.float32),
            "pos_item_cat": torch.tensor(row[item_cat_cols].values.astype(np.int64), dtype=torch.long),
            "pos_item_num": torch.tensor(row[item_num_cols].values.astype(np.float32), dtype=torch.float32),
            "neg_item_cat": torch.tensor(neg_item_feat["item_cat"], dtype=torch.long),
            "neg_item_num": torch.tensor(neg_item_feat["item_num"], dtype=torch.float32),
        }

class EvalDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

        self.user_cat = self.df[user_cat_cols].values.astype(np.int64)
        self.user_num = self.df[user_num_cols].values.astype(np.float32)
        self.item_cat = self.df[item_cat_cols].values.astype(np.int64)
        self.item_num = self.df[item_num_cols].values.astype(np.float32)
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

train_dataset = TripletTrainDataset(train_pos, user_neg_items, item_lookup)
val_dataset = EvalDataset(val_model)
test_dataset = EvalDataset(test_model)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

# =========================
# 模型定义
# =========================
class TwoTowerCL(nn.Module):
    def __init__(
        self,
        user_vocab_sizes,
        item_vocab_size,
        user_num_dim,
        item_num_dim,
        emb_dim=4,
        tower_dim=16
    ):
        super().__init__()

        self.user_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim)
            for vocab_size in user_vocab_sizes
        ])

        self.item_embeddings = nn.ModuleList([
            nn.Embedding(item_vocab_size, emb_dim)
        ])

        user_input_dim = len(user_vocab_sizes) * emb_dim + user_num_dim
        item_input_dim = emb_dim + item_num_dim

        self.user_tower = nn.Sequential(
            nn.Linear(user_input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, tower_dim)
        )

        self.item_tower = nn.Sequential(
            nn.Linear(item_input_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, tower_dim)
        )

    def encode_user(self, user_cat, user_num):
        user_emb_list = []
        for i, emb in enumerate(self.user_embeddings):
            user_emb_list.append(emb(user_cat[:, i]))
        user_emb = torch.cat(user_emb_list, dim=1)
        user_x = torch.cat([user_emb, user_num], dim=1)
        return self.user_tower(user_x)

    def encode_item(self, item_cat, item_num):
        item_emb_list = []
        for i, emb in enumerate(self.item_embeddings):
            item_emb_list.append(emb(item_cat[:, i]))
        item_emb = torch.cat(item_emb_list, dim=1)
        item_x = torch.cat([item_emb, item_num], dim=1)
        return self.item_tower(item_x)

    def score(self, user_vec, item_vec):
        return (user_vec * item_vec).sum(dim=1)

    def forward(self, user_cat, user_num, item_cat, item_num):
        user_vec = self.encode_user(user_cat, user_num)
        item_vec = self.encode_item(item_cat, item_num)
        logits = self.score(user_vec, item_vec)
        return logits, user_vec, item_vec

user_vocab_sizes = [len(vocabs[col]) for col in user_cat_cols]

# item_id 原始范围是 0~7，所以 vocab size = max_id + 1
item_vocab_size = int(item_model["item_id"].max()) + 1

model = TwoTowerCL(
    user_vocab_sizes=user_vocab_sizes,
    item_vocab_size=item_vocab_size,
    user_num_dim=len(user_num_cols),
    item_num_dim=len(item_num_cols),
    emb_dim=4,
    tower_dim=16
).to(DEVICE)

bce_loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

LAMBDA_CL = 0.2
MARGIN = 0.2
EPOCHS = 30

# =========================
# 排序指标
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

        logits, _, _ = model(user_cat, user_num, item_cat, item_num)
        scores = torch.sigmoid(logits).cpu().numpy()

        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())

    return np.array(all_scores), np.array(all_labels)

def evaluate_all(model, df, loader, name="VAL", k=3):
    scores, labels = predict_scores(model, loader)
    out_df = df.copy().reset_index(drop=True)
    out_df["twotower_cl_score"] = scores
    out_df["twotower_cl_pred"] = (out_df["twotower_cl_score"] >= 0.5).astype(int)

    auc = roc_auc_score(labels, out_df["twotower_cl_score"])
    acc = accuracy_score(labels, out_df["twotower_cl_pred"])
    rank_metrics = evaluate_ranking(out_df, "twotower_cl_score", k=k)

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

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_bce = 0.0
    total_cl = 0.0

    for batch in train_loader:
        user_cat = batch["user_cat"].to(DEVICE)
        user_num = batch["user_num"].to(DEVICE)
        pos_item_cat = batch["pos_item_cat"].to(DEVICE)
        pos_item_num = batch["pos_item_num"].to(DEVICE)
        neg_item_cat = batch["neg_item_cat"].to(DEVICE)
        neg_item_num = batch["neg_item_num"].to(DEVICE)

        optimizer.zero_grad()

        pos_logits, user_vec, pos_item_vec = model(user_cat, user_num, pos_item_cat, pos_item_num)
        neg_logits, _, neg_item_vec = model(user_cat, user_num, neg_item_cat, neg_item_num)

        pos_labels = torch.ones_like(pos_logits)
        neg_labels = torch.zeros_like(neg_logits)

        bce_pos = bce_loss_fn(pos_logits, pos_labels)
        bce_neg = bce_loss_fn(neg_logits, neg_labels)
        bce = 0.5 * (bce_pos + bce_neg)

        pos_sim = F.cosine_similarity(user_vec, pos_item_vec)
        neg_sim = F.cosine_similarity(user_vec, neg_item_vec)

        cl_loss = torch.relu(MARGIN - pos_sim + neg_sim).mean()

        loss = bce + LAMBDA_CL * cl_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_bce += bce.item()
        total_cl += cl_loss.item()

    avg_loss = total_loss / len(train_loader)
    avg_bce = total_bce / len(train_loader)
    avg_cl = total_cl / len(train_loader)

    val_metrics, _ = evaluate_all(model, val_model, val_loader, name=f"VAL Epoch {epoch}", k=3)

    if val_metrics["NDCG@3"] > best_val_ndcg:
        best_val_ndcg = val_metrics["NDCG@3"]
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch

    print(f"Epoch {epoch}/{EPOCHS} - Total Loss: {avg_loss:.4f} | BCE: {avg_bce:.4f} | CL: {avg_cl:.4f}")

# =========================
# 保存最优模型
# =========================
torch.save(best_state, os.path.join(MODEL_DIR, "twotower_cl.pt"))
print(f"\nBest epoch: {best_epoch}, Best VAL NDCG@3: {best_val_ndcg:.4f}")

# =========================
# 最终评估
# =========================
model.load_state_dict(best_state)

val_metrics, val_pred_df = evaluate_all(model, val_model, val_loader, name="FINAL VAL", k=3)
test_metrics, test_pred_df = evaluate_all(model, test_model, test_loader, name="FINAL TEST", k=3)

results = {
    "best_epoch": best_epoch,
    "lambda_cl": LAMBDA_CL,
    "margin": MARGIN,
    "val": val_metrics,
    "test": test_metrics
}

with open(os.path.join(METRIC_DIR, "twotower_cl_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

val_pred_df.to_csv(os.path.join(PRED_DIR, "twotower_cl_val_predictions.csv"), index=False)
test_pred_df.to_csv(os.path.join(PRED_DIR, "twotower_cl_test_predictions.csv"), index=False)

print("\n保存完成：")
print(os.path.join(MODEL_DIR, "twotower_cl.pt"))
print(os.path.join(METRIC_DIR, "twotower_cl_metrics.json"))
print(os.path.join(PRED_DIR, "twotower_cl_val_predictions.csv"))
print(os.path.join(PRED_DIR, "twotower_cl_test_predictions.csv"))