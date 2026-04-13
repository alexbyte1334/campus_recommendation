import argparse
import os
import sys
import json
import pickle
import copy
from pathlib import Path

import numpy as np
import pandas as pd

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from recommend.rec_items import RECOMMENDATION_ITEM_COLS
from recommend.twotower_cl import TwoTowerCL
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score


def parse_args():
    p = argparse.ArgumentParser(
        description="双塔 + CL 训练；可选训练期 popularity 校正（B）：logit -= beta * p_i，p_i 为训练集平滑正样本率。"
    )
    p.add_argument(
        "--artifact-prefix",
        default="twotower_cl",
        help="产出 models/{prefix}.pt、{prefix}_preprocess.pkl、output/metrics/{prefix}_metrics.json",
    )
    p.add_argument(
        "--pop-debias-beta",
        type=float,
        default=0.0,
        help=">0 启用训练期去热门校正；0 为无 B 的基线（与论文对比保留）。",
    )
    p.add_argument(
        "--pop-debias-alpha",
        type=float,
        default=5.0,
        help="估计 p_i 时的 Beta 平滑参数（与 baseline 热门平滑同量级）。",
    )
    return p.parse_args()


ARGS = parse_args()
ARTIFACT_PREFIX = ARGS.artifact_prefix
POP_DEBIAS_BETA = float(ARGS.pop_debias_beta)
POP_DEBIAS_ALPHA = float(ARGS.pop_debias_alpha)

# =========================
# 基础设置
# =========================
SEED = 42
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
# 不使用六类 *_ratio（与标签同源会虚高指标；无占比时靠 listwise + CL 提升排序）。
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

# item 直接使用原始 item_id，不做二次编码
item_cat_cols = ["item_id"]

# 见 05_train_twotower.py：物品侧仅 item_id 嵌入，不用全样本汇总数值特征。
item_num_cols = []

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

# item_id 直接保留为 int，确保在 0..num_items-1
item_model["item_id"] = item_model["item_id"].astype(int)

# =========================
# 数值标准化
# =========================
user_scaler = StandardScaler()
item_scaler = StandardScaler() if item_num_cols else None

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

if item_num_cols:
    item_scaled = item_scaler.fit_transform(item_model[item_num_cols])
    item_model.loc[:, item_num_cols] = item_scaled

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

item_vocab_size = int(item_model["item_id"].max()) + 1


def smoothed_item_positive_rates(df: pd.DataFrame, n_items: int, alpha: float) -> np.ndarray:
    """每类在训练交互上的平滑正样本率 p_i ∈ (0,1)，用于 logit -= beta * p_i。"""
    p = np.zeros(n_items, dtype=np.float64)
    for iid in range(n_items):
        sub = df[df["item_id"] == iid]
        if len(sub) == 0:
            p[iid] = 0.5
        else:
            pos = float(sub[target_col].sum())
            tot = float(len(sub))
            p[iid] = (pos + alpha) / (tot + 2.0 * alpha)
    return p


ITEM_POP_P = smoothed_item_positive_rates(train_model, item_vocab_size, POP_DEBIAS_ALPHA)
ITEM_POP_P_TORCH = torch.tensor(ITEM_POP_P, dtype=torch.float32, device=DEVICE)

_preprocess_payload = {
    "vocabs": vocabs,
    "user_scaler": user_scaler,
    "item_scaler": item_scaler,
    "user_cat_cols": user_cat_cols,
    "user_num_cols": user_num_cols,
    "item_cat_cols": item_cat_cols,
    "item_num_cols": item_num_cols,
    "emb_dim": 8,
    "tower_dim": 32,
    "train_pop_debias_alpha": POP_DEBIAS_ALPHA,
    "train_pop_debias_p": ITEM_POP_P,
    "train_pop_debias_beta": POP_DEBIAS_BETA,
}
with open(os.path.join(MODEL_DIR, f"{ARTIFACT_PREFIX}_preprocess.pkl"), "wb") as f:
    pickle.dump(_preprocess_payload, f)

print(
    f"\n[pop-debias] beta={POP_DEBIAS_BETA}, alpha={POP_DEBIAS_ALPHA}, "
    f"p_i (train smoothed)={np.round(ITEM_POP_P, 4).tolist()}"
)

print("\ntrain item ids:", sorted(train_model["item_id"].dropna().astype(int).unique().tolist()))
print("item_model item ids:", sorted(item_model["item_id"].dropna().astype(int).unique().tolist()))

# 构建 item lookup：键直接用原始 item_id
item_lookup = {}
for _, row in item_model.iterrows():
    raw_item_id = int(row["item_id"])
    item_num_arr = (
        row[item_num_cols].values.astype(np.float32)
        if item_num_cols
        else np.empty(0, dtype=np.float32)
    )
    item_lookup[raw_item_id] = {
        "item_cat": np.array([raw_item_id], dtype=np.int64),
        "item_num": item_num_arr,
    }

print("item_lookup keys:", sorted(item_lookup.keys()))

# =========================
# 训练数据：按用户 listwise（每人 6 个 item 一次前向）
# =========================
class UserListwiseTrainDataset(Dataset):
    """每名用户一条样本：6 个类别的 item_id、label 与 user 特征（item_id 按 0..5 排序）。"""

    def __init__(self, df):
        self.n_items = len(RECOMMENDATION_ITEM_COLS)
        self.samples = []
        for _, g in df.groupby("student_id"):
            g = g.sort_values("item_id")
            if len(g) != self.n_items:
                continue
            row0 = g.iloc[0]
            self.samples.append(
                {
                    "user_cat": row0[user_cat_cols].values.astype(np.int64),
                    "user_num": row0[user_num_cols].values.astype(np.float32),
                    "item_cat": g[item_cat_cols].values.astype(np.int64).reshape(-1),
                    "labels": g[target_col].values.astype(np.float32),
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "user_cat": torch.tensor(s["user_cat"], dtype=torch.long),
            "user_num": torch.tensor(s["user_num"], dtype=torch.float32),
            "item_cat": torch.tensor(s["item_cat"], dtype=torch.long),
            "labels": torch.tensor(s["labels"], dtype=torch.float32),
        }


class EvalDataset(Dataset):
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

train_dataset = UserListwiseTrainDataset(train_model)
val_dataset = EvalDataset(val_model)
test_dataset = EvalDataset(test_model)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

# =========================
# 模型定义（类定义见 recommend/twotower_cl.py）
# =========================
user_vocab_sizes = [len(vocabs[col]) for col in user_cat_cols]

model = TwoTowerCL(
    user_vocab_sizes=user_vocab_sizes,
    item_vocab_size=item_vocab_size,
    user_num_dim=len(user_num_cols),
    item_num_dim=len(item_num_cols),
    emb_dim=8,
    tower_dim=32,
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

LAMBDA_CL = 0.35
MARGIN = 0.2
# 无占比时加强「正类 logit 高于负类」的显式排序约束
LAMBDA_RANK = 0.2
MARGIN_RANK = 0.35
EPOCHS = 40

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

def apply_train_pop_debias_logits(logits: torch.Tensor, item_cat: torch.Tensor) -> torch.Tensor:
    if POP_DEBIAS_BETA == 0.0:
        return logits
    orig = logits.shape
    logits_flat = logits.reshape(-1)
    idx = item_cat.long().reshape(-1)
    bias = POP_DEBIAS_BETA * ITEM_POP_P_TORCH[idx]
    return (logits_flat - bias).reshape(orig)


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
        logits = apply_train_pop_debias_logits(logits, item_cat)
        scores = torch.sigmoid(logits).detach().cpu().numpy().ravel()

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
    total_rank = 0.0

    for batch in train_loader:
        user_cat = batch["user_cat"].to(DEVICE)
        user_num = batch["user_num"].to(DEVICE)
        item_cat = batch["item_cat"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        B, K = item_cat.shape
        optimizer.zero_grad()

        user_vec = model.encode_user(user_cat, user_num)
        ic = item_cat.reshape(B * K, 1)
        item_num_flat = torch.empty(B * K, 0, device=DEVICE, dtype=torch.float32)
        item_vec = model.encode_item(ic, item_num_flat)
        logits_raw = (user_vec.unsqueeze(1) * item_vec.view(B, K, -1)).sum(dim=-1)
        logits = apply_train_pop_debias_logits(logits_raw, item_cat)

        bce = F.binary_cross_entropy_with_logits(logits, labels)

        u = F.normalize(user_vec, dim=-1).unsqueeze(1).expand(B, K, -1)
        v = F.normalize(item_vec.view(B, K, -1), dim=-1)
        sim = (u * v).sum(dim=-1)
        pos_m = (labels > 0.5).float()
        neg_m = (labels < 0.5).float()
        pos_sim = (sim * pos_m).sum(1) / pos_m.sum(1).clamp(min=1.0)
        neg_sim = (sim * neg_m).sum(1) / neg_m.sum(1).clamp(min=1.0)
        cl_loss = torch.relu(MARGIN - pos_sim + neg_sim).mean()

        ln = logits.unsqueeze(2)
        lp = logits.unsqueeze(1)
        diff_neg_minus_pos = ln - lp
        valid_pair = neg_m.unsqueeze(2) * pos_m.unsqueeze(1)
        rank_loss = (F.relu(MARGIN_RANK + diff_neg_minus_pos) * valid_pair).sum() / valid_pair.sum().clamp(
            min=1.0
        )

        loss = bce + LAMBDA_RANK * rank_loss + LAMBDA_CL * cl_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_bce += bce.item()
        total_cl += cl_loss.item()
        total_rank += rank_loss.item()

    avg_loss = total_loss / len(train_loader)
    avg_bce = total_bce / len(train_loader)
    avg_cl = total_cl / len(train_loader)
    avg_rank = total_rank / len(train_loader)

    val_metrics, _ = evaluate_all(model, val_model, val_loader, name=f"VAL Epoch {epoch}", k=3)

    if val_metrics["NDCG@3"] > best_val_ndcg:
        best_val_ndcg = val_metrics["NDCG@3"]
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch

    print(
        f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f} | BCE: {avg_bce:.4f} | "
        f"Rank: {avg_rank:.4f} | CL: {avg_cl:.4f}"
    )

# =========================
# 保存最优模型
# =========================
torch.save(best_state, os.path.join(MODEL_DIR, f"{ARTIFACT_PREFIX}.pt"))
print(f"\nBest epoch: {best_epoch}, Best VAL NDCG@3: {best_val_ndcg:.4f}")

# =========================
# 最终评估
# =========================
model.load_state_dict(best_state)

val_metrics, val_pred_df = evaluate_all(model, val_model, val_loader, name="FINAL VAL", k=3)
test_metrics, test_pred_df = evaluate_all(model, test_model, test_loader, name="FINAL TEST", k=3)

results = {
    "artifact_prefix": ARTIFACT_PREFIX,
    "best_epoch": best_epoch,
    "lambda_cl": LAMBDA_CL,
    "margin": MARGIN,
    "lambda_rank": LAMBDA_RANK,
    "margin_rank": MARGIN_RANK,
    "pop_debias_beta": POP_DEBIAS_BETA,
    "pop_debias_alpha": POP_DEBIAS_ALPHA,
    "item_pop_p_train": ITEM_POP_P.tolist(),
    "emb_dim": 8,
    "tower_dim": 32,
    "training": "listwise_bce_pairwise_rank_hinge_plus_mean_sim_cl",
    "uses_user_ratio_features": False,
    "val": val_metrics,
    "test": test_metrics,
}

_metrics_name = f"{ARTIFACT_PREFIX}_metrics.json"
with open(os.path.join(METRIC_DIR, _metrics_name), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

val_pred_df.to_csv(os.path.join(PRED_DIR, f"{ARTIFACT_PREFIX}_val_predictions.csv"), index=False)
test_pred_df.to_csv(os.path.join(PRED_DIR, f"{ARTIFACT_PREFIX}_test_predictions.csv"), index=False)

print("\n保存完成：")
print(os.path.join(MODEL_DIR, f"{ARTIFACT_PREFIX}.pt"))
print(os.path.join(MODEL_DIR, f"{ARTIFACT_PREFIX}_preprocess.pkl"))
print(os.path.join(METRIC_DIR, _metrics_name))
print(os.path.join(PRED_DIR, f"{ARTIFACT_PREFIX}_val_predictions.csv"))
print(os.path.join(PRED_DIR, f"{ARTIFACT_PREFIX}_test_predictions.csv"))