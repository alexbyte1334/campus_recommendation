"""
双塔 + CL 训练脚本（通过 --artifact-prefix / --pop-debias-beta 区分两条线）：

- **对比基线（冻结用途）**：`--artifact-prefix twotower_cl --pop-debias-beta 0`
  产出 `models/twotower_cl.pt`，**不**写入 deploy 推理；仅论文/表格对比。

- **新模型 +RE（网页推理）**：`06_train_twotower_cl_re.py` 默认启用画像/分档聚合特征（不依赖 `*_ratio`），
  并叠加 logit 校正、热门正则、正样本重加权、软标签、用户向量去坍塌正则。
  对比基线仍建议 `--pop-debias-beta 0`。

导出到网页：`python scripts/07_export_cl_artifacts.py`（仅从 `twotower_cl_re` 复制到 `final_*_re.*`）。
"""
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
from recommend.pop_debias import transform_torch
from recommend.twotower_cl import TwoTowerCL
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score


def parse_args():
    p = argparse.ArgumentParser(
        description="双塔 + CL；可选 B：logit-=β·f(p_i)（f=log/logit/linear）、与热门排序的可微正则、正样本重加权。"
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
        help=">0 启用训练期去热门（RE）；0 为无 RE 基线。",
    )
    p.add_argument(
        "--pop-debias-alpha",
        type=float,
        default=5.0,
        help="估计 p_i 时的平滑参数 α（(pos+α)/(tot+2α)）。",
    )
    p.add_argument(
        "--pop-debias-f",
        choices=("linear", "log", "logit"),
        default="linear",
        help="Logit 校正中 f(p_i)；β>0 时写入 preprocess 并与部署一致。B 线建议 logit。",
    )
    p.add_argument(
        "--pop-rank-reg-lambda",
        type=float,
        default=0.0,
        help="β>0 时：惩罚用户 softmax(logits) 与全局热门 Top-3 分布对齐（可微代理，见脚本内注释）。",
    )
    p.add_argument(
        "--pop-rank-reg-tau",
        type=float,
        default=0.65,
        help="上述正则里 softmax 温度 τ。",
    )
    p.add_argument(
        "--pop-reweight-pop-pos",
        type=float,
        default=1.0,
        help="β>0 时：「全局热门 Top-3 且 label=1」位置的 BCE 权重倍率（<1 降权）。",
    )
    p.add_argument(
        "--pop-reweight-rare-pos",
        type=float,
        default=1.0,
        help="β>0 时：「非热门 Top-3 且 label=1」位置的 BCE 权重倍率（>1 提权）。",
    )
    p.add_argument(
        "--use-user-ratio-features",
        action="store_true",
        help="将六类 *_ratio 纳入用户塔（与标签同源，测试指标会偏高；可解决线上仅画像时排序几乎人人相同的问题）。",
    )
    p.add_argument(
        "--use-profile-agg-features",
        action="store_true",
        help="不使用 *_ratio 时，加入由 spend/share 构造的行为聚合特征（A 方案）。",
    )
    p.add_argument(
        "--soft-label-lambda",
        type=float,
        default=0.0,
        help="软标签监督权重（C 方案，0 表示关闭）。",
    )
    p.add_argument(
        "--soft-label-temperature",
        type=float,
        default=0.7,
        help="软标签 softmax 温度（C 方案）。",
    )
    p.add_argument(
        "--soft-label-pos-mass",
        type=float,
        default=0.82,
        help="软标签中分给正类集合的总质量（其余分给负类）。",
    )
    p.add_argument(
        "--user-div-reg-lambda",
        type=float,
        default=0.0,
        help="用户向量去坍塌正则权重（B 方案，0 表示关闭）。",
    )
    p.add_argument(
        "--use-group-prior-features",
        action="store_true",
        help="加入基于训练集群体画像的6类消费先验特征（major/year/gender/pay method）。",
    )
    p.add_argument(
        "--group-prior-alpha",
        type=float,
        default=20.0,
        help="群体先验平滑强度（越大越接近全局均值）。",
    )
    p.add_argument(
        "--lambda-cl",
        type=float,
        default=0.35,
        help="CL 损失权重。",
    )
    p.add_argument(
        "--lambda-rank",
        type=float,
        default=0.2,
        help="pairwise rank 损失权重。",
    )
    p.add_argument(
        "--top-spend-loss-lambda",
        type=float,
        default=0.0,
        help="高消费命中约束权重：对每个学生的最高消费类别施加 listwise CE 监督。",
    )
    return p.parse_args()


ARGS = parse_args()
ARTIFACT_PREFIX = ARGS.artifact_prefix
POP_DEBIAS_BETA = float(ARGS.pop_debias_beta)
POP_DEBIAS_ALPHA = float(ARGS.pop_debias_alpha)
POP_DEBIAS_F = str(ARGS.pop_debias_f) if POP_DEBIAS_BETA > 0 else "none"
POP_RANK_REG_LAMBDA = float(ARGS.pop_rank_reg_lambda) if POP_DEBIAS_BETA > 0 else 0.0
POP_RANK_REG_TAU = max(float(ARGS.pop_rank_reg_tau), 1e-3)
REW_POP_POS = float(ARGS.pop_reweight_pop_pos) if POP_DEBIAS_BETA > 0 else 1.0
REW_RARE_POS = float(ARGS.pop_reweight_rare_pos) if POP_DEBIAS_BETA > 0 else 1.0
USE_USER_RATIO_FEATURES = bool(ARGS.use_user_ratio_features)
USE_PROFILE_AGG_FEATURES = bool(ARGS.use_profile_agg_features)
SOFT_LABEL_LAMBDA = float(ARGS.soft_label_lambda)
SOFT_LABEL_TEMPERATURE = max(float(ARGS.soft_label_temperature), 1e-3)
SOFT_LABEL_POS_MASS = min(max(float(ARGS.soft_label_pos_mass), 0.5), 0.99)
USER_DIV_REG_LAMBDA = float(ARGS.user_div_reg_lambda)
USE_GROUP_PRIOR_FEATURES = bool(ARGS.use_group_prior_features)
GROUP_PRIOR_ALPHA = float(ARGS.group_prior_alpha)
LAMBDA_CL = float(ARGS.lambda_cl)
LAMBDA_RANK = float(ARGS.lambda_rank)
TOP_SPEND_LOSS_LAMBDA = float(ARGS.top_spend_loss_lambda)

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

def add_profile_agg_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["monthly_income_log"] = np.log1p(out["monthly_income"].clip(lower=0.0))
    out["aid_income_ratio"] = out["financial_aid"] / (out["monthly_income"].clip(lower=0.0) + 1.0)
    out["age_income_interact"] = out["age"] * out["monthly_income_log"]
    out["tier_abs_sum"] = out["food_consumption_tier"].abs() + out["transport_consumption_tier"].abs()
    out["tier_gap"] = out["food_consumption_tier"] - out["transport_consumption_tier"]
    return out


GROUP_PRIOR_KEYS = ["major", "year_in_school", "gender", "preferred_payment_method"]


def build_group_prior_tables(
    all_user_features: pd.DataFrame,
    train_user_ids: np.ndarray,
    alpha: float,
) -> tuple[list[str], dict[str, list[float]], list[float]]:
    prior_cols = [f"gp_{c}" for c in RECOMMENDATION_ITEM_COLS]
    train_users = all_user_features[all_user_features["student_id"].isin(train_user_ids)].copy()
    spend = train_users[[f"{c}_spend" for c in RECOMMENDATION_ITEM_COLS]].to_numpy(dtype=np.float64)
    denom = np.clip(spend.sum(axis=1, keepdims=True), 1e-6, None)
    ratio = spend / denom
    ratio_df = pd.DataFrame(ratio, columns=prior_cols, index=train_users.index)
    train_users = pd.concat([train_users, ratio_df], axis=1)
    global_prior = ratio_df.mean(axis=0).to_numpy(dtype=np.float64)

    grp = train_users.groupby(GROUP_PRIOR_KEYS, dropna=False)
    mean_df = grp[prior_cols].mean()
    cnt = grp.size()
    smoothed = (mean_df.mul(cnt, axis=0) + alpha * global_prior) / (cnt + alpha).values.reshape(-1, 1)
    lookup = {"||".join(map(str, idx)): row.astype(float).tolist() for idx, row in smoothed.iterrows()}
    return prior_cols, lookup, global_prior.astype(float).tolist()


def attach_group_prior_features(
    user_df: pd.DataFrame,
    prior_cols: list[str],
    lookup: dict[str, list[float]],
    global_prior: list[float],
) -> pd.DataFrame:
    out = user_df.copy()
    keys = out[GROUP_PRIOR_KEYS].astype(str).agg("||".join, axis=1).tolist()
    vec = np.array([lookup.get(k, global_prior) for k in keys], dtype=np.float64)
    for i, c in enumerate(prior_cols):
        out[c] = vec[:, i]
    return out

# =========================
# 特征列定义
# =========================
USER_RATIO_COLS = [f"{c}_ratio" for c in RECOMMENDATION_ITEM_COLS]
REC_SPEND_COLS = [f"{c}_spend" for c in RECOMMENDATION_ITEM_COLS]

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
# 训练内部会用到六类 spend 计算高消费命中约束，不进入用户塔输入。
safe_user_cols = safe_user_cols + REC_SPEND_COLS
if USE_USER_RATIO_FEATURES:
    safe_user_cols = safe_user_cols + USER_RATIO_COLS
PROFILE_AGG_COLS = []
if USE_PROFILE_AGG_FEATURES:
    PROFILE_AGG_COLS = [
        "monthly_income_log",
        "aid_income_ratio",
        "age_income_interact",
        "tier_abs_sum",
        "tier_gap",
    ]
    safe_user_cols = safe_user_cols + PROFILE_AGG_COLS
GROUP_PRIOR_COLS: list[str] = []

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
if USE_USER_RATIO_FEATURES:
    user_num_cols = user_num_cols + USER_RATIO_COLS
if USE_PROFILE_AGG_FEATURES:
    user_num_cols = user_num_cols + PROFILE_AGG_COLS
if USE_GROUP_PRIOR_FEATURES:
    GROUP_PRIOR_COLS = [f"gp_{c}" for c in RECOMMENDATION_ITEM_COLS]
    user_num_cols = user_num_cols + GROUP_PRIOR_COLS
    safe_user_cols = safe_user_cols + GROUP_PRIOR_COLS

# item 直接使用原始 item_id，不做二次编码
item_cat_cols = ["item_id"]

# 见 05_train_twotower.py：物品侧仅 item_id 嵌入，不用全样本汇总数值特征。
item_num_cols = []

target_col = "label"

if USE_PROFILE_AGG_FEATURES:
    user_features = add_profile_agg_features(user_features)
group_prior_lookup: dict[str, list[float]] = {}
group_prior_global: list[float] = []
if USE_GROUP_PRIOR_FEATURES:
    gp_cols, group_prior_lookup, group_prior_global = build_group_prior_tables(
        user_features, train_df["student_id"].unique(), GROUP_PRIOR_ALPHA
    )
    GROUP_PRIOR_COLS = gp_cols
    user_features = attach_group_prior_features(user_features, GROUP_PRIOR_COLS, group_prior_lookup, group_prior_global)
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
if USE_USER_RATIO_FEATURES:
    for c in USER_RATIO_COLS:
        user_model[c] = user_model[c].clip(0.0, 1.0)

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


def user_soft_targets_from_group(g: pd.DataFrame, temperature: float) -> np.ndarray:
    labels = g.sort_values("item_id")[target_col].to_numpy(dtype=np.float64)
    pos = labels > 0.5
    neg = ~pos
    out = np.zeros_like(labels, dtype=np.float64)
    if pos.any():
        out[pos] = SOFT_LABEL_POS_MASS / float(pos.sum())
    if neg.any():
        out[neg] = (1.0 - SOFT_LABEL_POS_MASS) / float(neg.sum())
    return out.astype(np.float32)


ITEM_POP_P = smoothed_item_positive_rates(train_model, item_vocab_size, POP_DEBIAS_ALPHA)
ITEM_POP_P_TORCH = torch.tensor(ITEM_POP_P, dtype=torch.float32, device=DEVICE)

POP_TOP3_NP = np.argsort(-ITEM_POP_P)[:3]
V_MASS = torch.zeros(item_vocab_size, dtype=torch.float32, device=DEVICE)
if len(POP_TOP3_NP) > 0:
    V_MASS[
        torch.tensor(POP_TOP3_NP.astype(np.int64), device=DEVICE, dtype=torch.long)
    ] = 1.0 / float(len(POP_TOP3_NP))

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
    "train_pop_debias_f": POP_DEBIAS_F,
    "group_prior_feature_cols": GROUP_PRIOR_COLS,
    "group_prior_keys": GROUP_PRIOR_KEYS if USE_GROUP_PRIOR_FEATURES else [],
    "group_prior_lookup": group_prior_lookup if USE_GROUP_PRIOR_FEATURES else {},
    "group_prior_global": group_prior_global if USE_GROUP_PRIOR_FEATURES else [],
}
with open(os.path.join(MODEL_DIR, f"{ARTIFACT_PREFIX}_preprocess.pkl"), "wb") as f:
    pickle.dump(_preprocess_payload, f)

print(
    f"\n[pop-debias] beta={POP_DEBIAS_BETA}, f={POP_DEBIAS_F}, alpha={POP_DEBIAS_ALPHA}, "
    f"rank_reg_lambda={POP_RANK_REG_LAMBDA}, reweight_pop/rare_pos={REW_POP_POS}/{REW_RARE_POS}, "
    f"use_profile_agg={USE_PROFILE_AGG_FEATURES}, soft_label_lambda={SOFT_LABEL_LAMBDA}, "
    f"use_group_prior={USE_GROUP_PRIOR_FEATURES}, group_prior_alpha={GROUP_PRIOR_ALPHA}, "
    f"soft_pos_mass={SOFT_LABEL_POS_MASS}, "
    f"user_div_reg_lambda={USER_DIV_REG_LAMBDA}, top_spend_lambda={TOP_SPEND_LOSS_LAMBDA}, "
    f"pop_top3_item_ids={POP_TOP3_NP.tolist()}, "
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
                    "soft_labels": user_soft_targets_from_group(g, SOFT_LABEL_TEMPERATURE),
                    "top_spend_idx": int(np.argmax(row0[REC_SPEND_COLS].values.astype(np.float32))),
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
            "soft_labels": torch.tensor(s["soft_labels"], dtype=torch.float32),
            "top_spend_idx": torch.tensor(s["top_spend_idx"], dtype=torch.long),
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

MARGIN = 0.2
# 无占比时加强「正类 logit 高于负类」的显式排序约束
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


def ranking_diversity(df: pd.DataFrame, score_col: str, k: int = 3) -> dict:
    pats = []
    for _, g in df.groupby("student_id"):
        order = g.sort_values(score_col, ascending=False)["item_id"].astype(int).tolist()[:k]
        pats.append(tuple(order))
    if not pats:
        return {"unique_topk_patterns": 0, "most_common_topk_fraction": 0.0}
    vc = pd.Series(pats).value_counts(normalize=True)
    return {
        "unique_topk_patterns": int(vc.shape[0]),
        "most_common_topk_fraction": float(vc.iloc[0]),
    }


def top_spend_hit_rate(df: pd.DataFrame, score_col: str, k: int = 3) -> float:
    hits = []
    for _, g in df.groupby("student_id"):
        topk_ids = set(g.sort_values(score_col, ascending=False).head(k)["item_id"].astype(int).tolist())
        row0 = g.iloc[0]
        spend_vec = row0[REC_SPEND_COLS].to_numpy(dtype=np.float64)
        tgt = int(np.argmax(spend_vec))
        hits.append(1.0 if tgt in topk_ids else 0.0)
    return float(np.mean(hits)) if hits else 0.0

def apply_train_pop_debias_logits(logits: torch.Tensor, item_cat: torch.Tensor) -> torch.Tensor:
    if POP_DEBIAS_BETA == 0.0:
        return logits
    orig = logits.shape
    logits_flat = logits.reshape(-1)
    idx = item_cat.long().reshape(-1)
    p_sel = ITEM_POP_P_TORCH[idx]
    f_p = transform_torch(p_sel, POP_DEBIAS_F)
    bias = POP_DEBIAS_BETA * f_p
    return (logits_flat - bias).reshape(orig)


def user_diversity_regularizer(user_vec: torch.Tensor) -> torch.Tensor:
    if user_vec.shape[0] < 2:
        return user_vec.new_tensor(0.0)
    u = F.normalize(user_vec, dim=-1)
    sim = torch.matmul(u, u.T)
    eye = torch.eye(sim.shape[0], device=sim.device, dtype=sim.dtype)
    off = sim - eye
    return (off.pow(2).sum() / (off.numel() - off.shape[0]))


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
    total_pop_reg = 0.0
    total_soft = 0.0
    total_udiv = 0.0
    total_topspend = 0.0

    for batch in train_loader:
        user_cat = batch["user_cat"].to(DEVICE)
        user_num = batch["user_num"].to(DEVICE)
        item_cat = batch["item_cat"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        soft_labels = batch["soft_labels"].to(DEVICE)
        top_spend_idx = batch["top_spend_idx"].to(DEVICE)

        B, K = item_cat.shape
        optimizer.zero_grad()

        user_vec = model.encode_user(user_cat, user_num)
        ic = item_cat.reshape(B * K, 1)
        item_num_flat = torch.empty(B * K, 0, device=DEVICE, dtype=torch.float32)
        item_vec = model.encode_item(ic, item_num_flat)
        logits_raw = (user_vec.unsqueeze(1) * item_vec.view(B, K, -1)).sum(dim=-1)
        logits = apply_train_pop_debias_logits(logits_raw, item_cat)

        if POP_DEBIAS_BETA > 0.0 and (REW_POP_POS != 1.0 or REW_RARE_POS != 1.0):
            iid = item_cat
            in_pop = torch.zeros(B, K, device=DEVICE, dtype=torch.bool)
            for pid in POP_TOP3_NP:
                in_pop |= iid == int(pid)
            mask_pos = labels > 0.5
            w = torch.ones(B, K, device=DEVICE)
            w = torch.where(mask_pos & in_pop, w * REW_POP_POS, w)
            w = torch.where(mask_pos & (~in_pop), w * REW_RARE_POS, w)
            bce = F.binary_cross_entropy_with_logits(logits, labels, weight=w)
        else:
            bce = F.binary_cross_entropy_with_logits(logits, labels)

        soft_loss = logits.new_tensor(0.0)
        if SOFT_LABEL_LAMBDA > 0.0:
            log_q = F.log_softmax(logits / SOFT_LABEL_TEMPERATURE, dim=-1)
            soft_t = soft_labels / soft_labels.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            soft_loss = -(soft_t * log_q).sum(dim=-1).mean()

        top_spend_loss = logits.new_tensor(0.0)
        if TOP_SPEND_LOSS_LAMBDA > 0.0:
            top_spend_loss = F.cross_entropy(logits, top_spend_idx)

        pop_reg = logits.new_tensor(0.0)
        if POP_DEBIAS_BETA > 0.0 and POP_RANK_REG_LAMBDA > 0.0:
            # 可微代理：最小化 softmax(logits/τ) 与「均匀压在全局热门 Top-3」的逐槽质量点积，
            # 等价于惩罚排序与热门 Top-K 过度一致（文档中的 Jaccard/Kendall 的软近似）。
            v_row = V_MASS[iid]
            q = F.softmax(logits / POP_RANK_REG_TAU, dim=-1)
            pop_reg = (q * v_row).sum(dim=-1).mean()

        udiv = logits.new_tensor(0.0)
        if USER_DIV_REG_LAMBDA > 0.0:
            udiv = user_diversity_regularizer(user_vec)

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

        loss = (
            bce
            + SOFT_LABEL_LAMBDA * soft_loss
            + TOP_SPEND_LOSS_LAMBDA * top_spend_loss
            + LAMBDA_RANK * rank_loss
            + LAMBDA_CL * cl_loss
            + POP_RANK_REG_LAMBDA * pop_reg
            + USER_DIV_REG_LAMBDA * udiv
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_bce += bce.item()
        total_cl += cl_loss.item()
        total_rank += rank_loss.item()
        total_pop_reg += float(pop_reg.detach().item())
        total_soft += float(soft_loss.detach().item())
        total_udiv += float(udiv.detach().item())
        total_topspend += float(top_spend_loss.detach().item())

    avg_loss = total_loss / len(train_loader)
    avg_bce = total_bce / len(train_loader)
    avg_cl = total_cl / len(train_loader)
    avg_rank = total_rank / len(train_loader)
    avg_pop_reg = total_pop_reg / len(train_loader)
    avg_soft = total_soft / len(train_loader)
    avg_udiv = total_udiv / len(train_loader)
    avg_topspend = total_topspend / len(train_loader)

    val_metrics, _ = evaluate_all(model, val_model, val_loader, name=f"VAL Epoch {epoch}", k=3)

    if val_metrics["NDCG@3"] > best_val_ndcg:
        best_val_ndcg = val_metrics["NDCG@3"]
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch

    print(
        f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f} | BCE: {avg_bce:.4f} | "
        f"Soft: {avg_soft:.4f} | TopSpend: {avg_topspend:.4f} | Rank: {avg_rank:.4f} | CL: {avg_cl:.4f} | "
        f"PopReg: {avg_pop_reg:.4f} | UDiv: {avg_udiv:.4f}"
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
    "pop_debias_f": POP_DEBIAS_F,
    "pop_rank_reg_lambda": POP_RANK_REG_LAMBDA,
    "pop_rank_reg_tau": POP_RANK_REG_TAU,
    "pop_reweight_pop_pos": REW_POP_POS,
    "pop_reweight_rare_pos": REW_RARE_POS,
    "soft_label_lambda": SOFT_LABEL_LAMBDA,
    "soft_label_temperature": SOFT_LABEL_TEMPERATURE,
    "soft_label_pos_mass": SOFT_LABEL_POS_MASS,
    "user_div_reg_lambda": USER_DIV_REG_LAMBDA,
    "top_spend_loss_lambda": TOP_SPEND_LOSS_LAMBDA,
    "uses_group_prior_features": USE_GROUP_PRIOR_FEATURES,
    "group_prior_alpha": GROUP_PRIOR_ALPHA,
    "item_pop_p_train": ITEM_POP_P.tolist(),
    "emb_dim": 8,
    "tower_dim": 32,
    "training": "listwise_bce_pairwise_rank_hinge_plus_mean_sim_cl_plus_pop_debias_b_triple",
    "uses_user_ratio_features": USE_USER_RATIO_FEATURES,
    "uses_profile_agg_features": USE_PROFILE_AGG_FEATURES,
    "ranking_diversity_val": ranking_diversity(val_pred_df, "twotower_cl_score", k=3),
    "ranking_diversity_test": ranking_diversity(test_pred_df, "twotower_cl_score", k=3),
    "top_spend_hit_rate_val": top_spend_hit_rate(val_pred_df, "twotower_cl_score", k=3),
    "top_spend_hit_rate_test": top_spend_hit_rate(test_pred_df, "twotower_cl_score", k=3),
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