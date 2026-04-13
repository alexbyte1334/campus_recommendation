"""
将 **Two-Tower + CL + RE** 训练产物导出为 deploy/artifacts/（与对比用无 RE 基线文件彻底分割）。

网页 / DeployPredictor **仅**读取：
  final_twotower_cl_re.pt, final_preprocess_re.pkl, item_embeddings_re.npy

无 RE 基线（twotower_cl）只应留在 models/ 与 metrics JSON 中做实验对比，勿覆盖上述 RE 部署文件。

用法（在项目根目录）:
    python scripts/06_train_twotower_cl_re.py
    python scripts/07_export_cl_artifacts.py   # 默认从 models/twotower_cl_re.* 导出
"""
import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommend.rec_items import RECOMMENDATION_ITEM_COLS
from recommend.twotower_cl import TwoTowerCL
from recommend.baseline_popularity import item_label_rate_smoothed

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "output" / "metrics"

DEPLOY_ARTIFACTS = ROOT / "deploy" / "artifacts"
DEPLOY_SAMPLES = ROOT / "deploy" / "samples"

# 与 02_build_dataset.py / item_features 一致（不含餐饮、交通）
CATEGORY_NAMES = list(RECOMMENDATION_ITEM_COLS)

# 与 recommend/deploy_predictor.py 一致（线上仅加载 RE 文件名）
DEPLOY_CKPT_RE = "final_twotower_cl_re.pt"
DEPLOY_PREPROCESS_RE = "final_preprocess_re.pkl"
DEPLOY_EMB_RE = "item_embeddings_re.npy"


def parse_export_args():
    p = argparse.ArgumentParser(description="导出 RE 模型到 deploy/artifacts（专用文件名 *_re）")
    p.add_argument(
        "--deploy-prefix",
        default="twotower_cl_re",
        help="models 目录下权重前缀，必须为 twotower_cl_re（新模型）；基线 twotower_cl 不得用于本导出",
    )
    return p.parse_args()


def ensure_dirs():
    DEPLOY_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DEPLOY_SAMPLES.mkdir(parents=True, exist_ok=True)


def require_models(prefix: str):
    if prefix != "twotower_cl_re":
        raise ValueError(
            f"部署仅支持 RE 模型前缀 twotower_cl_re，收到 {prefix!r}。"
            "无 RE 基线请保留在 models/twotower_cl.* 仅作对比，勿用本脚本覆盖线上 RE 文件。"
        )
    pt = MODELS_DIR / f"{prefix}.pt"
    pkl = MODELS_DIR / f"{prefix}_preprocess.pkl"
    if not pt.is_file():
        raise FileNotFoundError(
            f"缺少 {pt}，请先运行 scripts/06_train_twotower_cl_re.py "
            f"或 python scripts/06_train_twotower_cl.py --artifact-prefix {prefix} --pop-debias-beta 0.9"
        )
    if not pkl.is_file():
        raise FileNotFoundError(
            f"缺少 {pkl}，请先训练 RE 模型（见上）。"
        )


def load_preprocess(prefix: str):
    path = MODELS_DIR / f"{prefix}_preprocess.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def copy_model_and_preprocess(prefix: str):
    shutil.copy2(MODELS_DIR / f"{prefix}.pt", DEPLOY_ARTIFACTS / DEPLOY_CKPT_RE)
    shutil.copy2(
        MODELS_DIR / f"{prefix}_preprocess.pkl",
        DEPLOY_ARTIFACTS / DEPLOY_PREPROCESS_RE,
    )


def export_category_mapping():
    item2id = {name: i for i, name in enumerate(CATEGORY_NAMES)}
    id2item = {str(i): name for name, i in item2id.items()}
    payload = {
        "item2id": item2id,
        "id2item": id2item,
        "by_id": {i: name for name, i in item2id.items()},
    }
    with open(DEPLOY_ARTIFACTS / "category_mapping.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def export_feature_schema(preprocess):
    """与训练脚本字段一致；api_field_aliases 供前端/接口映射用。"""
    user_cat = preprocess["user_cat_cols"]
    user_num = preprocess["user_num_cols"]
    item_cat = preprocess["item_cat_cols"]
    item_num = preprocess["item_num_cols"]
    feature_schema = {
        "user_categorical_columns": user_cat,
        "user_numeric_columns": user_num,
        "item_categorical_columns": item_cat,
        "item_numeric_columns": item_num,
        "user_feature_columns": user_cat + user_num,
        "feature_columns": user_cat + user_num,
        "numeric_columns": user_num,
        "categorical_columns": user_cat,
        "api_field_aliases": {
            "year": "year_in_school",
            "scholarship": "financial_aid",
            "payment_method": "preferred_payment_method",
            "total_spending": "total_spend_all",
            "rigid_spending": "rigid_spend",
            "recommendable_spending": "rec_spend",
        },
        "preprocess_pickle_keys": list(preprocess.keys()),
    }
    with open(DEPLOY_ARTIFACTS / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(feature_schema, f, ensure_ascii=False, indent=2)


def export_metrics_summary():
    metrics = {}
    names = [
        "baseline_metrics.json",
        "twotower_metrics.json",
        "twotower_cl_metrics.json",
        "twotower_cl_re_metrics.json",
    ]
    for name in names:
        path = OUTPUT_DIR / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                metrics[name.replace(".json", "")] = json.load(f)
    with open(DEPLOY_ARTIFACTS / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def export_popular_scores():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    alpha = 5.0
    baseline_metrics_path = OUTPUT_DIR / "baseline_metrics.json"
    if baseline_metrics_path.is_file():
        with open(baseline_metrics_path, encoding="utf-8") as f:
            b = json.load(f)
        alpha = float(b.get("config", {}).get("popular_smoothing_alpha", alpha))
    # 线上「热门」用全训练集估计 p；04 里 Popular 基线若用了子集，与此处可不一致（见 baseline_metrics config）
    item_pop = item_label_rate_smoothed(train_df, alpha=alpha)
    items = pd.read_csv(DATA_DIR / "item_features.csv")
    id_to_name = dict(zip(items["item_id"].astype(int), items["item_name"]))
    by_id = {str(int(k)): float(v) for k, v in item_pop.items()}
    by_name = {id_to_name[int(k)]: float(item_pop[k]) for k in item_pop if int(k) in id_to_name}
    sorted_items = sorted(
        [{"item_id": int(k), "name": id_to_name.get(int(k), ""), "score": float(v)} for k, v in item_pop.items()],
        key=lambda x: -x["score"],
    )
    payload = {
        "item_id_to_popularity": by_id,
        "category_to_popularity": by_name,
        "sorted_by_score": sorted_items,
        "baseline_metrics_file": "metrics_summary.json 内 baseline_metrics 字段",
    }
    with open(DEPLOY_ARTIFACTS / "popular_scores.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def export_sample_users():
    user_df = pd.read_csv(DATA_DIR / "user_features.csv")
    # 演示页下拉样本采用分层抽样，而非 head(n)。
    # 目标：尽量覆盖不同 major / year / gender，避免前几项样例过于相似导致推荐展示同质化。
    n = min(15, len(user_df))
    if n == 0:
        sample_df = user_df
    else:
        df = user_df.copy()
        # income tertile: 0/1/2
        try:
            df["_income_bin"] = pd.qcut(
                df["monthly_income"].rank(method="first"),
                q=3,
                labels=False,
                duplicates="drop",
            ).astype(int)
        except Exception:
            df["_income_bin"] = 0
        df["_strata"] = (
            df["major"].astype(str)
            + "||"
            + df["year_in_school"].astype(str)
            + "||"
            + df["gender"].astype(str)
            + "||"
            + df["_income_bin"].astype(str)
        )
        # 每个 strata 先拿 1 个，再按 student_id 顺序补齐到 n，保证可复现。
        firsts = (
            df.sort_values("student_id")
            .groupby("_strata", sort=True, as_index=False)
            .head(1)
            .sort_values("student_id")
        )
        picked_ids = firsts["student_id"].tolist()
        if len(picked_ids) < n:
            rest_ids = df.loc[~df["student_id"].isin(picked_ids), "student_id"].sort_values().tolist()
            picked_ids.extend(rest_ids[: n - len(picked_ids)])
        picked_ids = picked_ids[:n]
        sample_df = (
            df[df["student_id"].isin(picked_ids)]
            .assign(_ord=lambda x: x["student_id"].map({sid: i for i, sid in enumerate(picked_ids)}))
            .sort_values("_ord")
            .drop(columns=["_income_bin", "_strata", "_ord"], errors="ignore")
        )
    sample_users = sample_df.to_dict(orient="records")
    for row in sample_users:
        for k, v in row.items():
            if hasattr(v, "item"):
                row[k] = v.item()
            elif isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                row[k] = None
    with open(DEPLOY_SAMPLES / "sample_users.json", "w", encoding="utf-8") as f:
        json.dump(sample_users, f, ensure_ascii=False, indent=2)


def build_model_and_load_ckpt(preprocess, prefix: str):
    vocabs = preprocess["vocabs"]
    user_cat_cols = preprocess["user_cat_cols"]
    user_num_cols = preprocess["user_num_cols"]
    item_num_cols = preprocess["item_num_cols"]
    emb_dim = int(preprocess.get("emb_dim", 4))
    tower_dim = int(preprocess.get("tower_dim", 16))

    user_vocab_sizes = [len(vocabs[col]) for col in user_cat_cols]
    item_vocab_size = len(CATEGORY_NAMES)

    ckpt_path = MODELS_DIR / f"{prefix}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = TwoTowerCL(
        user_vocab_sizes=user_vocab_sizes,
        item_vocab_size=item_vocab_size,
        user_num_dim=len(user_num_cols),
        item_num_dim=len(item_num_cols),
        emb_dim=emb_dim,
        tower_dim=tower_dim,
    )
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def build_item_tensors(preprocess):
    """按训练时方式：若有 item 数值列则用 item_scaler 变换；否则仅 item_id 嵌入。"""
    item_scaler = preprocess["item_scaler"]
    item_num_cols = preprocess["item_num_cols"]
    item_cat_cols = preprocess["item_cat_cols"]

    item_df = pd.read_csv(DATA_DIR / "item_features.csv")
    item_df = item_df.sort_values("item_id").reset_index(drop=True)
    if item_num_cols:
        for col in item_num_cols:
            item_df[col] = item_df[col].astype(float)
        scaled = item_scaler.transform(item_df[item_num_cols])
        item_df_scaled = item_df.copy()
        item_df_scaled[item_num_cols] = scaled
    else:
        item_df_scaled = item_df

    rows = []
    for _, row in item_df_scaled.iterrows():
        iid = int(row["item_id"])
        item_cat = np.array([[iid]], dtype=np.int64)
        item_num = (
            row[item_num_cols].values.astype(np.float32)
            if item_num_cols
            else np.empty(0, dtype=np.float32)
        )
        rows.append((iid, item_cat, item_num))

    return rows, item_df


def export_item_embeddings(preprocess, prefix: str):
    model = build_model_and_load_ckpt(preprocess, prefix)
    rows, item_df = build_item_tensors(preprocess)

    item_cat_batch = []
    item_num_batch = []
    for _iid, ic, inum in rows:
        item_cat_batch.append(ic[0])
        item_num_batch.append(inum)

    item_cat_t = torch.tensor(np.stack(item_cat_batch), dtype=torch.long)
    item_num_t = torch.tensor(np.stack(item_num_batch), dtype=torch.float32)

    with torch.no_grad():
        emb = model.encode_item(item_cat_t, item_num_t).cpu().numpy()

    assert emb.shape[0] == len(CATEGORY_NAMES), f"期望 {len(CATEGORY_NAMES)} 行，得到 {emb.shape}"

    np.save(DEPLOY_ARTIFACTS / DEPLOY_EMB_RE, emb)

    meta_lines = [
        f"shape: {emb.shape}",
        f"item_order (row i): {[r[0] for r in rows]}",
        f"names: {item_df['item_name'].tolist()}",
    ]
    with open(DEPLOY_ARTIFACTS / "item_embeddings_re_meta.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(meta_lines))


def export_model_meta(prefix: str):
    preprocess = load_preprocess(prefix)
    emb_dim = int(preprocess.get("emb_dim", 4))
    tower_dim = int(preprocess.get("tower_dim", 16))
    beta = float(preprocess.get("train_pop_debias_beta") or 0.0)
    name = "Two-Tower + CL + RE（训练期 popularity 校正）"
    meta = {
        "model_name": name,
        "deploy_variant": "twotower_cl_re",
        "checkpoint": DEPLOY_CKPT_RE,
        "preprocess": DEPLOY_PREPROCESS_RE,
        "item_embeddings": DEPLOY_EMB_RE,
        "tower_dim": tower_dim,
        "field_embedding_dim": emb_dim,
        "topk_default": 3,
        "num_items": len(CATEGORY_NAMES),
        "train_source_prefix": prefix,
        "train_pop_debias_beta": beta,
        "train_pop_debias_alpha": float(preprocess.get("train_pop_debias_alpha", 0.0) or 0.0),
        "train_pop_debias_f": str(preprocess.get("train_pop_debias_f") or "linear"),
    }

    cl_metrics_path = OUTPUT_DIR / f"{prefix}_metrics.json"
    if cl_metrics_path.exists():
        with open(cl_metrics_path, encoding="utf-8") as f:
            cl_metrics = json.load(f)
        for key in [
            "best_epoch",
            "lambda_cl",
            "margin",
            "emb_dim",
            "tower_dim",
            "pop_debias_beta",
            "pop_debias_alpha",
            "pop_debias_f",
            "pop_rank_reg_lambda",
            "pop_rank_reg_tau",
            "pop_reweight_pop_pos",
            "pop_reweight_rare_pos",
            "uses_user_ratio_features",
            "uses_profile_agg_features",
            "uses_group_prior_features",
            "group_prior_alpha",
            "soft_label_lambda",
            "soft_label_temperature",
            "soft_label_pos_mass",
            "user_div_reg_lambda",
            "top_spend_loss_lambda",
        ]:
            if key in cl_metrics:
                meta[key] = cl_metrics[key]

    with open(DEPLOY_ARTIFACTS / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    import os

    args = parse_export_args()
    prefix = args.deploy_prefix

    os.chdir(ROOT)
    ensure_dirs()
    require_models(prefix)

    preprocess = load_preprocess(prefix)

    copy_model_and_preprocess(prefix)
    export_feature_schema(preprocess)
    export_category_mapping()
    export_metrics_summary()
    export_popular_scores()
    export_sample_users()
    export_model_meta(prefix)
    export_item_embeddings(preprocess, prefix)

    print("导出完成：")
    print(f"  deploy_prefix={prefix}")
    print(f"  {DEPLOY_ARTIFACTS}")
    print(f"  {DEPLOY_SAMPLES}")


if __name__ == "__main__":
    main()
