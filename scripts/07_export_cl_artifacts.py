"""
将 Two-Tower + CL 训练产物导出为 deploy/artifacts/ 下的可部署文件。

前置：已训练并生成 models/twotower_cl.pt 与 models/twotower_cl_preprocess.pkl

用法（在项目根目录）:
    python scripts/07_export_cl_artifacts.py
"""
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

from recommend.twotower_cl import TwoTowerCL

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "output" / "metrics"

DEPLOY_ARTIFACTS = ROOT / "deploy" / "artifacts"
DEPLOY_META = ROOT / "deploy" / "meta"
DEPLOY_SAMPLES = ROOT / "deploy" / "samples"

# 与 02_build_dataset.py / item_features 一致
CATEGORY_NAMES = [
    "food",
    "transportation",
    "books_supplies",
    "entertainment",
    "personal_care",
    "technology",
    "health_wellness",
    "miscellaneous",
]


def ensure_dirs():
    DEPLOY_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DEPLOY_META.mkdir(parents=True, exist_ok=True)
    DEPLOY_SAMPLES.mkdir(parents=True, exist_ok=True)


def require_models():
    pt = MODELS_DIR / "twotower_cl.pt"
    pkl = MODELS_DIR / "twotower_cl_preprocess.pkl"
    if not pt.is_file():
        raise FileNotFoundError(f"缺少 {pt}，请先运行 scripts/06_train_twotower_cl.py")
    if not pkl.is_file():
        raise FileNotFoundError(f"缺少 {pkl}，请先运行 scripts/06_train_twotower_cl.py")


def load_preprocess():
    path = MODELS_DIR / "twotower_cl_preprocess.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def copy_model_and_preprocess():
    shutil.copy2(MODELS_DIR / "twotower_cl.pt", DEPLOY_ARTIFACTS / "final_twotower_cl.pt")
    shutil.copy2(
        MODELS_DIR / "twotower_cl_preprocess.pkl",
        DEPLOY_ARTIFACTS / "final_preprocess.pkl",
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
    for name in [
        "baseline_metrics.json",
        "twotower_metrics.json",
        "twotower_cl_metrics.json",
    ]:
        path = OUTPUT_DIR / name
        if path.exists():
            with open(path, encoding="utf-8") as f:
                metrics[name.replace(".json", "")] = json.load(f)
    with open(DEPLOY_ARTIFACTS / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def export_popular_scores():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    item_pop = train_df.groupby("item_id")["label"].mean().to_dict()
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
    sample_df = user_df.head(5)
    sample_users = sample_df.to_dict(orient="records")
    for row in sample_users:
        for k, v in row.items():
            if hasattr(v, "item"):
                row[k] = v.item()
            elif isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
                row[k] = None
    with open(DEPLOY_SAMPLES / "sample_users.json", "w", encoding="utf-8") as f:
        json.dump(sample_users, f, ensure_ascii=False, indent=2)


def build_model_and_load_ckpt(preprocess):
    vocabs = preprocess["vocabs"]
    user_cat_cols = preprocess["user_cat_cols"]
    user_num_cols = preprocess["user_num_cols"]
    item_num_cols = preprocess["item_num_cols"]

    user_vocab_sizes = [len(vocabs[col]) for col in user_cat_cols]
    item_vocab_size = len(CATEGORY_NAMES)

    ckpt_path = MODELS_DIR / "twotower_cl.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = TwoTowerCL(
        user_vocab_sizes=user_vocab_sizes,
        item_vocab_size=item_vocab_size,
        user_num_dim=len(user_num_cols),
        item_num_dim=len(item_num_cols),
        emb_dim=4,
        tower_dim=16,
    )
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    return model


def build_item_tensors(preprocess):
    """按训练时方式：item 数值列用保存的 item_scaler 变换。"""
    item_scaler = preprocess["item_scaler"]
    item_num_cols = preprocess["item_num_cols"]
    item_cat_cols = preprocess["item_cat_cols"]

    item_df = pd.read_csv(DATA_DIR / "item_features.csv")
    item_df = item_df.sort_values("item_id").reset_index(drop=True)
    for col in item_num_cols:
        item_df[col] = item_df[col].astype(float)

    scaled = item_scaler.transform(item_df[item_num_cols])
    item_df_scaled = item_df.copy()
    item_df_scaled[item_num_cols] = scaled

    rows = []
    for _, row in item_df_scaled.iterrows():
        iid = int(row["item_id"])
        item_cat = np.array([[iid]], dtype=np.int64)
        item_num = row[item_num_cols].values.astype(np.float32)
        rows.append((iid, item_cat, item_num))

    return rows, item_df


def export_item_embeddings(preprocess):
    model = build_model_and_load_ckpt(preprocess)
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

    assert emb.shape[0] == len(CATEGORY_NAMES), f"期望 8 行，得到 {emb.shape}"

    np.save(DEPLOY_ARTIFACTS / "item_embeddings.npy", emb)

    meta_lines = [
        f"shape: {emb.shape}",
        f"item_order (row i): {[r[0] for r in rows]}",
        f"names: {item_df['item_name'].tolist()}",
    ]
    with open(DEPLOY_ARTIFACTS / "item_embeddings_meta.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(meta_lines))


def export_model_meta():
    meta = {
        "model_name": "Two-Tower + Contrastive Learning",
        "checkpoint": "final_twotower_cl.pt",
        "preprocess": "final_preprocess.pkl",
        "item_embeddings": "item_embeddings.npy",
        "tower_dim": 16,
        "field_embedding_dim": 4,
        "topk_default": 3,
    }

    cl_metrics_path = OUTPUT_DIR / "twotower_cl_metrics.json"
    if cl_metrics_path.exists():
        with open(cl_metrics_path, encoding="utf-8") as f:
            cl_metrics = json.load(f)
        for key in ["best_epoch", "lambda_cl", "margin"]:
            if key in cl_metrics:
                meta[key] = cl_metrics[key]

    with open(DEPLOY_ARTIFACTS / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    import os

    os.chdir(ROOT)
    ensure_dirs()
    require_models()

    preprocess = load_preprocess()

    copy_model_and_preprocess()
    export_feature_schema(preprocess)
    export_category_mapping()
    export_metrics_summary()
    export_popular_scores()
    export_sample_users()
    export_model_meta()
    export_item_embeddings(preprocess)

    print("导出完成：")
    print(f"  {DEPLOY_ARTIFACTS}")
    print(f"  {DEPLOY_SAMPLES}")


if __name__ == "__main__":
    main()
