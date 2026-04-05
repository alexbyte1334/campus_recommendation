"""
仅依赖 deploy/artifacts/ 下的部署文件做 Two-Tower + CL 用户向量推理与 Top-K 类别推荐。

与训练脚本一致：用户塔输出与预计算 item 向量做点积（同 forward 中 score）。
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from recommend.twotower_cl import TwoTowerCL


def _apply_api_aliases(payload: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    merged = dict(payload)
    for alias, canonical in aliases.items():
        if alias in merged and canonical not in merged:
            merged[canonical] = merged[alias]
    return merged


class DeployPredictor:
    """从 deploy/artifacts 加载权重、预处理与 item 向量，完成本地预测。"""

    def __init__(self, artifacts_dir: str | Path):
        self.root = Path(artifacts_dir).resolve()
        self.feature_schema: dict = {}
        self.category_mapping: dict = {}
        self.meta: dict = {}
        self.preprocess: dict = {}
        self.item_embeddings: np.ndarray = np.array([])
        self.model: TwoTowerCL | None = None
        self._device = torch.device("cpu")

        self._load_json("feature_schema.json", "feature_schema")
        self._load_json("category_mapping.json", "category_mapping")
        self._load_json("model_meta.json", "meta")

        pkl_path = self.root / "final_preprocess.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(f"缺少部署预处理文件: {pkl_path}")
        with open(pkl_path, "rb") as f:
            self.preprocess = pickle.load(f)

        emb_path = self.root / "item_embeddings.npy"
        if not emb_path.is_file():
            raise FileNotFoundError(f"缺少 item 向量: {emb_path}")
        self.item_embeddings = np.load(emb_path)
        if self.item_embeddings.ndim != 2:
            raise ValueError("item_embeddings.npy 应为二维 (num_items, dim)")

        self._build_model()
        ckpt_path = self.root / "final_twotower_cl.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"缺少模型权重: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self._device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

    def _load_json(self, name: str, attr: str) -> None:
        path = self.root / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少部署元数据: {path}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if attr == "feature_schema":
            self.feature_schema = data
        elif attr == "category_mapping":
            self.category_mapping = data
        elif attr == "meta":
            self.meta = data

    def _build_model(self) -> None:
        vocabs = self.preprocess["vocabs"]
        user_cat_cols = self.preprocess["user_cat_cols"]
        user_num_cols = self.preprocess["user_num_cols"]
        item_num_cols = self.preprocess["item_num_cols"]

        user_vocab_sizes = [len(vocabs[c]) for c in user_cat_cols]
        n_items = self.item_embeddings.shape[0]
        item_vocab_size = int(self.meta.get("num_items", n_items))
        if item_vocab_size < n_items:
            item_vocab_size = n_items

        emb_dim = int(self.meta.get("field_embedding_dim", 4))
        tower_dim = int(self.meta.get("tower_dim", 16))

        self.model = TwoTowerCL(
            user_vocab_sizes=user_vocab_sizes,
            item_vocab_size=item_vocab_size,
            user_num_dim=len(user_num_cols),
            item_num_dim=len(item_num_cols),
            emb_dim=emb_dim,
            tower_dim=tower_dim,
        ).to(self._device)

    def _user_dict_to_batch(self, user: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        aliases = self.feature_schema.get("api_field_aliases") or {}
        u = _apply_api_aliases(user, aliases)

        vocabs = self.preprocess["vocabs"]
        user_cat_cols = self.preprocess["user_cat_cols"]
        user_num_cols = self.preprocess["user_num_cols"]
        scaler = self.preprocess["user_scaler"]

        cat_ids: list[int] = []
        for col in user_cat_cols:
            if col not in u:
                raise KeyError(f"缺少用户类别特征: {col}")
            raw = u[col]
            key = str(raw) if raw is not None else ""
            vid = vocabs[col].get(key, 0)
            cat_ids.append(vid)

        num_row: list[float] = []
        for col in user_num_cols:
            if col not in u:
                raise KeyError(f"缺少用户数值特征: {col}")
            num_row.append(float(u[col]))

        num_scaled = scaler.transform(pd.DataFrame([num_row], columns=user_num_cols))

        user_cat = torch.tensor([cat_ids], dtype=torch.long, device=self._device)
        user_num = torch.tensor(num_scaled, dtype=torch.float32, device=self._device)
        return user_cat, user_num

    @torch.inference_mode()
    def predict_scores(self, user: dict[str, Any]) -> np.ndarray:
        """
        返回长度 8 的 logit 分数，下标与 item_id 0..7 及 item_embeddings 行一致。
        """
        if self.model is None:
            raise RuntimeError("模型未初始化")

        user_cat, user_num = self._user_dict_to_batch(user)
        user_vec = self.model.encode_user(user_cat, user_num)

        item_t = torch.tensor(self.item_embeddings, dtype=torch.float32, device=self._device)
        logits = torch.matmul(user_vec, item_t.T).squeeze(0)
        return logits.cpu().numpy()

    def predict_topk(
        self,
        user: dict[str, Any],
        k: int | None = None,
    ) -> dict[str, Any]:
        k = k if k is not None else int(self.meta.get("topk_default", 3))
        logits = self.predict_scores(user)
        probs = 1.0 / (1.0 + np.exp(-logits))

        id2item = self.category_mapping.get("id2item") or {}
        n = len(logits)
        order = np.argsort(-logits)[:k]

        topk = []
        for rank, idx in enumerate(order, start=1):
            iid = int(idx)
            name = id2item.get(str(iid), id2item.get(iid, f"item_{iid}"))
            topk.append(
                {
                    "rank": rank,
                    "item_id": iid,
                    "category": name,
                    "logit": float(logits[iid]),
                    "probability": float(probs[iid]),
                }
            )

        by_id = {str(i): float(logits[i]) for i in range(n)}
        by_id_prob = {str(i): float(probs[i]) for i in range(n)}

        return {
            "model_name": self.meta.get("model_name", "Two-Tower + CL"),
            "topk": topk,
            "logits_by_item_id": by_id,
            "probability_by_item_id": by_id_prob,
        }
