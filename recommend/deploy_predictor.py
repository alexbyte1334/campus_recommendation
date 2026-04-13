"""
仅依赖 deploy/artifacts/ 下的 **Two-Tower + CL + RE** 部署文件做推理（与对比用基线 CL 文件分割）。

加载：final_twotower_cl_re.pt、final_preprocess_re.pkl、item_embeddings_re.npy。
若 preprocess 含 train_pop_debias_beta / train_pop_debias_p，对 raw logit 做训练期一致的校正：logit -= β·f(p_i)，f∈{linear,log,logit}。
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from recommend.pop_debias import transform_torch
from recommend.rec_items import RECOMMENDATION_ITEM_COLS
from recommend.twotower_cl import TwoTowerCL

# 与 data / item_features 中推荐类顺序一致（item_id 0..n-1；不含餐饮、交通）
CATEGORY_NAMES: tuple[str, ...] = RECOMMENDATION_ITEM_COLS
RATIO_KEYS = tuple(f"{n}_ratio" for n in CATEGORY_NAMES)

# 线上仅 RE 模型；与对比基线权重文件名彻底分开
CKPT_RE = "final_twotower_cl_re.pt"
PREPROCESS_RE = "final_preprocess_re.pkl"
ITEM_EMB_RE = "item_embeddings_re.npy"


def _apply_api_aliases(payload: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    merged = dict(payload)
    for alias, canonical in aliases.items():
        if alias in merged and canonical not in merged:
            merged[canonical] = merged[alias]
    return merged


def _derive_numeric_feature(u: dict[str, Any], col: str) -> float | None:
    try:
        age = float(u.get("age"))
        inc = float(u.get("monthly_income"))
        aid = float(u.get("financial_aid"))
        ft = float(u.get("food_consumption_tier"))
        tt = float(u.get("transport_consumption_tier"))
    except (TypeError, ValueError):
        age = inc = aid = ft = tt = None
    if col == "monthly_income_log" and inc is not None:
        return float(np.log1p(max(inc, 0.0)))
    if col == "aid_income_ratio" and inc is not None and aid is not None:
        return float(aid / (max(inc, 0.0) + 1.0))
    if col == "age_income_interact" and age is not None and inc is not None:
        return float(age * np.log1p(max(inc, 0.0)))
    if col == "tier_abs_sum" and ft is not None and tt is not None:
        return float(abs(ft) + abs(tt))
    if col == "tier_gap" and ft is not None and tt is not None:
        return float(ft - tt)
    return None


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
        self._train_pop_debias_beta: float = 0.0
        self._train_pop_debias_p: np.ndarray | None = None
        self._train_pop_debias_f: str = "linear"

        self._load_json("feature_schema.json", "feature_schema")
        self._load_json("category_mapping.json", "category_mapping")
        self._load_json("model_meta.json", "meta")

        pkl_path = self.root / PREPROCESS_RE
        if not pkl_path.is_file():
            raise FileNotFoundError(
                f"缺少 RE 版预处理: {pkl_path}（请运行 07_export_cl_artifacts.py 导出 twotower_cl_re）"
            )
        with open(pkl_path, "rb") as f:
            self.preprocess = pickle.load(f)

        b = self.preprocess.get("train_pop_debias_beta")
        p = self.preprocess.get("train_pop_debias_p")
        if b is not None and float(b) != 0.0 and p is not None:
            self._train_pop_debias_beta = float(b)
            self._train_pop_debias_p = np.asarray(p, dtype=np.float64).reshape(-1)
            self._train_pop_debias_f = str(self.preprocess.get("train_pop_debias_f") or "linear")
        else:
            self._train_pop_debias_beta = 0.0
            self._train_pop_debias_p = None
            self._train_pop_debias_f = str(self.preprocess.get("train_pop_debias_f") or "none")

        emb_path = self.root / ITEM_EMB_RE
        if not emb_path.is_file():
            raise FileNotFoundError(f"缺少 RE 版 item 向量: {emb_path}")
        self.item_embeddings = np.load(emb_path)
        if self.item_embeddings.ndim != 2:
            raise ValueError(f"{ITEM_EMB_RE} 应为二维 (num_items, dim)")

        self._build_model()
        ckpt_path = self.root / CKPT_RE
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"缺少 RE 版模型权重: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self._device, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()

        pop_path = self.root / "popular_scores.json"
        self._pop_vec: np.ndarray | None = None
        if pop_path.is_file():
            with open(pop_path, encoding="utf-8") as f:
                pop_json = json.load(f)
            m = pop_json.get("item_id_to_popularity") or {}
            if m:
                n_pop = max(int(k) for k in m.keys()) + 1
                self._pop_vec = np.array([float(m.get(str(i), 0.0)) for i in range(n_pop)], dtype=np.float64)
            else:
                self._pop_vec = None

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
        gp_cols = self.preprocess.get("group_prior_feature_cols") or []
        gp_vals_by_col: dict[str, float] = {}
        if gp_cols:
            gp_keys = self.preprocess.get("group_prior_keys") or []
            gp_lookup = self.preprocess.get("group_prior_lookup") or {}
            gp_global = self.preprocess.get("group_prior_global") or [0.0] * len(gp_cols)
            key = "||".join(str(u.get(k, "")) for k in gp_keys)
            vals = gp_lookup.get(key, gp_global)
            gp_vals_by_col = {c: float(vals[i]) for i, c in enumerate(gp_cols)}
        for col in user_num_cols:
            if col not in u or u[col] is None:
                if col in gp_vals_by_col:
                    num_row.append(gp_vals_by_col[col])
                    continue
                derived = _derive_numeric_feature(u, col)
                if derived is not None:
                    num_row.append(derived)
                    continue
                if col.endswith("_ratio"):
                    # 无历史占比时：均匀先验，经与训练一致的 StandardScaler 变换
                    num_row.append(1.0 / 6.0)
                else:
                    raise KeyError(f"缺少用户数值特征: {col}")
            else:
                num_row.append(float(u[col]))

        num_scaled = scaler.transform(pd.DataFrame([num_row], columns=user_num_cols))

        user_cat = torch.tensor([cat_ids], dtype=torch.long, device=self._device)
        user_num = torch.tensor(num_scaled, dtype=torch.float32, device=self._device)
        return user_cat, user_num

    @torch.inference_mode()
    def predict_scores(self, user: dict[str, Any]) -> np.ndarray:
        """
        返回长度 num_items 的 logit 分数，下标与 item_id 及 item_embeddings 行一致。
        """
        if self.model is None:
            raise RuntimeError("模型未初始化")

        user_cat, user_num = self._user_dict_to_batch(user)
        user_vec = self.model.encode_user(user_cat, user_num)

        item_t = torch.tensor(self.item_embeddings, dtype=torch.float32, device=self._device)
        logits = torch.matmul(user_vec, item_t.T).squeeze(0)
        if self._train_pop_debias_p is not None and self._train_pop_debias_beta != 0.0:
            p_t = torch.tensor(self._train_pop_debias_p, dtype=torch.float32, device=self._device)
            n = min(logits.shape[0], p_t.shape[0])
            fp = transform_torch(p_t[:n], self._train_pop_debias_f)
            logits = logits.clone()
            logits[:n] = logits[:n] - self._train_pop_debias_beta * fp
        return logits.cpu().numpy()

    def _rows_from_order(
        self,
        order: np.ndarray,
        logits: np.ndarray,
        k: int,
        id2item: dict,
    ) -> list[dict[str, Any]]:
        probs = 1.0 / (1.0 + np.exp(-logits))
        rows = []
        for rank, idx in enumerate(order[:k], start=1):
            iid = int(idx)
            name = id2item.get(str(iid), id2item.get(iid, f"item_{iid}"))
            rows.append(
                {
                    "rank": rank,
                    "item_id": iid,
                    "category": name,
                    "logit": float(logits[iid]),
                    "probability": float(probs[iid]),
                }
            )
        return rows

    def _structure_topk_from_ratios(self, user: dict[str, Any], k: int) -> list[dict[str, Any]] | None:
        """由「六类可推荐项」消费占比直接排序得到的 Top-K（请求需带齐对应 *_ratio）。"""
        scores = []
        for i, rk in enumerate(RATIO_KEYS):
            if rk not in user or user[rk] is None:
                return None
            try:
                scores.append((float(user[rk]), i))
            except (TypeError, ValueError):
                return None
        scores.sort(reverse=True)
        id2item = self.category_mapping.get("id2item") or {}
        rows = []
        for rank, (ratio_val, iid) in enumerate(scores[:k], start=1):
            name = id2item.get(str(iid), CATEGORY_NAMES[iid])
            rows.append(
                {
                    "rank": rank,
                    "item_id": iid,
                    "category": name,
                    "source": "consumption_ratios",
                    "ratio": ratio_val,
                }
            )
        return rows

    def _popular_topk_indices(self, n: int) -> np.ndarray:
        """训练集全局热门（与 04_train_baseline 一致）。"""
        if self._pop_vec is None or len(self._pop_vec) < n:
            return np.argsort(-np.zeros(max(n, 1)))
        return np.argsort(-self._pop_vec[:n])

    def predict_topk(
        self,
        user: dict[str, Any],
        k: int | None = None,
        debiased_beta: float | None = None,
    ) -> dict[str, Any]:
        """
        debiased_beta: 对 logit 减去 beta * 全局热门度，突出「相对热门」的排序；
        默认 None 表示不算去偏列表；若未传 popularity 文件则忽略。
        """
        k = k if k is not None else int(self.meta.get("topk_default", 3))
        logits = self.predict_scores(user)
        probs = 1.0 / (1.0 + np.exp(-logits))

        id2item = self.category_mapping.get("id2item") or {}
        n = len(logits)
        order = np.argsort(-logits)

        topk = self._rows_from_order(order, logits, k, id2item)

        by_id = {str(i): float(logits[i]) for i in range(n)}
        by_id_prob = {str(i): float(probs[i]) for i in range(n)}

        out: dict[str, Any] = {
            "model_name": self.meta.get("model_name", "Two-Tower + CL + RE"),
            "topk": topk,
            "logits_by_item_id": by_id,
            "probability_by_item_id": by_id_prob,
        }
        out["online_inference"] = {
            "variant": self.meta.get("deploy_variant", "twotower_cl_re"),
            "checkpoint_file": CKPT_RE,
            "preprocess_file": PREPROCESS_RE,
            "item_embeddings_file": ITEM_EMB_RE,
            "train_pop_debias_beta": float(self._train_pop_debias_beta),
            "train_pop_debias_f": self._train_pop_debias_f,
            "train_pop_debias_alpha": float(self.preprocess.get("train_pop_debias_alpha", 0.0) or 0.0),
            "train_pop_debias_p": (
                self._train_pop_debias_p.tolist()
                if self._train_pop_debias_p is not None
                else None
            ),
            "note": "网页/API 仅加载 RE 版权重；无 RE 的 Two-Tower+CL 基线仅作实验对比（models/twotower_cl.pt），不参与此推理。",
        }

        # 全局热门 Top-K（训练集正样本比例，非模型分数）
        if self._pop_vec is not None:
            pop_order = self._popular_topk_indices(n)[:k]
            out["popular_topk"] = []
            for rank, idx in enumerate(pop_order, start=1):
                iid = int(idx)
                p = float(self._pop_vec[iid])
                name = id2item.get(str(iid), CATEGORY_NAMES[iid])
                out["popular_topk"].append(
                    {
                        "rank": rank,
                        "item_id": iid,
                        "category": name,
                        "train_popularity": p,
                    }
                )
        else:
            out["popular_topk"] = []

        # 仅由消费占比排序的「结构 Top-K」（需请求中带齐 *_ratio）
        st = self._structure_topk_from_ratios(user, k)
        if st is not None:
            out["structure_topk"] = st
        else:
            out["structure_topk"] = None

        # 去偏排序：削弱绝对热门项，便于观察相对热门的个性化
        beta_default = float(self.meta.get("debiased_beta_default", 2.0))
        beta = debiased_beta if debiased_beta is not None else beta_default
        out["debiased_beta_used"] = beta
        if self._pop_vec is not None:
            adj = logits - beta * self._pop_vec
            d_order = np.argsort(-adj)
            out["topk_debiased"] = self._rows_from_order(d_order, logits, k, id2item)
            out["adjusted_logits_by_item_id"] = {str(i): float(adj[i]) for i in range(n)}
        else:
            out["topk_debiased"] = []
            out["adjusted_logits_by_item_id"] = {}

        def ids(rows: list[dict[str, Any]]) -> set[int]:
            return {int(r["item_id"]) for r in rows}

        model_ids = ids(topk)
        pop_rows = out.get("popular_topk") or []
        pop_ids = ids(pop_rows) if pop_rows else set()
        comp: dict[str, Any] = {
            "model_vs_popular_jaccard": len(model_ids & pop_ids) / len(model_ids | pop_ids) if (model_ids | pop_ids) else 0.0,
            "model_vs_popular_overlap_count": len(model_ids & pop_ids),
        }
        if st is not None:
            str_ids = ids(st)
            comp["model_vs_structure_jaccard"] = len(model_ids & str_ids) / len(model_ids | str_ids) if (model_ids | str_ids) else 0.0
            comp["model_vs_structure_overlap_count"] = len(model_ids & str_ids)
            comp["interpretation"] = (
                "structure_topk 仅按该生消费占比排序；model 使用画像+数值特征+学习到的类别表示。"
                "二者差异越大，说明模型未简单复现占比，而利用了更多信号。"
            )
        else:
            comp["interpretation"] = "补充 6 个推荐类占比字段（*_ratio）后，可对比 structure_topk 与模型推荐。"

        out["comparison"] = comp
        return out
