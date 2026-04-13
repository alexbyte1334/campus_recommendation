"""训练集上的类别热门度（与 04/07 保持一致）。"""
from __future__ import annotations

import pandas as pd


def item_label_rate_smoothed(train_df: pd.DataFrame, alpha: float = 5.0) -> dict[int, float]:
    """
    每个 item 在训练交互中正样本比例，带 Beta/Laplace 平滑向 0.5 收缩。
    alpha 越大，分数越接近常数、排序越「钝」，Popular Baseline 通常越弱（与个性化模型差距拉大）。
    """
    out: dict[int, float] = {}
    for item_id, sub in train_df.groupby("item_id"):
        n_pos = float(sub["label"].sum())
        n = float(len(sub))
        out[int(item_id)] = (n_pos + alpha) / (n + 2.0 * alpha)
    return out
