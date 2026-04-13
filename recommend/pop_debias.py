"""
训练与部署共用的 popularity debias：logit 校正里 f(p_i)。

支持 linear（历史默认：f(p)=p）、log、logit；β=0 时不使用。
"""
from __future__ import annotations

import numpy as np
import torch

EPS = 1e-7


def transform_torch(p: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in (None, "", "none", "linear"):
        return p
    p = torch.clamp(p, EPS, 1.0 - EPS)
    if mode == "log":
        return torch.log(p)
    if mode == "logit":
        return torch.log(p / (1.0 - p))
    raise ValueError(f"unknown train_pop_debias_f / mode: {mode!r}")


def transform_numpy(p: np.ndarray, mode: str) -> np.ndarray:
    if mode in (None, "", "none", "linear"):
        return np.asarray(p, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    if mode == "log":
        return np.log(p)
    if mode == "logit":
        return np.log(p / (1.0 - p))
    raise ValueError(f"unknown train_pop_debias_f / mode: {mode!r}")
