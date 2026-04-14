#!/usr/bin/env python3
"""
用户级 bootstrap 显著性分析：比较两个模型在 P@3 / NDCG@3 上的差异。
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Bootstrap significance for ranking metrics")
    p.add_argument("--pred-a", default="output/predictions/twotower_cl_test_predictions.csv")
    p.add_argument("--pred-b", default="output/predictions/twotower_cl_re_test_predictions.csv")
    p.add_argument("--score-a", default="twotower_cl_score")
    p.add_argument("--score-b", default="twotower_cl_score")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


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


def per_user_metrics(df, score_col, k):
    out = {}
    for sid, g in df.groupby("student_id"):
        gg = g.sort_values(score_col, ascending=False)
        topk = gg.head(k)
        p = float(topk["label"].sum() / k)
        n = float(ndcg_at_k(gg["label"].tolist(), k))
        out[int(sid)] = {"p3": p, "ndcg3": n}
    return out


def ci(arr):
    return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    df_a = pd.read_csv(root / args.pred_a)
    df_b = pd.read_csv(root / args.pred_b)
    a = per_user_metrics(df_a, args.score_a, args.k)
    b = per_user_metrics(df_b, args.score_b, args.k)
    users = sorted(set(a.keys()) & set(b.keys()))
    if not users:
        raise RuntimeError("no overlapping users between predictions")

    d_p3 = np.array([b[u]["p3"] - a[u]["p3"] for u in users], dtype=float)
    d_ndcg = np.array([b[u]["ndcg3"] - a[u]["ndcg3"] for u in users], dtype=float)
    rng = np.random.default_rng(args.seed)

    boot_p3, boot_ndcg = [], []
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, len(users), size=len(users))
        boot_p3.append(float(np.mean(d_p3[idx])))
        boot_ndcg.append(float(np.mean(d_ndcg[idx])))

    # 双侧置换符号检验近似
    signs = rng.choice([-1.0, 1.0], size=(args.n_bootstrap, len(users)))
    null_p3 = np.mean(signs * d_p3, axis=1)
    null_ndcg = np.mean(signs * d_ndcg, axis=1)
    obs_p3 = float(np.mean(d_p3))
    obs_ndcg = float(np.mean(d_ndcg))
    pval_p3 = float(np.mean(np.abs(null_p3) >= abs(obs_p3)))
    pval_ndcg = float(np.mean(np.abs(null_ndcg) >= abs(obs_ndcg)))

    out = {
        "users": len(users),
        "metric_diff_b_minus_a": {
            "P@3": {"mean": obs_p3, "ci95": ci(boot_p3), "p_value_sign_flip": pval_p3},
            "NDCG@3": {"mean": obs_ndcg, "ci95": ci(boot_ndcg), "p_value_sign_flip": pval_ndcg},
        },
        "args": vars(args),
    }
    out_path = root / "output" / "metrics" / "significance_cl_vs_clre.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", out_path)
    print(json.dumps(out["metric_diff_b_minus_a"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
