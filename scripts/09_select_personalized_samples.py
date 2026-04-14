#!/usr/bin/env python3
"""
从测试集用户中抽取 demo 样例写入 deploy/samples/sample_users.json。
默认采用随机采样以避免择优展示偏差；可选差异优先模式用于案例分析附录。

用法（项目根目录）:
    python scripts/09_select_personalized_samples.py
    python scripts/09_select_personalized_samples.py --max 12
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommend.deploy_predictor import DeployPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=12, help="写入样例条数上限")
    parser.add_argument("--seed", type=int, default=42, help="随机采样 seed")
    parser.add_argument(
        "--mode",
        choices=["random", "diverse"],
        default="random",
        help="random: 无偏随机；diverse: 优先模型与结构排序差异大的案例（仅附录建议）",
    )
    args = parser.parse_args()

    test_ids = set(pd.read_csv(ROOT / "data/processed/test.csv")["student_id"].unique())
    uf = pd.read_csv(ROOT / "data/processed/user_features.csv")
    uf = uf[uf["student_id"].isin(test_ids)]

    p = DeployPredictor(ROOT / "deploy/artifacts")

    scored = []
    for _, row in uf.iterrows():
        u = row.to_dict()
        # JSON 友好
        for k, v in list(u.items()):
            if hasattr(v, "item"):
                u[k] = v.item()
            elif pd.isna(v):
                u[k] = None
        if u.get("books_supplies_ratio") is None:
            continue
        try:
            out = p.predict_topk(u, k=3)
        except Exception:
            continue
        st = out.get("structure_topk")
        if not st:
            continue
        m_ids = {int(r["item_id"]) for r in out["topk"]}
        s_ids = {int(r["item_id"]) for r in st}
        union = m_ids | s_ids
        jacc = len(m_ids & s_ids) / len(union) if union else 1.0
        scored.append((jacc, len(m_ids & s_ids), int(u["student_id"]), u))

    if args.mode == "diverse":
        # 优先：与结构排序差异大（Jaccard 低）；其次 student_id 稳定顺序
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
    else:
        # 默认：随机抽样，避免展示偏差
        rng = pd.Series(range(len(scored))).sample(frac=1.0, random_state=args.seed).tolist()
        scored = [scored[i] for i in rng]

    out_list = []
    seen = set()
    for jacc, overlap, sid, u in scored:
        if sid in seen:
            continue
        seen.add(sid)
        u = dict(u)
        u["_demo_meta"] = {
            "model_vs_structure_jaccard": round(jacc, 4),
            "overlap_with_ratio_top3": overlap,
            "note": "模型 Top3 与「仅按消费占比」Top3 的差异体现画像与表示学习；非简单复现占比排序。",
            "selection_mode": args.mode,
        }
        out_list.append(u)
        if len(out_list) >= args.max:
            break

    out_path = ROOT / "deploy" / "samples" / "sample_users.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)

    print(f"已写入 {len(out_list)} 条 -> {out_path}")
    if out_list:
        print("首条 student_id:", out_list[0].get("student_id"), "jaccard:", out_list[0].get("_demo_meta", {}).get("model_vs_structure_jaccard"))


if __name__ == "__main__":
    main()
