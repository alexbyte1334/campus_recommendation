#!/usr/bin/env python3
"""
仅用 deploy/artifacts/ 做离线推理验收（与任务书「本地加载训练完成的模型参数进行预测」一致）。

用法（项目根目录）:
    python scripts/08_test_inference.py
    python scripts/08_test_inference.py --artifacts deploy/artifacts --sample-index 1
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommend.deploy_predictor import DeployPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="部署产物离线推理测试")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "deploy" / "artifacts",
        help="部署目录（仅读取其下文件）",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="使用 deploy/samples/sample_users.json 中第几条样例（0 起）",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Top-K，默认取 model_meta.json 的 topk_default",
    )
    args = parser.parse_args()

    samples_path = ROOT / "deploy" / "samples" / "sample_users.json"
    if not samples_path.is_file():
        print(f"未找到样例文件: {samples_path}", file=sys.stderr)
        sys.exit(1)

    with open(samples_path, encoding="utf-8") as f:
        samples = json.load(f)
    if not (0 <= args.sample_index < len(samples)):
        print(f"sample-index 越界: {args.sample_index}，共 {len(samples)} 条", file=sys.stderr)
        sys.exit(1)

    user = samples[args.sample_index]
    # student_id 仅展示用；*_ratio 缺省时部署端会用均匀先验填充
    predictor = DeployPredictor(args.artifacts)
    out = predictor.predict_topk(user, k=args.k)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
