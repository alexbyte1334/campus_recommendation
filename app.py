"""
轻量 Web：实验指标 + 演示页（画像输入/选择、推荐、消费结构图、实验结果示例）。
推理仅加载 deploy/artifacts/（与任务书「本地加载模型参数预测」一致）。

运行： pip install -r requirements.txt && python app.py
"""
import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METRICS_JSON = ROOT / "output" / "metrics" / "all_models_comparison.json"
ARTIFACTS_DIR = ROOT / "deploy" / "artifacts"
METRICS_DEPLOY_JSON = ARTIFACTS_DIR / "metrics_summary.json"
SAMPLES_JSON = ROOT / "deploy" / "samples" / "sample_users.json"
POPULAR_JSON = ARTIFACTS_DIR / "popular_scores.json"

app = Flask(__name__)

_predictor = None
_predictor_error: str | None = None


def get_predictor():
    """懒加载，避免无部署文件时首页仍可用。"""
    global _predictor, _predictor_error
    if _predictor is not None:
        return _predictor, _predictor_error
    try:
        from recommend.deploy_predictor import DeployPredictor

        _predictor = DeployPredictor(ARTIFACTS_DIR)
        _predictor_error = None
    except Exception as e:
        _predictor_error = str(e)
    return _predictor, _predictor_error


@app.route("/")
def index():
    rows = []
    if METRICS_JSON.is_file():
        with open(METRICS_JSON, encoding="utf-8") as f:
            rows = json.load(f)
    return render_template("index.html", rows=rows, metrics_path=str(METRICS_JSON))


@app.route("/demo")
def demo():
    """任务书：画像输入或选择、推荐展示、消费结构可视化、模型结果示例。"""
    return render_template("demo.html")


@app.route("/api/health")
def api_health():
    return jsonify({"status": "ok"})


@app.route("/api/samples")
def api_samples():
    if not SAMPLES_JSON.is_file():
        return jsonify({"error": "未找到 deploy/samples/sample_users.json", "samples": []}), 404
    with open(SAMPLES_JSON, encoding="utf-8") as f:
        data = json.load(f)
    return jsonify({"samples": data})


@app.route("/api/popular")
def api_popular():
    if not POPULAR_JSON.is_file():
        return jsonify({"error": "未找到 popular_scores.json"}), 404
    with open(POPULAR_JSON, encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/metrics/deploy")
def api_metrics_deploy():
    """随部署打包的实验指标摘要（供演示页「模型结果示例」）。"""
    if not METRICS_DEPLOY_JSON.is_file():
        return (
            jsonify(
                {
                    "error": "未找到 metrics_summary.json",
                    "hint": "请先运行 scripts/07_export_cl_artifacts.py",
                }
            ),
            404,
        )
    with open(METRICS_DEPLOY_JSON, encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/deploy/info")
def api_deploy_info():
    meta_path = ARTIFACTS_DIR / "model_meta.json"
    if not meta_path.is_file():
        return jsonify({"error": "未找到 model_meta.json", "artifacts_dir": str(ARTIFACTS_DIR)}), 404
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    pred, err = get_predictor()
    return jsonify(
        {
            "artifacts_dir": str(ARTIFACTS_DIR),
            "model_meta": meta,
            "predictor_ready": pred is not None,
            "predictor_error": err,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "需要 JSON 对象请求体"}), 400

    body = dict(payload)
    k = body.pop("k", None)
    debiased_beta = body.pop("debiased_beta", None)

    pred, err = get_predictor()
    if pred is None:
        return jsonify(
            {
                "error": "推理器未就绪",
                "detail": err,
                "hint": "请确认已运行 scripts/07_export_cl_artifacts.py 且 deploy/artifacts 齐全",
            }
        ), 503

    try:
        out = pred.predict_topk(body, k=k, debiased_beta=debiased_beta)
    except KeyError as e:
        return jsonify({"error": "缺少或错误的特征字段", "detail": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "推理失败", "detail": str(e)}), 500

    return jsonify(out)


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    port = int(os.getenv("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
