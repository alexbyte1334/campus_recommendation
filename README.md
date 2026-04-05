# campus_recommendation

## 环境

在项目根目录安装依赖（任选其一）：

```bash
python -m pip install -r requirements.txt
```

若使用 conda，请先 `conda activate` 到目标环境再执行上述命令。安装完成后，请用**同一个**解释器运行脚本（可用 `which python` 确认）。

验收示例：

```bash
python scripts/check_preprocess.py
python scripts/check_checkpoint.py
python scripts/07_export_cl_artifacts.py
python -c "import numpy as np; print(np.load('deploy/artifacts/item_embeddings.npy').shape)"
```

若 `pickle` 加载 `StandardScaler` 时出现 sklearn 版本警告，可将 scikit-learn 固定为训练时版本，或重新运行 `06_train_twotower_cl.py` 生成与当前 sklearn 一致的 `twotower_cl_preprocess.pkl`。

## 本地部署推理（仅 `deploy/artifacts/`）

先完成 `07_export_cl_artifacts.py` 生成部署目录。离线测试：

```bash
python scripts/08_test_inference.py
```

启动 Flask 后，仅加载 `deploy/artifacts/` 下的权重与预处理进行预测：

```bash
python app.py
```

```bash
curl -s -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":19,"gender":"Female","year_in_school":"Junior","major":"Economics","monthly_income":1006,"financial_aid":875,"preferred_payment_method":"Credit/Debit Card","total_spend_all":6756,"rigid_spend":5465,"rec_spend":1291,"rigid_ratio":0.809,"aid_income_ratio":0.87,"k":3}'
```

可选：`GET /api/deploy/info` 查看部署元数据与推理器是否就绪。

## 系统演示（对应任务书「系统实现与展示」）

浏览器打开 **`http://127.0.0.1:5000/demo`**：

- 学生画像**输入或选择**（样例来自 `deploy/samples/sample_users.json`）
- **个性化消费类别推荐**（`POST /api/predict`，加载 `deploy/artifacts` 中模型参数）
- **消费结构可视化**（ECharts 饼图，基于样例 `*_ratio` 字段）
- **模型结果示例**（`GET /api/metrics/deploy` → `metrics_summary.json` 中各模型测试集指标）

首页 **`/`** 为全模型指标对比表（`output/metrics/all_models_comparison.json`）。

## 个性化展示（研究意义）

本项目仅 8 个粗粒度消费类别，**全局热门很强**，原始 Top-K 容易与热门基线重合。为在论文与演示中体现「非简单复现热门 / 占比」：

- **API** `POST /api/predict` 返回：`topk`（模型）、`popular_topk`（训练集热门）、`structure_topk`（需请求中带齐 8 个 `*_ratio`，表示「仅按该生消费占比」的朴素排序）、`topk_debiased`（`logit − β×训练集热门度`，默认 β=2，削弱绝对热门）、`comparison`（Jaccard 等）。
- **样例用户**：运行 `python scripts/09_select_personalized_samples.py`，从测试集挑选「模型 Top3 与纯占比 Top3 差异大」的学生写入 `deploy/samples/sample_users.json`，便于答辩展示。

可选请求体字段：`debiased_beta`（覆盖默认去偏强度）、8 个 `*_ratio`（启用结构对比）。
