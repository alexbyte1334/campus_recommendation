# campus_recommendation

基于公开校园消费汇总数据的“消费类别偏好推荐”本科毕业设计项目。

## 交付范围说明

当前毕业设计交付主线为：

- 数据处理与样本构建：`scripts/02_*`, `scripts/03_*`
- 模型实验：`scripts/04_*`, `scripts/05_*`, `scripts/06_*`
- 部署导出：`scripts/07_export_cl_artifacts.py`
- 推理与演示：`recommend/deploy_predictor.py`, `app.py`, `templates/*`

`backend/`, `frontend/`, `notebooks/` 目录暂不作为本次答辩核心交付物，不影响主线运行。

## 环境安装

```bash
python -m pip install -r requirements.txt
```

说明：

- 请用同一个解释器完成安装与运行（可先 `which python` 确认）。
- `scikit-learn` 已固定为 `1.7.2`，用于匹配当前 `final_preprocess.pkl`。

## 一键体检（答辩前建议必跑）

```bash
python scripts/10_doctor_check.py
```

该脚本会检查关键文件、离线推理、Flask 核心 API。

## 本地部署推理（仅 `deploy/artifacts/`）

离线测试：

```bash
python scripts/08_test_inference.py
```

启动 Web：

```bash
python app.py
```

浏览器访问：

- 指标页：`http://127.0.0.1:5000/`
- 系统演示页：`http://127.0.0.1:5000/demo`

## API 最小调用

```bash
curl -s -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":19,"gender":"Female","year_in_school":"Junior","major":"Economics","monthly_income":1006,"financial_aid":875,"preferred_payment_method":"Credit/Debit Card","total_spend_all":6756,"rigid_spend":5465,"rec_spend":1291,"rigid_ratio":0.809,"aid_income_ratio":0.87,"k":3}'
```

可选接口：

- `GET /api/deploy/info`
- `GET /api/metrics/deploy`
- `GET /api/samples`

## 个性化展示策略（论文口径）

由于仅有 8 个粗粒度类别，全局热门效应较强。为避免“只看 Top-3 类别名”导致误判，`POST /api/predict` 同时返回：

- `topk`: 模型排序
- `popular_topk`: 训练集热门排序
- `structure_topk`: 仅按该生 `*_ratio` 的朴素排序
- `topk_debiased`: 去偏排序（`logit - beta * popularity`）
- `comparison`: 集合重合度（Jaccard）

可选请求字段：

- `debiased_beta`：覆盖默认去偏系数
- `*_ratio`（8类占比）：启用 `structure_topk` 对比

## 答辩检查建议

1. 先跑 `python scripts/10_doctor_check.py`
2. 打开 `/demo`，演示“模型/热门/结构/去偏”四表对比
3. 打开 `/`，展示全模型实验指标总表
