# campus_recommendation

基于公开校园消费汇总数据的 **6 类消费类别偏好推荐** 毕业设计项目：数据处理、多模型对比、**双塔 + 对比学习（CL）** 训练与导出、Flask 演示与本地部署推理。

## 仓库结构

```
data/raw/              # 原始 student_spending.csv
data/processed/        # 特征表、交互表、train/val/test
scripts/               # 02–10 编号流水线脚本
recommend/             # 模型定义、部署预测器、基线与常量
models/                # 训练输出的 .pt 与 preprocess.pkl
deploy/artifacts/      # 线上推理唯一依赖（权重、预处理、item 向量、JSON）
deploy/samples/        # 演示用 sample_users.json（导出脚本写入，默认 15 条）
output/metrics/        # 各模型 metrics JSON 与 all_models_comparison.*
app.py                 # Flask：/ 指标总表，/demo 系统演示
templates/             # index.html、demo.html
```

## 环境

```bash
python -m pip install -r requirements.txt
```

请用**同一解释器**安装与运行；`scikit-learn` 版本需与保存的 `StandardScaler` 一致（见 `requirements.txt`）。

## 完整流水线（从数据到部署）

在项目根目录执行：

```bash
python scripts/02_build_dataset.py      # user/item/interactions
python scripts/03_split_dataset.py        # 按学生划分
python scripts/04_train_baseline.py      # Popular / LR 等
python scripts/05_train_twotower.py      # 双塔
# 双塔 + CL：保留无 B 基线与训练期 popularity 校正（B）两套权重，供论文对比
python scripts/06_train_twotower_cl.py --artifact-prefix twotower_cl --pop-debias-beta 0
python scripts/06_train_twotower_cl.py --artifact-prefix twotower_cl_popdebias --pop-debias-beta 1.2
python scripts/07_export_metrics_summary.py
python scripts/07_export_cl_artifacts.py   # 默认导出 twotower_cl_popdebias → 网页推荐
# 若需把无 B 基线推到线上：python scripts/07_export_cl_artifacts.py --deploy-prefix twotower_cl
python scripts/10_doctor_check.py          # 答辩前建议必跑
```

部署推理与训练一致：若 `final_preprocess.pkl` 含 `train_pop_debias_beta` 与 `train_pop_debias_p`，`deploy_predictor` 会对 raw logit 做 `logit -= beta * p_i`（\(p_i\) 为训练集平滑正样本率）。

## 演示与推理

```bash
python app.py
```

- 指标总表：<http://127.0.0.1:5000/>
- 系统演示：<http://127.0.0.1:5000/demo>

离线验收（读 `deploy/artifacts/`）：

```bash
python scripts/08_test_inference.py
python scripts/08_test_inference.py --sample-index 3
```

## API 说明

**POST** `/api/predict`：JSON 需包含画像与分档字段；**建议同时传六类占比** `books_supplies_ratio` … `miscellaneous_ratio`（与训练一致，否则部署端对缺失项用 **1/6** 再标准化）。

示例（含占比，推荐与 `feature_schema.json` 一致）：

```bash
curl -s -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 19,
    "gender": "Female",
    "year_in_school": "Junior",
    "major": "Economics",
    "monthly_income": 1006,
    "financial_aid": 875,
    "preferred_payment_method": "Credit/Debit Card",
    "food_consumption_tier": 0,
    "transport_consumption_tier": -1,
    "books_supplies_ratio": 0.12,
    "entertainment_ratio": 0.08,
    "personal_care_ratio": 0.10,
    "technology_ratio": 0.35,
    "health_wellness_ratio": 0.15,
    "miscellaneous_ratio": 0.20,
    "k": 3
  }'
```

`food_consumption_tier` / `transport_consumption_tier` 为整数 **-1 / 0 / 1**（餐饮、交通占个人总支出在全样本上的分档）。

其它接口：`GET /api/health`、`GET /api/samples`、`GET /api/metrics/deploy`、`GET /api/popular`（若已导出）。

返回字段含：`topk`（模型）、`popular_topk`、`structure_topk`（需占比）、`topk_debiased`、`comparison` 等，便于与「热门 / 历史结构」对照。

## 设计要点（只读）

- **推荐候选**仅 6 类（见 `recommend/rec_items.py` 中 `RECOMMENDATION_ITEM_COLS`）。
- **物品塔**不喂全样本汇总的「热门/均值」常数特征，避免全员同一排序；**用户塔**含六类 `*_ratio`，与当前高 P@3/NDCG 直接相关（详见 `项目概括.md`）。
- 线上模型为 **Two-Tower + CL**；权重与预处理以 `deploy/artifacts/` 为准。

## 文档

- 任务背景、标签构造、特征与实验表：**`项目概括.md`**
