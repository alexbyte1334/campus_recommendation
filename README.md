# campus_recommendation

基于公开校园消费汇总数据的 **6 类消费类别偏好排序** 毕业设计项目：数据处理、多模型对比、**双塔 + 对比学习（CL）** 训练与导出、Flask 演示与本地部署推理。

## 仓库结构

```
data/raw/              # 原始 student_spending.csv
data/processed/        # 特征表、交互表、train/val/test
scripts/               # 02–16 流水线、审计与论文收口脚本
recommend/             # 模型定义、部署预测器、基线与常量
models/                # 训练输出的 .pt 与 preprocess.pkl
deploy/artifacts/      # 线上仅 CL+RE：final_twotower_cl_re.pt、final_preprocess_re.pkl、item_embeddings_re.npy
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
# 对比基线：无 RE 的双塔+CL（仅 models/ + 指标表，不写入网页推理文件）
python scripts/06_train_twotower_cl.py --artifact-prefix twotower_cl --pop-debias-beta 0
# 新模型 CL+RE（默认不使用 *_ratio，改用画像/分档聚合特征 + 软标签 + 去坍塌正则）
python scripts/06_train_twotower_cl_re.py
python scripts/07_export_metrics_summary.py
python scripts/07_export_cl_artifacts.py   # 仅从 twotower_cl_re 复制到 final_*_re.*，供网页/API
python scripts/10_doctor_check.py          # 答辩前建议必跑
```

公平基线主表（论文建议使用，写入 `output/metrics/baseline_metrics_fair.json`）：

```bash
python scripts/04_train_baseline_fair.py --write-main
python scripts/07_export_metrics_summary.py
```

统计显著性与稳健性（论文建议补充）：

```bash
python scripts/12_significance_bootstrap.py
python scripts/12_run_controlled_ablation.py
python scripts/12_run_multiseed_eval.py
```

严格论文路（推荐，唯一主线）：

```bash
# 1) 固化公平基线 + 主模型结果
python scripts/04_train_baseline_fair.py
python scripts/07_export_metrics_summary.py
python scripts/07_export_cl_artifacts.py

# 2) 生成非机器学习基线显著性报告
python scripts/12_significance_bootstrap.py --pred-a output/predictions/baseline_fair_test_predictions.csv --pred-b output/predictions/twotower_cl_re_test_predictions.csv --score-a popular_score --score-b twotower_cl_score
cp output/metrics/significance_cl_vs_clre.json output/metrics/significance_re_vs_popular.json
python scripts/12_significance_bootstrap.py --pred-a output/predictions/baseline_fair_test_predictions.csv --pred-b output/predictions/twotower_cl_re_test_predictions.csv --score-a inverted_popular_score --score-b twotower_cl_score
cp output/metrics/significance_cl_vs_clre.json output/metrics/significance_re_vs_inverted.json

# 3) 生成论文图表
python scripts/11_generate_figures.py

# 4) 归档非主线中间实验（不删除）
python scripts/15_finalize_paper_track.py
```

可选自动调参（旧版 A/B/C/D 共 8-12 组）：

```bash
python scripts/06_tune_twotower_cl_re.py --max-runs 10
```

推荐使用定向调参（降低冲突项，提升统一性）：

```bash
python scripts/13_targeted_re_tune.py
python scripts/13_project_consistency_check.py
```

完整实验与调整记录（正式台账）：

```bash
python scripts/16_export_experiment_registry.py
```

`deploy_predictor` **只**加载 `final_*_re.*`。推理时对 raw logit 与训练一致：`logit -= β·f(p_i)`，`f` 由 `train_pop_debias_f` 指定（`linear` / `log` / `logit`）。`06_train_twotower_cl_re.py` 还在训练里加入与热门 Top-3 对齐的可微正则、正样本重加权、软标签与用户向量去坍塌正则（仅训练期，不写入 preprocess）。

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

**POST** `/api/predict`：JSON 需包含画像与分档字段。当前线上 CL+RE 默认不依赖 `*_ratio`（传了也仅用于页面的结构对照，不影响模型主打分）。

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
- **物品塔**不喂全样本汇总的「热门/均值」常数特征；**当前 CL+RE 用户塔**默认使用画像/分档及其聚合特征（不依赖 `*_ratio`）。
- 线上模型为 **Two-Tower + CL + RE**；权重与预处理以 `deploy/artifacts/` 为准。

## 文档

- 任务背景、完整训练/调试过程与实验表：**`项目总结.md`**
- 全量实验记录与归档索引：**`实验台账.md`**
