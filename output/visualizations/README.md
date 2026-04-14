# 项目可视化图表输出目录

该目录用于统一存放论文/答辩所需的图表与截图产物，按优先级分层管理：

- `p0/`：必须优先完成的核心图表
- `p1/`：建议补齐的分析图表
- `p2/`：增强型实验与误差分析图表
- `screenshots/`：Demo 页面截图
- `assets/`：流程图、结构图源文件（如 Mermaid、Graphviz、draw.io）

## 推荐文件命名（可直接照用）

### P0
- `p0/model_comparison_bar.png`：模型对比柱状图（P@3 / NDCG@3 / AUC）
- `p0/tuning_scatter_pareto.png`：调参散点图（准确性 vs 多样性 + 帕累托前沿）
- `p0/re_vs_nonml_gain_p3.png`：RE 相对非机器学习基线的 P@3 增益（含 95% CI）
- `p0/system_pipeline.mmd`：系统整体流程图（Mermaid 源文件）
- `p0/system_pipeline.svg`：系统整体流程图导出图
- `p0/twotowercl_architecture.png`：TwoTowerCL 模型结构图
- `screenshots/demo_metrics_table.png`：Demo 指标总表截图
- `screenshots/demo_recommendation_compare.png`：Demo 推荐对照截图

### P1
- `p1/train_val_curve.png`：训练/验证曲线（loss、NDCG@3）
- `p1/confusion_matrix.png`：混淆矩阵
- `p1/roc_curve.png`：ROC 曲线
- `p1/pr_curve.png`：PR 曲线
- `p1/lr_feature_importance_topk.png`：LR 特征重要性 TopK

### P2
- `p2/ablation_summary.png`：关键消融结果汇总
- `p2/error_analysis_cases.md`：误差分析案例说明
- `p2/error_case_examples.png`：典型错误案例可视化

## 与现有仓库产物的对应关系

- 模型对比柱状图：`output/metrics/all_models_comparison.json`
- 调参散点图（主线）：`output/metrics/tuning/re_aucacc_tuning_results.json` 或 `.csv`
- 历史调参散点图数据：`output/archive/paper_track_cleanup/output/metrics/tuning/*.json`
- 流程图：`README.md` + `scripts/` + `output/metrics/`
- 模型结构图：`recommend/twotower_cl.py` + `data/feature_schema.json`（如存在）
- Demo 截图：`app.py` + `templates/`

## 一键生成命令

- 安装依赖：`python -m pip install -r requirements.txt`
- 安装 Mermaid CLI（全局）：`npm install -g @mermaid-js/mermaid-cli`
- 或使用免安装方式：`npx -y @mermaid-js/mermaid-cli -h`
- 生成全部图表：`python scripts/11_generate_figures.py`
- 指定验证集作图：`python scripts/11_generate_figures.py --split val`
- 指定分类曲线输入：`python scripts/11_generate_figures.py --pred-file baseline_test_predictions.csv`
- 单独渲染流程图：`mmdc -i output/visualizations/p0/system_pipeline.mmd -o output/visualizations/p0/system_pipeline.svg -b white`
- 单独渲染结构图：`mmdc -i output/visualizations/p0/twotowercl_architecture.mmd -o output/visualizations/p0/twotowercl_architecture.svg -b white`
- 若未全局安装，可替换为：`npx -y @mermaid-js/mermaid-cli -i <input.mmd> -o <output.svg> -b white`

脚本会输出执行报告：`output/visualizations/generation_report.md`

全量实验记录索引见：`实验台账.md`
