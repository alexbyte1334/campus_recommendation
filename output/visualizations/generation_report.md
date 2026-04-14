# 图表生成报告

## 执行结果
- `model_comparison_bar`: **ok** - model_comparison_bar.png, model_comparison_bar.svg
- `tuning_scatter_pareto`: **ok** - tuning_scatter_pareto.png, tuning_scatter_pareto.svg
- `system_pipeline`: **ok** - mmdc not found; only .mmd generated
- `twotowercl_architecture`: **ok** - mmdc not found; only .mmd generated
- `confusion_matrix`: **ok** - confusion_matrix.png, confusion_matrix.svg; use existing twotower_cl_pred
- `roc_curve`: **ok** - roc_curve.png, roc_curve.svg; score=twotower_cl_score
- `pr_curve`: **ok** - pr_curve.png, pr_curve.svg; prevalence=0.500
- `ablation_summary`: **ok** - ablation_summary.png, ablation_summary.svg
- `re_vs_nonml_gain`: **ok** - re_vs_nonml_gain_p3.png, re_vs_nonml_gain_p3.svg

## 科学严谨性说明
- 模型对比图仅使用统一 `split`（默认 test）避免跨集合比较偏差。
- 调参散点图用 `unique_topk_patterns` 作多样性代理，并显式标注帕累托前沿（在同一指标定义下比较）。
- 混淆矩阵/ROC/PR 仅在存在逐样本 `label` 与 `score` 时生成，不做估算或插值替代。
- 混淆矩阵优先使用现成 `*_pred` 列；若缺失再回退阈值规则，并在执行结果中记录判定方式。
- 消融汇总仅使用控制变量固定的切片（controlled slice），降低混杂影响。

## 仍需补齐的数据（脚本不会伪造）
- 训练/验证 epoch 曲线：需训练脚本额外输出逐 epoch 日志 CSV。
- LR 特征重要性：需保存 LR pipeline（或系数 + 特征名映射）。
- Demo 页面截图：需启动本地服务并使用浏览器/Playwright 截图。

默认分类曲线来源：`/Users/liyi/projects/campus_recommendation/output/predictions/twotower_cl_re_test_predictions.csv`
