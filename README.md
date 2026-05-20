# campus_recommendation

面向毕业答辩展示的校园学生消费倾向分析项目。  
核心任务是基于 6 类消费候选进行 Top-K（默认 K=3）倾向排序，包含模型训练、指标评估、Web 演示与 API 服务。

## 项目亮点

- 建模路线：`Two-Tower + Contrastive Learning + RE`
- 可复现实验：从数据处理到模型导出均脚本化
- 可演示系统：Flask 页面 + REST API
- 可答辩材料：图表与说明已集中整理

## 快速开始

```bash
python -m pip install -r requirements.txt
python app.py
```

打开：

- 指标总表：`http://127.0.0.1:5000/`
- 系统演示：`http://127.0.0.1:5000/demo`

## 核心目录

```text
data/                 # 数据与切分结果
scripts/              # 训练、评估、导出脚本
recommend/            # 模型与推理逻辑
deploy/artifacts/     # 答辩演示模型产物
output/metrics/       # 指标汇总
output/visualizations/# 图表与演示截图
项目演示包/           # 演示清单、执行步骤、PPT素材路径
```

## 常用命令

```bash
# 全流程主线
python scripts/02_build_dataset.py
python scripts/03_split_dataset.py
python scripts/04_train_baseline_fair.py
python scripts/06_train_twotower_cl_re.py
python scripts/07_export_metrics_summary.py
python scripts/07_export_cl_artifacts.py
python scripts/10_doctor_check.py

# 本地离线推理检查
python scripts/08_test_inference.py
```

## 演示入口

优先查看：

- `项目演示包/README.md`
- `项目演示包/00_演示前检查清单.md`
- `项目演示包/01_演示执行步骤.md`
- `项目演示包/02_PPT素材路径.md`
