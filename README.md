# 数据挖掘导论 2026 课程大作业

本分支包含四项必做实验和拓展二企业财务问答。课程报告、分工表和逐题实验材料随作业压缩包提交。

| 任务 | 方法 | 实现与结果 |
|---|---|---|
| 一、图像聚类 | 图像特征、PCA、K-means++ 初始化 | [程序](实验1_2完成版/run_experiments.py) · [聚类指标](实验1_2完成版/results/task1_metrics.txt) |
| 二、图像异常检测 | 单类支持向量机与验证集阈值校准 | [程序](实验1_2完成版/run_experiments.py) · [检测指标](实验1_2完成版/results/task2_metrics.csv) |
| 三、CO₂ 浓度预测 | 持续性基线与岭回归 | [运行说明](task3/README.md) · [测试结果](task3/results/metrics.json) |
| 四、甲状腺异常检测 | 近邻距离与隔离森林 | [运行说明](task4/README.md) · [测试结果](task4/results/metrics.json) |
| 拓展二、企业财务问答 | 本地 Qwen 与 DeepSeek API，基础和扩展检索 | [运行说明](extensions/finance_qa/README.md) · [汇总结果](extensions/finance_qa/results/metrics.json) |

## 准备与运行

在仓库根目录创建 `work/data/`。使用课程提供的数据，解压 `Cluster.zip`、`Image_Anomaly_Detection.zip` 和 `FinanceQA.zip` 至各自同名目录，直接放入 `weather.csv` 与 `thyroid.zip`。以下命令均从仓库根目录执行，各组建议单独建立 Python 环境。

任务一和二使用 Python 3.13，保留图像数据的标签 JSON 和目录结构。

```sh
python -m pip install -r 实验1_2完成版/requirements.txt
python -X utf8 实验1_2完成版/run_experiments.py
```

任务三和四可共用 Python 3.12 或 3.13 环境，依赖版本相同。

```sh
python -m pip install -r task3/requirements.txt
python -X utf8 task3/run_task3.py
python -X utf8 task3/plot_results.py
python -X utf8 task4/run_task4.py
python -X utf8 task4/plot_results.py
```

拓展二使用 Python 3.12。参见[财务问答说明](extensions/finance_qa/README.md)中的数据准备、模型配置、运行命令和独立评分步骤。线上仅提供代码、提示词和汇总指标。原始数据、密钥、逐题预测和工具记录不在公开仓库中。

## 核查实验记录

在作业压缩包中进入 `代码与结果/`，执行 `python -X utf8 verify_results.py` 即可核对主要指标，只需 Python 3.9 或更高版本的标准库。仅克隆此分支时，须先生成任务三和四的逐条预测，并将提交包中 `代码与结果/extensions/finance_qa/results/runs/` 复制到仓库的 `extensions/finance_qa/results/runs/`，再执行同一命令。

在上述记录与课程缺陷图像齐备后，可在任务三、四的环境中执行 `python -X utf8 report/diagnostics.py`，复算分组结果和配对统计，重建报告的三张分析图。该脚本不调用语言模型。
