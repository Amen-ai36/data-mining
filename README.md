# 数据挖掘导论课程大作业

## 实验 1、2

实验一、二包含图像无监督聚类（Cluster）与图像异常检测（Image Anomaly Detection）的实验代码、报告 PDF、LaTeX 工程和运行结果。

### 目录

- `实验1_2完成版/course-report.pdf`：课程报告（提交前需补充作者和分工信息）
- `实验1_2完成版/course-report.tex`：LaTeX 报告源文件
- `实验1_2完成版/run_experiments.py`：完整特征提取、训练、评估脚本
- `实验1_2完成版/results/`：指标 CSV、文本汇总和图表
- `实验1_2完成版/styles/`、`fonts/`、`bib/`：报告模板依赖

### 运行实验

使用 Python 3.13。将课程提供的 `Cluster.zip` 解压到 `work/data/Cluster/`，将 `Image_Anomaly_Detection.zip` 解压到 `work/data/Image_Anomaly_Detection/`，确保标签 JSON 与数据目录结构保持原样。然后在仓库根目录运行：

```bash
python -m pip install -r 实验1_2完成版/requirements.txt
python 实验1_2完成版/run_experiments.py
```

脚本直接更新 [实验一、二结果](实验1_2完成版/results/)，包括报告使用的图和 `metrics.tex`。查看 [聚类指标](实验1_2完成版/results/task1_metrics.txt)、[异常检测指标](实验1_2完成版/results/task2_metrics.csv) 和 [划分与评估说明](实验1_2完成版/README.md)。

### 编译报告

重跑实验后，使用带有中文和模板依赖的 XeLaTeX 重新生成 PDF。进入 `实验1_2完成版/` 后运行：

```bash
./build-course-report.sh
```

提交前请在 `course-report.tex` 中替换作者、学号和分工表占位信息。

## 实验 3、4

- [实验三 · CO₂ 时间序列预测](task3/README.md) 使用过去 12 个时点的气象指标预测下一时点的 CO₂ 浓度。[实验报告](task3/report/task3_report.pdf)
- [实验四 · 无监督疾病判断](task4/README.md) 使用正常训练样本拟合近邻模型与隔离森林，评估甲状腺数据的异常检测效果。[实验报告](task4/report/task4_report.pdf)

将课程提供的 `weather.csv` 和 `thyroid.zip` 放入仓库根目录下的 `work/data/`，按各实验说明运行。两个实验也支持通过 `--data` 指定文件路径。
