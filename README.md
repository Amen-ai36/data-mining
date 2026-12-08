# 数据挖掘导论课程大作业：实验 1、2

本仓库包含图像无监督聚类（Cluster）与图像异常检测（Image Anomaly Detection）的实验代码、报告 PDF、LaTeX 工程和运行结果。

## 目录

- `实验1_2完成版/course-report.pdf`：课程报告（提交前需补充作者和分工信息）
- `实验1_2完成版/course-report.tex`：LaTeX 报告源文件
- `实验1_2完成版/run_experiments.py`：完整特征提取、训练、评估脚本
- `实验1_2完成版/results/`：指标 CSV、文本汇总和图表
- `实验1_2完成版/styles/`、`fonts/`、`bib/`：报告模板依赖

## 运行实验

安装 Python 依赖：`numpy pandas scikit-learn matplotlib Pillow`。将课程提供的 `Cluster.zip` 解压到 `work/data/Cluster/`，将 `Image_Anomaly_Detection.zip` 解压到 `work/data/Image_Anomaly_Detection/`，确保标签 JSON 与数据目录结构保持原样。然后在仓库根目录运行：

```bash
python 实验1_2完成版/run_experiments.py
```

结果默认写入 `work/results/`。报告中的实验一结果为 ARI=1.000、NMI=1.000、轮廓系数=0.659；实验二 hazelnut 与 zipper 的 ROC-AUC 分别为 0.770 和 0.840。

## 编译报告

报告模板需要 TeX Live 的 `XeLaTeX` 和模板依赖。进入 `实验1_2完成版/` 后运行：

```bash
./build-course-report.sh
```

提交前请在 `course-report.tex` 中替换作者、学号和分工表占位信息。
