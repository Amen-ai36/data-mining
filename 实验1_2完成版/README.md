# 实验一与实验二

已完成 `Cluster` 图像聚类与 `Image_Anomaly_Detection` 图像异常检测。先将数据解压到 `work/data/`，再运行：

```bash
python 实验1_2完成版/run_experiments.py
```

结果写入 `work/results/`，报告主文件为 `course-report.tex`，当前使用 XeLaTeX 编译（模板内置字体可直接加载）。请先在 `course-report.tex` 中替换作者姓名、学号和分工表。报告图表位于 `results/`。

主要结果：实验一 ARI=1.000、NMI=1.000、Silhouette=0.659；实验二 hazelnut ROC-AUC=0.770、zipper ROC-AUC=0.840。
