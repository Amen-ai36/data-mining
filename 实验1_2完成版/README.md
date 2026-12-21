# 实验一与实验二

直接阅读 [报告 PDF](course-report.pdf)。只编译报告时可以直接使用已提交的 `results/`，无需下载数据。作者、学号和三人分工请按实际情况填写在 `course-report.tex` 中。

## 复现

将两个数据压缩包解压到本目录的上一级目录下的 `work/data/`。检查 `Cluster/cluster_labels.json`、`Cluster/dataset/`、`Image_Anomaly_Detection/image_anomaly_labels.json` 和两个物体目录均存在。使用 Python 3.13，在本 README 所在目录执行：

```sh
python -m pip install -r requirements.txt
python run_experiments.py
./build-course-report.sh
```

脚本按自身路径定位输入和输出。最后一步用 XeLaTeX 编译两遍，需要 TeX Live 的中文支持及模板依赖，无需 latexmk。报告读取 `results/metrics.tex` 和两张 PNG；更换数据或算法后还应复核文字结论。Windows 上可在配置了 Bash 和 XeLaTeX 的环境中执行编译脚本。

## 对照报告与结果

- 实验一：`task1_metrics.txt` 记录 PCA 累计解释方差比例及聚类指标。`task1_confusion.csv` 的行、列均按表头顺序，行为真实类别，列为以多数类别命名的簇。真实标签不参与聚类。
- 实验二：每类 160 张正常训练图拟合标准化、80 维 PCA 和 One-Class SVM。另用 40 张正常、50 张异常训练图，按验证集平衡准确率选取核参数和阈值。`task2_*_validation.csv` 保存选中模型的验证结果；`task2_*_scores.csv` 记录测试结果，路径相对 `work/data/`，0 为正常、1 为异常。按 `score >= threshold` 判断异常，复算请使用 CSV 中未舍入的阈值。
- `task2_metrics.csv` 的 `pooled` 行先合并两类的 TN、FP、FN、TP，再计算分类指标。两类分数尺度不同，不计算混合 AUC。旧版用拟合样本分数的第 95 百分位作阈值，导致测试图全部报异常；新版用验证集校准。早期探索看过同一测试集的结果，本次属于复评。
