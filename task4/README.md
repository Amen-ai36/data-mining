# 任务四　无监督疾病判断

在 Thyroid 的六维特征上学习正常样本的分布，对给定测试集进行异常判断。

## 运行

使用 Python 3.11 或更高版本，实验环境为 Python 3.13.5。将课程提供的 `thyroid.zip` 放在仓库根目录下的 `work/data/`。在 `task4` 目录依次执行以下命令。

```bash
python -m pip install -r requirements.txt
python -X utf8 run_task4.py
python -X utf8 plot_results.py
```

若数据集目录与仓库并列，程序也会查找 `../../DM_2026_Dataset/thyroid.zip`。`--data` 接受同格式 ZIP，或含 `train-set.csv` 和 `test-set.csv` 的解压目录。

```bash
python -X utf8 run_task4.py --data "path/to/thyroid.zip"
```

## 实验设置

1. 按完全相同的特征向量给正常训练记录分组，用固定种子 42 留出约 20% 的组做阈值校准。用其余正常组拟合中位数、四分位距和两个模型。
2. 近邻模型以到 15 个最近正常参考样本的平均欧氏距离为异常分数。隔离森林有 300 棵树，使用反向的样本得分，分数越大表示越异常。
3. 两种方法分别以正常校准分数的 95% 分位数为阈值，取分位点的较高秩。分数严格高于阈值时判为异常。给定测试标签用于计算 ROC-AUC、AP、混淆矩阵和分类指标。

## 输出与合稿

- `results/metrics.json` 保存划分、阈值、测试指标，以及排除与训练特征完全相同的测试记录后复算的排序指标。
- `results/predictions.csv` 保存按测试文件原顺序排列的真实标签、异常分数、二元判断和训练特征匹配标记。
- `report/figures/` 保存由 `plot_results.py` 从默认测试输出重建的矢量插图。
- 查看[独立报告](report/task4_report.pdf)和[测试指标](results/metrics.json)。合稿时，将 `report/task4.tex` 复制到报告主文件所在目录，将 `report/figures/` 内的两张 PDF 图放入主文件同级的 `figures/` 目录。在实验三之后插入 `\input{task4}`，按主报告的编译说明生成 PDF。

逐条预测由运行脚本在本地生成。`--output-dir` 可指定其他输出目录，绘图脚本读取默认的 `results/` 目录。
