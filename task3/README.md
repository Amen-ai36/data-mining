# 任务三　CO₂ 时间序列预测

用连续 12 个时点的全部 21 项气象指标预测下一时点的 CO₂ 浓度。气象站数据的采样间隔为 10 分钟。

## 运行

使用 Python 3.11 或更高版本，实验环境为 Python 3.13.5。将课程提供的 `weather.csv` 放在仓库根目录下的 `work/data/`。在 `task3` 目录依次执行以下命令。

```bash
python -m pip install -r requirements.txt
python -X utf8 run_task3.py
python -X utf8 plot_results.py
```

若数据集目录与仓库并列，程序也会查找 `../../DM_2026_Dataset/weather.csv`。也可以手动指定输入文件。

```bash
python -X utf8 run_task3.py --data "path/to/weather.csv"
```

## 方法

1. 解析时间戳，移除完全相同的重复记录，将 `-9999` 视为缺失值。滑动窗口要求 12 个输入时点和目标时点之间均间隔 10 分钟。跳过含缺失输入或缺失目标的窗口。
2. 按时间顺序在 80% 的记录处划分，以目标时点归属训练集或测试集。每项指标的标准化参数由分界点之前的完整记录拟合。测试时进行滚动单步预测，使用预测时点之前的实测历史。
3. 基线沿用窗口末尾的 CO₂ 实测值。岭回归将标准化后的窗口展开为 252 个特征，使用 `alpha=1.0`。两种方法在同一测试集上比较 MAE 和 RMSE，单位均为 ppm。

## 输出

- `results/metrics.json` 保存数据处理统计、训练和测试窗口数、模型参数及测试指标。
- `results/predictions.csv` 保存每个测试目标时点的实测浓度、基线预测和岭回归预测。

逐条预测由运行脚本在本地生成。`--output-dir` 可指定其他输出目录，绘图脚本读取默认的 `results/` 目录。

## 图表与报告

查看[独立报告](report/task3_report.pdf)和[测试指标](results/metrics.json)。合稿时，将 `report/task3.tex` 复制到报告主文件所在目录，将 `report/figures/` 内的两张 PDF 图放入主文件同级的 `figures/` 目录。在实验二之后插入 `\input{task3}`，按主报告的编译说明生成 PDF。
