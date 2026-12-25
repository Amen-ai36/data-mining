# 拓展二 · 企业财务问答 Agent

主实验用本地 Qwen3-4B-Instruct-2507（4 位量化）和 DeepSeek Flash 官方 API 分别运行基础与扩展检索。所有配置共享问题、提示词、工具、温度和行动预算。每题独立开始，模型自行选择检索年报、查询 SQLite 或计算，至多三轮，每轮至多两次工具调用。扩展检索在基础版上增加同义词扩展和相邻片段去重。

## 环境与数据

以下命令从仓库根目录或提交包的 `代码与结果/` 目录运行。将课程的 FinanceQA.zip 解压，使 `work/data/FinanceQA/agent_workspace/` 和 `work/data/FinanceQA/evaluation_only/` 可用。需要 Python 3.12、支持 FTS5 的 SQLite 和 uv。年报索引在启动时由原始 HTML 在内存中构建。结构化工具按 CIK 只读查询 10-K 财务事实。作答程序仅读取题目与原始资料。

本地推理和评分使用 Apple Silicon 与 MLX LM。首次运行自动下载权重，缓存后可设置 `HF_HUB_OFFLINE=1`。外部模型作答只需 lxml，使用环境变量 `DEEPSEEK_API_KEY` 或本机 Git 忽略目录内的 `work/data/deepseek.key` 单行密钥文件。密钥仅用于向官方接口发送鉴权请求。API 接收题目、公司、提示词、每题对话和本地工具返回的证据，按实际用量付费。评测参考答案留在本地。

## 生成预测

从空目录开始复现以下测试。分别将 improved 换为 base，输出目录名同步更换。需要中断续跑时使用相同参数和目录，追加 `--resume`。每批完成后落盘，中断的未完成批次会重新请求。

```sh
uv run --no-project --python 3.12 --with-requirements extensions/finance_qa/requirements.txt \
  python -B extensions/finance_qa/run.py --split test --variant improved --max-tokens 1536 \
  --output work/data/finance_runs/qwen1536-improved-test

uv run --no-project --python 3.12 --with lxml==6.2.1 \
  python -B extensions/finance_qa/run.py --model deepseek-flash --max-tokens 1536 --batch-size 4 \
  --split test --variant improved --output work/data/finance_runs/deepseek-improved-test
```

首次正式测试使用本地 Qwen 和每轮 330 token 的上限，原始预测及评分在 `results/runs/{base,improved}-test/`。查看该次评分后开展双模型复评。DeepSeek 在开发集试跑中出现 JSON 截断，因此复评统一每轮最多 1,536 个输出 token。开发集使用 `--split train`，Qwen 沿用首次运行的 330 上限，DeepSeek 为 1,536。首次本地实验使用 `--batch-size 1`。保留独立目录，避免覆盖已有预测。

## 运行目录与实验条件

| 目录名称中的前缀 | 划分 | 每轮输出上限 | 作答批大小 |
|---|---|---:|---:|
| `base`、`improved` | train、首次 test | 330 | 1 |
| `qwen1536-base`、`qwen1536-improved` | test 复评 | 1,536 | 1 |
| `deepseek-base`、`deepseek-improved` | train、test 复评 | 1,536 | 4 |

目录名末尾加 `-train` 或 `-test`。开发集作答时将上面命令的 `--split` 和输出目录后缀改为 train，Qwen 同时改用 `--max-tokens 330`。每次运行均使用 [prompt.txt](prompt.txt) 和相同的三轮工具预算。系统不跨题保存记忆。基础版和扩展版由 `--variant` 指定。

## 独立评分

整批预测写入后，用独立的本地 Qwen 进程和课程原版脚本评分。作答和评分在本机串行执行。启动以下服务后，在另一终端执行下一条命令，按实际运行目录替换路径与 split。评分完毕用 Ctrl+C 停止服务。

```sh
uv run --no-project --python 3.12 --with-requirements extensions/finance_qa/requirements.txt \
  python -B extensions/finance_qa/judge_server.py --port 18785
```

```sh
python3 work/data/FinanceQA/evaluation_only/evaluate.py --split test \
  --predictions work/data/finance_runs/deepseek-improved-test/predictions.json \
  --output work/data/finance_runs/deepseek-improved-test/evaluation.json \
  --judge-url http://127.0.0.1:18785/v1/chat/completions \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit
```

若评分出现接口失败，停止评分服务后运行下列命令。此脚本只重评接口错误，另存 evaluation-retry.json，保留首轮评分与答案。

```sh
uv run --no-project --python 3.12 --with-requirements extensions/finance_qa/requirements.txt \
  python -B extensions/finance_qa/retry_failed_judge.py work/data/finance_runs/deepseek-improved-test
```

## 核查材料

提交包中 `代码与结果/extensions/finance_qa/results/runs/` 按次保存 config.json、run.json、predictions.json、tool_logs.jsonl 和独立评测结果。基础和扩展两个原版目录保留 Qwen 首次结果，qwen1536 和 deepseek 前缀对应双模型比较。汇总时间为逐次推理或请求时间之和，包含 API 网络等待。不同模型使用各自的分词器。

在 results/runs 下按现有名称放入各组运行记录，执行以下命令检查对照条件与逐题日志，并重建[指标汇总](results/metrics.json)和逐题图 `results/paired-test.pdf`。

```sh
uv run --no-project --python 3.12 --with matplotlib==3.10.8 python -B extensions/finance_qa/compare.py
```
