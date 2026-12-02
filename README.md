# HAILink

HAILink 对同一 Jira 仓库的有序工单对预测细粒度链接类型。本仓库提供 1128 稿件、可核对的实验协议，以及 BERTLink 和 TLDBERT 两条 RQ1 强基线的独立运行入口。

| 任务 | 入口 |
| --- | --- |
| 阅读当前论文 | [HAILink 1128 稿件](manuscript/HAILink-1128.docx) |
| 核对论文方案和实验指标 | [方法与实现](docs/PROTOCOL.md) · [RQ1 训练与评估](docs/RQ1_BASELINES.md) |
| 在新电脑准备输入 | [最小下载与数据核验](docs/DATA.md) |
| 交给 Codex 审查 | [审查任务和测试入口](docs/CODEX_REVIEW.md) |

## 先核对代码

在 Linux 或支持 CUDA 的 WSL2 环境中使用 Python 3.11，创建并激活仓库自己的虚拟环境。

```bash
git clone https://github.com/Piiiigcc/hai-reder.git
cd hai-reder
python3.11 -m venv .venv
source .venv/bin/activate
```

在已激活的虚拟环境中，CUDA 主机先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装与驱动匹配的 CUDA PyTorch，再安装基线依赖。只做 CPU 代码审查时可直接安装基线依赖。

```bash
python -m pip install -r requirements_baselines.txt
python -m pytest -q tests/unit/test_strong_paper_baselines.py tests/unit/test_run_formal_pipeline.py tests/unit/test_table1_cohort.py
```

上述测试使用小型合成数据和测试模型。它们覆盖运行入口、时间隔离、六类汇总和检查点行为。全项目测试使用 [requirements.txt](requirements.txt)，部分用例需要 MiniLM 缓存或可访问 Hugging Face。

## 在新电脑运行两条基线

按[数据说明](docs/DATA.md)下载固定版本的 Public Jira ZIP，并核对 Table 1 的 28,872 个有序工单对。默认构造恢复了历史队列筛选，逐拆分校验正负样本身份，同时从原始规范链接类型生成仓库级细粒度训练标签。差异和跨机复现路径见 [Table 1 追溯](docs/TABLE1_RECONSTRUCTION.md)。

```bash
SPLITS=data/processed/splits/hailink_1128
python scripts/evaluation/run_paper_baseline.py bert --data "$SPLITS" --device cuda --out outputs/rq1-table1/bert
python scripts/evaluation/run_paper_baseline.py tldbert --data "$SPLITS" --device cuda --out outputs/rq1-table1/tldbert
```

正式结果使用同一份 W29–W32 留出集。主表从两条运行的 `metrics.json` 读取 `final_categories.pooled`，分仓表读取 `final_categories.by_repository`。命令和复跑验收细节见 [RQ1 说明](docs/RQ1_BASELINES.md)。
