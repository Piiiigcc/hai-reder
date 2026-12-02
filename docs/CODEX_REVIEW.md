# 在另一台电脑用 Codex 核对

在新电脑的克隆目录打开 Codex。先完成无外部数据的代码审查，再按照 [DATA.md](DATA.md) 下载和核验输入。可直接交给 Codex 下面的任务。

> 以 manuscript/HAILink-1128.docx 的 §4.2、§4.3.1、§4.4 和 docs/RQ1_BASELINES.md 为准，审查 BERTLink 和 TLDBERT 的真实命令入口与执行路径。对照 docs/TABLE1_RECONSTRUCTION.md 检查历史白名单、冻结身份、创建时文本、工单对方向、仓库标签集、W1–W28 金标监督、开发时序、留出端点隔离、W29–W32 预测覆盖、六类 pooled / 分仓指标和检查点续跑。先用合成测试验证，逐条给出文件及行号，说明哪些结论还需要正式数据核验。此轮审查只运行合成测试，正式运行另行发起。

```bash
python -m pytest -q tests/unit/test_strong_paper_baselines.py tests/unit/test_run_formal_pipeline.py tests/unit/test_table1_cohort.py
python scripts/evaluation/run_paper_baseline.py --help
python scripts/workflow/run_formal_pipeline.py --suite grid --dry-run
```

审查时优先查看命令入口、`src/haireder/experiments/bert.py`、`baselines.py`、`evaluation.py` 和 `tests/unit/test_strong_paper_baselines.py`。有 Pandoc 时，可运行 `pandoc manuscript/HAILink-1128.docx -t plain` 提取正文。模型差异与论文表格字段对应关系见 [RQ1 协议](RQ1_BASELINES.md)。
