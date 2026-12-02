# RQ1 最小下载与数据核验

## 下载范围

唯一必需的 Jira 下载是 Montgomery、Lüders 与 Maalej 的 [Public Jira Dataset v7](https://doi.org/10.5281/zenodo.15719919)，归档名为 `2025-06-23 ThePublicJiraDataset.zip`，大小 5,813,135,238 字节。数据许可为 CC BY 4.0。发布包只有一个 ZIP，且 5,812,650,045 字节的压缩 MongoDB 成员包含所有仓库。读取时只保留目标六仓，网络下载仍需取得这一个完整归档。

正式流程直接流式读取 ZIP 内的 MongoDB 归档和字段定义。所需的创建时文本快照及划分均在本地生成。这个流程无需另行下载旧版清洗 JSON、CSV、人工标注、旧实验结果或 Qwen 模型，也不需要 MongoDB 服务。

| 必需模型 | 用途 | 修订 |
| --- | --- | --- |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 对相同候选池进行 SBERT 难负例挖掘 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | 两条强基线共用的初始骨干 | `86b5e0934494bd15c9632b12f734a8a67f723594` |

模型在首次调用时使用 Hugging Face 缓存，同机两条基线共用 BERT 下载。保留原始归档、创建时快照、两条基线的阶段权重和局部输出时，磁盘预算应同时覆盖 Python/CUDA 环境。建议预留 25 GiB 可用空间。

## 新旧队列的已知差异

对同一份公开 ZIP 运行当前发布版正例构造代码的只读普查，正例数与 1:1 配额对应如下。右列是根据每个正例配一个负例推算的规模，尚未运行完整 SBERT 挖掘。新代码的公开重建队列不能直接沿用旧队列的分数。

| 拆分 | 稿件 Table 1 | 当前代码推算 |
| --- | ---: | ---: |
| W1–W3 初训 | 2,412 | 11,208 |
| W4 验证 | 780 | 3,584 |
| W5–W28 在线 | 21,812 | 80,092 |
| W29–W32 留出 | 3,868 | 14,032 |
| 合计 | 28,872 | 108,916 |

复现 Table 1 的实验需要确定当时冻结的工单对和细粒度标签，或恢复可重新生成相同样本身份的取样条件。历史粗粒度队列的计数虽与 Table 1 一致，仍需单独核对标签和逐对身份。当前发布版适合核对实现，也可在同一公开重建队列上重新运行所有参与比较的方法。重建数据的正式训练预算应按新规模估计。

## 下载和构造

从仓库根目录运行，Python 环境见[首页](../README.md)。下载脚本支持 `curl` 断点续传。已存在的归档只做校验，下载正确后才将 `.part` 文件改名到正式路径。

```bash
python scripts/data/fetch_public_jira.py
python scripts/data/build_creation_text.py
python scripts/data/build_formal_dataset.py --mode formal --positive-counts-only
```

最后一条命令只统计正例和预计 1:1 配额，便于先核对规模，无需下载 MiniLM。确定要构造公开重建队列时，再运行以下命令。

```bash
python scripts/data/build_formal_dataset.py --mode formal --output-dir data/processed/splits/hailink_1128
python scripts/evaluation/verify_paper_cohort.py \
  --data data/processed/splits/hailink_1128 \
  --reference-counts docs/rq1_table1_counts.json \
  --out outputs/rq1-rebuilt/cohort_audit.json
```

已从 [Zenodo 下载页](https://zenodo.org/records/15719919) 手动获取归档时，将其放到 `data/raw/public_jira/` 并保留原文件名。可执行 `python scripts/data/fetch_public_jira.py --verify-only`。校验值如下。

```text
MD5     02f85309d966092ea130ca0797aea795
SHA-256 b68e3b73b7745a33bea9539e09acb0a98c7076942037b8ba79b8e0460fdf009a
```

## 如何判定与论文队列的关系

核验脚本检查清单哈希、窗口归属、创建时文本、边方向、同仓正负样本约束和拆分隔离。传入 `--reference-counts` 后，还会将六仓四段样本数与稿件 Table 1 比较，并将双方计数写入 `outputs/rq1-rebuilt/cohort_audit.json`。计数不同会返回退出码 2，结构核验成功后仍保留报告。稿件参考计数是初训 2,412、校准 780、在线 21,812、留出 3,868 对。

Table 1 的计数相同只能证明规模一致。两条基线之间的直接比较还需要使用同一份 `formal_manifest.json`、逐对金标和 `formal_test.jsonl` 哈希。不同硬件重建时若负例近邻存在数值并列，应保留实际冻结的配对文件和哈希。计数或样本身份与论文不同的运行，应在结果中标记为按公开协议重建的队列。当前仓库随代码发布稿件中的汇总参考数，原始和派生数据由各机器本地保存。

## 数据引用

Montgomery, L., Lüders, C., & Maalej, W. (2022). *An Alternative Issue Tracking Dataset of Public Jira Repositories*. MSR, 73–77. [论文](https://doi.org/10.1145/3524842.3528486) · [数据 v7](https://doi.org/10.5281/zenodo.15719919)
