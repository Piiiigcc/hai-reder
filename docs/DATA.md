# RQ1 最小下载与 Table 1 核验

## 下载范围

唯一必需的 Jira 下载是 Montgomery、Lüders 与 Maalej 的 [Public Jira Dataset v7](https://doi.org/10.5281/zenodo.15719919)，归档名为 `2025-06-23 ThePublicJiraDataset.zip`，大小 5,813,135,238 字节，许可为 CC BY 4.0。官方只有一个 ZIP，其中 MongoDB 成员包含全部仓库。读取时按需过滤，网络下载仍需一个完整归档。全部派生输入由本机生成。

| 必需模型 | 用途 | 修订 |
| --- | --- | --- |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 需要重挖负例时使用 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | 两条强基线共用的初始骨干 | `86b5e0934494bd15c9632b12f734a8a67f723594` |

模型由 Hugging Face 缓存按固定修订复用。正式流程无需 MongoDB 服务，也不需旧版补全文本、人工标注、Qwen 模型或模型运行结果。包含原始文件、派生输入、两个强基线和 CUDA 环境时，建议预留 25 GiB 可用磁盘。

## 下载与准备

从仓库根目录运行，Python 环境见[首页](../README.md)。下载脚本支持 `curl` 断点续传，已经存在的归档仅做校验。

```bash
python scripts/data/fetch_public_jira.py
python scripts/data/extract_public_jira_requirements.py
python scripts/data/clean_public_jira_dependency_data.py --pairs-only
python scripts/data/build_creation_text.py
python scripts/data/build_formal_dataset.py --positive-counts-only
```

已生成 `data/processed/public_jira/requirement_pairs_dependencies_clean.json` 与 `formal_creation_history.jsonl` 时，可以直接检查正例指纹，无需重生成。快速检查输出的 `matches_table1_counts` 和 `matches_table1_positive_ids` 应为 `true`。这一步无需 MiniLM。

已从 [Zenodo 下载页](https://zenodo.org/records/15719919) 手动取得归档时，放入 `data/raw/public_jira/` 并保留原文件名。执行 `python scripts/data/fetch_public_jira.py --verify-only` 可验证。发布版校验值如下。

```text
MD5     02f85309d966092ea130ca0797aea795
SHA-256 b68e3b73b7745a33bea9539e09acb0a98c7076942037b8ba79b8e0460fdf009a
```

## 冻结数据与核验

```bash
SPLITS=data/processed/splits/hailink_1128
python scripts/data/build_formal_dataset.py --output-dir "$SPLITS"
python scripts/evaluation/verify_paper_cohort.py \
  --data "$SPLITS" \
  --reference-counts docs/rq1_table1_counts.json \
  --out outputs/rq1-table1/cohort_audit.json
```

正式结果的 `table1_reference.matches_frozen_samples` 应为 `true`。核验脚本还检查四段计数、链接来源、同仓约束、文本和时序。预期规模为初训 2,412、校准 780、在线 21,812、留出 3,868。Sonatype 的 W4 为 0。

如果不同硬件的 SBERT 近邻选择改变了负例，默认命令会拒绝将不同样本写进正式目录。可从原机器**私下**拷贝历史 `formal_pairs.jsonl`，然后执行以下命令。此路径直接复用经过身份校验的负例，不需下载 MiniLM。原始归档与历史快照仍用于输入核验和 TLDBERT。

```bash
python scripts/data/build_formal_dataset.py \
  --output-dir "$SPLITS" \
  --frozen-table1-pairs /private/path/formal_pairs.jsonl
```

有意采用重新采样的负例时，使用 `--allow-resampled-table1-negatives` 并指定独立的输出目录。该结果可用于同一队列下的新对照。它的 `matches_frozen_samples` 为 `false`。历史与全量归档规则的差异见 [Table 1 追溯](TABLE1_RECONSTRUCTION.md)。

## 数据引用

Montgomery, L., Lüders, C., & Maalej, W. (2022). *An Alternative Issue Tracking Dataset of Public Jira Repositories*. MSR, 73–77. [论文](https://doi.org/10.1145/3524842.3528486) · [数据 v7](https://doi.org/10.5281/zenodo.15719919)
