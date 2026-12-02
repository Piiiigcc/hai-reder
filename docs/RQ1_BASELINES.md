# RQ1 两个强基线

对照 [1128 稿件](../manuscript/HAILink-1128.docx) §4.2、§4.3.1、§4.4 与 Tables 4–6。两个方法在同仓有序工单对上学习各仓细粒度链接类型，输入限定为两端创建时的标题与描述。

| 方法 | 训练实现 | 原文 |
| --- | --- | --- |
| BERTLink | 在通用 BERT-base 上接分类头，保留两端顺序，使用最长侧优先截断至 192 tokens。AdamW 学习率为 `5e-5`，权重衰减为 `0.1`，有效批量目标为 96，最多选模 30 轮。 | [Lüders et al.](https://doi.org/10.1007/s00766-023-00406-x) · [作者复现仓库](https://github.com/RegenKordel/LYNX-TypedLinkDetection) |
| TLDBERT | 在同一通用骨干上做 Jira MLM，然后运行同一分类器。发布实现每次 MLM 为 1 轮，最多 256 tokens、15% 遮掩率。开发阶段和最终阶段分别只用其时间边界之前的去重文本，两者都排除完整 W29–W32 的所有端点。MLM 配置和语料哈希写入运行记录。 | [Zhou et al.](https://doi.org/10.1109/APSEC60848.2023.00077) |

## 时间切分

- W1–W28 的所有原始金标对用于最终监督微调。论文中 HAILink 的在线审核结果与增强样本不参与这两条离线基线的训练。
- 选模默认以 W1–W24 训练、W25–W28 开发，在每仓的细粒度 macro-F1 上选轮次，并在全部 W1–W28 上从指定初始化重新训练。稀疏仓库的开发窗回退和固定轮数理由记录在 `model_selection`。
- W29–W32 只作最终预测和指标计算。TLDBERT 开发阶段的 MLM 文本早于开发窗，最终阶段的 MLM 文本早于 W29。`--limit` 只缩短最终预测列表，仍用完整留出集排除 MLM 端点。

## 开跑和续跑

在[同一份冻结细粒度清单](DATA.md)完成核验且 `matches_frozen_samples` 为 `true` 后，运行以下命令。CUDA 环境可用 `python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'` 确认设备。默认小批量为 4。按相同参数和输出目录重新运行时，已完成阶段按哈希复用。变更设备、数据或训练配置时使用新输出目录。

```bash
SPLITS=data/processed/splits/hailink_1128
python scripts/evaluation/run_paper_baseline.py bert --data "$SPLITS" --device cuda --out outputs/rq1-table1/bert
python scripts/evaluation/run_paper_baseline.py tldbert --data "$SPLITS" --device cuda --out outputs/rq1-table1/tldbert
```

`--repo` 或 `--limit` 可做限定输出的诊断。它们不会缩短对应仓库的 30 轮开发选模预算，也不作为六仓正式结果。

## 指标与可追溯结果

| 输出 | 论文中的用途 |
| --- | --- |
| `metrics.json → final_categories.pooled` | Table 4 的 pooled macro-F1、accuracy、macro-precision、macro-recall，以及 Table 6 的六类 `per_class` |
| `metrics.json → final_categories.by_repository` | Table 5 各仓 macro-F1 |
| `metrics.json → final_categories` 的四个顶层分类指标 | 六仓宏指标的非加权平均 |
| `predictions.jsonl` | 逐对细粒度预测及金标，附五类链接加 None 的 `final_label` 与 `final_gold_label` |
| `supervision.json` 与各仓 `training/checkpoint.json` | 实际训练和测试计数、窗口选择、语料与模型修订、权重文件校验和 |

两条正式结果的全部仓库都应满足 `evaluated == test_total`，并互相匹配每仓的 `test_hash` 和 `train_hash`。引用稿件结果时同时记录数据核验报告的 `phase_manifest_hash` 和 `shared_test_hash`。在填入稿件原有表格前，先确认所有方法共享同一份留出样本和金标。使用不同负例的运行保存至独立输出目录，并与同一重采样队列的结果比较。
