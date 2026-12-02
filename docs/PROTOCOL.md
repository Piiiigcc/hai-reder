# HAILink 1128 方案与实现

[1128 稿件](../manuscript/HAILink-1128.docx) 第 3–4 节定义方法与实验，主方法和强基线都用同仓有序 Jira 工单对。工单链接为原始归档中的回溯标注，归档没有链接的创建时间。

| 稿件 | 代码与证据 |
| --- | --- |
| §3.1、§4.2 有序工单对、细粒度标签 | [创建时快照](../scripts/data/build_creation_text.py)恢复标题、描述及记录链接。[队列构造](../src/haireder/data/formal.py)按两端较晚的创建时间分窗。默认使用历史需求队列，保留每条底层关联的两个有序视图及其历史规范类型，并按仓库、窗口做 1:1 SBERT 难负例挖掘。稿件与历史镜像计数的差异见 [Table 1 追溯](TABLE1_RECONSTRUCTION.md)。 |
| §3.2、§3.3 成对增强、三个角色及讨论 | [增强](../src/haireder/experiments/augmentation.py)按仓库和细粒度类改写、验证语义和方向并做 SBERT 过滤。[角色训练和检索](../src/haireder/experiments/roles.py)使用各仓角色 LoRA。正式讨论最多三轮。 |
| §3.4 置信度 | [正式调度](../src/haireder/experiments/runner.py)按仓选择初始适配器，再汇总有 W4 样本的仓库拟合共享的融合权重和 Platt 参数。没有 W4 样本的仓库使用配置轮数，并沿用共享校准。 |
| §3.5 人工审核和更新 | [Sprint 决策](../src/haireder/experiments/sprint.py)实现低置信审核、重推断和抽查。W5–W28 在线适配，W29–W32 冻结模型和检索池。 |
| §4.3.1 强基线 | [统一入口](../scripts/evaluation/run_paper_baseline.py)执行 BERTLink 与 TLDBERT，细节见 [RQ1 协议](RQ1_BASELINES.md)。 |
| §4.4 评估 | [指标实现](../src/haireder/experiments/evaluation.py)先计算仓库细粒度预测，再映射至五个链接报告类和 None。分类主表使用六类 pooled 指标，仓内细粒度正确性用于 HAILink 的置信度分析。 |

正式划分使用 32 个连续的 UTC 双周窗。W1–W3 用于 HAILink 初训，W4 用于选模和校准，W5–W28 用于在线适配，W29–W32 用于冻结留出。离线强基线最终监督训练覆盖全部 W1–W28。

完整 HAILink 实验另需 CUDA NF4 QLoRA 和 Qwen。RQ1 两条强基线使用独立入口。核对源代码的起点见 [Codex 审查说明](CODEX_REVIEW.md)。
