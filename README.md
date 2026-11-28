# HAILink

HAILink classifies the fine-grained link type of an ordered Jira issue pair. Apache,
Hyperledger, Qt, MongoDB, Spring, and Sonatype each have a separate label vocabulary,
Proposer/Critic/Judge LoRA adapters, confidence calibration, and retrieval pool.

## Quick start

Use Python 3.11 and run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/workflow/run_formal_pipeline.py --suite grid --dry-run
python -m pytest -q
```

Some tests use the public MiniLM model from Hugging Face or a local cache.

## Formal experiments

Use a CUDA host with `requirements_server.txt` and the Public Jira archive configured
in [formal_6repos.yaml](configs/dataset/formal_6repos.yaml). Rebuild the dataset when
migrating from a coarse-label manifest.

```bash
bash scripts/setup/download_models.sh
python scripts/data/build_creation_text.py
python scripts/data/build_formal_dataset.py
python scripts/evaluation/verify_paper_cohort.py --out outputs/cohort_audit.json
python scripts/workflow/run_formal_pipeline.py --suite full
```

The cohort uses creation-time title and description and orients recorded Jira links
from the outward endpoint. The archive supplies retrospective link labels, with no
link-creation timestamps. The vocabulary is frozen from archived edges with endpoints created before W4.
A project can provide a repository-specific Jira catalogue through the dataset
configuration key `repository_label_definitions`. The manifest itemizes later-only types excluded from the closed-set cohort,
mirrors, conflicts, missing creation text, and the hard-negative sampling protocol.

Predictions are made in the repository's fine-grained vocabulary and then mapped
to one of the six final categories. In prediction JSONL, `predicted_label` is
the fine prediction and `final_label` is the projected category. For example,
`Block` and `Cause` both map to `Temporal/Causal`, and `No-Link` maps to `None`.
Labeled evaluation rows also include `final_gold_label`. Formal reports retain
fine-label metrics and add separate six-class metrics. For any new Jira type,
define its destination in the dataset configuration's `fine_to_broad` map.

The default paper run selects each repository's initial adapters and fits its
confidence calibration on W4. It simulates analyst feedback with eligible W5–W28
gold labels, including a seeded 5% audit of auto-accepted predictions, rounded up
within each nonempty sprint. The fixed confidence thresholds are 0.4 and 0.8.
Inference, retrieval, and model updates freeze after W28. Add `--feedback-mode human`
for signed review CSVs and rerun the same configuration with `--resume`.

- `--suite ablations` compares full HAILink, single Proposer, no collaboration, and no augmentation on the same four splits.
- `--suite online_learning` compares Static, RAG-only, LoRA-only, and full adaptation. The variants reuse verified initial adapter artifacts. The summary includes a per-sprint CSV.
- `--suite grid` runs the 64 threshold and refresh-interval sensitivity configurations. Held-out contrasts are descriptive.
- `--aggregate-only` rebuilds the suite report after annotation sheets are completed. The RQ3 quality sample is drawn from qualified generated pairs. Pending review counts are included in the summary.

Formal baselines can also run independently, for example
`python scripts/evaluation/run_paper_baseline.py tfidf --out outputs/tfidf`.
The three supervised baselines train on W1–W28 gold labels. The TLDBERT reproduction
adapts general BERT with masked language modeling on distinct pre-test Jira issue
texts outside the held-out endpoints, then fine-tunes for classification. The report
records the backbone revision, corpus hash, and training settings.

Use `--manifest data/processed/splits/formal_manifest.json` with the standalone
prediction validator or evaluator for formal labels. The evaluator also accepts
`--reviewed-no-link` with independently reviewed held-out `pair_id` and `label`
decisions to compare results against the corrected evaluation labels.
