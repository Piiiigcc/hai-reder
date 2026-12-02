"""Regression checks for chronological BERT baselines using only synthetic inputs."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from haireder.data.formal import file_hash
from haireder.experiments import baselines, bert
from haireder.taxonomy import NO_LINK, repository_taxonomy, use_taxonomy
from haireder.utils.io import read_jsonl, write_json, write_jsonl


REPO = "Synthetic"
LABELS = (
    "Block",
    "Cause",
    "Clone",
    "Depend",
    "Duplicate",
    "Epic",
    "Incorporate",
    "Relate",
    "Split",
    "Subtask",
    "Workflow",
    NO_LINK,
)


def pair(window, split, left, right, label="Block"):
    return {
        "pair_id": f"{window}-{left}-{right}",
        "repo": REPO,
        "window": window,
        "split": split,
        "label": label,
        "issue_i": {"id": left, "text": "parser option"},
        "issue_j": {"id": right, "text": "cli config"},
    }


def cohort(tmp_path):
    splits = {
        "train": [pair("W1", "train", "a", "b")],
        "validation": [pair("W4", "validation", "c", "d", NO_LINK)],
        "online": [pair("W26", "online", "late", "shared")],
        "test": [
            pair("W29", "test", "test-a", "test-b"),
            pair("W30", "test", "shared", "test-d", NO_LINK),
        ],
    }
    source = tmp_path / "jira.jsonl"
    records = [
        dict(
            source=repo,
            issue_key=key,
            created=date + "T00:00:00+00:00",
            creation_text={"summary": "parser option"},
        )
        for repo, key, date in (
            (REPO, "a", "2018-01-12"),
            (REPO, "a", "2018-01-12"),
            (REPO, "shared", "2018-01-12"),
            (REPO, "late", "2018-02-03"),
            (REPO, "test-a", "2018-02-05"),
            ("Other", "other", "2018-01-12"),
        )
    ]
    write_jsonl(source, records)
    files = {
        split: write_jsonl(tmp_path / f"formal_{split}.jsonl", rows)
        for split, rows in splits.items()
    }
    manifest = {
        "mode": "formal",
        "repositories": [REPO],
        "repository_label_definitions": {REPO: {name: name for name in LABELS}},
        "creation_snapshot": str(source),
        "inputs": {str(source): file_hash(source)},
        "artifacts": {path.name: file_hash(path) for path in files.values()},
        "split_counts": {split: len(rows) for split, rows in splits.items()},
        "windows": [
            dict(window=win, start_at=date + "T00:00:00+00:00")
            for win, date in (
                ("W1", "2018-01-11"),
                ("W25", "2018-02-01"),
                ("W29", "2018-02-05"),
            )
        ],
    }
    write_json(tmp_path / "formal_manifest.json", manifest)
    return manifest, splits


def test_jira_texts_obey_sprint_boundaries_and_full_holdout(tmp_path):
    manifest, splits = cohort(tmp_path)
    with use_taxonomy(
        repository_taxonomy(manifest["repository_label_definitions"][REPO])
    ):
        training = baselines.full_supervision(splits)
    dev_train, dev, boundary = bert.development_split(training)
    assert boundary == "W25"
    assert [row["window"] for row in dev] == ["W26"]
    assert [row["window"] for row in dev_train] == ["W1", "W4"]
    final, development, receipt = bert.jira_corpora(
        training, splits["test"], dev_train, boundary, manifest
    )
    assert [issue_id for issue_id, _ in final] == ["a", "late"]
    assert [issue_id for issue_id, _ in development] == ["a"]
    assert receipt["held_out_endpoints_excluded"] == 4
    Path(manifest["creation_snapshot"]).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot hash"):
        bert.jira_corpora(training, splits["test"], dev_train, boundary, manifest)


def test_offline_baseline_accepts_a_repository_without_w4_examples(tmp_path):
    from haireder.experiments.runner import repository_splits

    manifest, splits = cohort(tmp_path)
    splits["validation"] = []
    [(name, taxonomy, parts)] = list(repository_splits(manifest, splits))
    assert name == REPO
    with use_taxonomy(taxonomy):
        assert [row["window"] for row in baselines.full_supervision(parts)] == [
            "W1",
            "W26",
        ]


def test_gold_supervision_rejects_a_reversed_heldout_pair(tmp_path):
    manifest, splits = cohort(tmp_path)
    splits["train"].append(pair("W1", "train", "test-b", "test-a"))
    with use_taxonomy(
        repository_taxonomy(manifest["repository_label_definitions"][REPO])
    ):
        with pytest.raises(ValueError, match="Held-out pair"):
            baselines.full_supervision(splits)


def test_cli_strong_baselines_fit_predict_and_record_checkpoints(tmp_path, monkeypatch):
    from transformers import BertConfig, BertForPreTraining, BertTokenizer

    splits_dir = tmp_path / "cohort"
    _, splits = cohort(splits_dir)
    backbone = tmp_path / "tiny_bert"
    vocab = {
        word: i
        for i, word in enumerate(
            (
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "parser",
                "option",
                "cli",
                "config",
            )
        )
    }
    BertTokenizer(vocab=vocab).save_pretrained(backbone)
    BertForPreTraining(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=24,
            max_position_embeddings=256,
        )
    ).save_pretrained(backbone)

    script = (
        Path(__file__).resolve().parents[2] / "scripts/evaluation/run_paper_baseline.py"
    )
    spec = importlib.util.spec_from_file_location("paper_baseline_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def tiny_model(*args, **kwargs):
        return baselines.run_baseline(
            *args, **kwargs, bert_model=str(backbone), epochs=2
        )

    monkeypatch.setattr(cli, "run_baseline", tiny_model)
    for method in ("bert", "tldbert"):
        out = tmp_path / method
        argv = [
            str(script),
            method,
            "--data",
            str(splits_dir),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--limit",
            "1",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        assert cli.main() == 0
        (prediction,) = read_jsonl(out / "predictions.jsonl")
        assert prediction["pair_id"] == splits["test"][0]["pair_id"]
        assert prediction["final_gold_label"] == "Temporal/Causal"
        summary = json.loads((out / "metrics.json").read_text())
        assert summary["final_categories"]["pooled"]["count"] == 1
        receipt = json.loads((out / "supervision.json").read_text())[REPO]
        assert (
            receipt["training_count"],
            receipt["evaluated"],
            receipt["test_total"],
        ) == (3, 1, 2)
        assert receipt["model_selection"]["start_window"] == "W25"
        assert receipt["epochs"] == receipt["model_selection"]["selected_epoch"]
        assert len(receipt["model_selection"]["validation_macro_f1"]) == 2
        assert receipt["max_length"] == 192 and receipt["effective_batch_size"] == 96
        work = out / "repositories" / REPO / "training"
        assert (work / "classifier/model.safetensors").is_file()
        if method == "tldbert":
            assert receipt["jira_pretraining"]["issue_count"] == 2
            assert receipt["jira_pretraining"]["development"]["issue_count"] == 1
            assert receipt["jira_pretraining"]["development"]["masked_tokens"] >= 1
            assert (work / "mlm/model.safetensors").is_file()

        with monkeypatch.context() as m:

            def unexpected_fit(*args, **kwargs):
                pytest.fail("Completed training should be reused")

            m.setattr(bert, "fit_classifier", unexpected_fit)
            m.setattr(bert, "pretrain_jira_bert", unexpected_fit)
            # Remove the outer receipt to exercise reuse by the nested training stages.
            (out / "checkpoint.json").unlink()
            assert cli.main() == 0
            assert read_jsonl(out / "predictions.jsonl") == [prediction]

        (work / "classifier/fit.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="checkpoint or artifact mismatch"):
            cli.main()
