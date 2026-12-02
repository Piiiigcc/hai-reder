"""Chronological BERTLink and Jira-adapted TLDBERT training."""

import json
import math
from hashlib import sha256
from pathlib import Path

from haireder.data.formal import file_hash
from haireder.data.windowing import parse_jira_datetime, requirement_text
from haireder.taxonomy import active_labels
from haireder.utils.config import resolve_path
from haireder.utils.io import write_json
from haireder.utils.model_versions import revision_kwargs

from .review import fingerprint
from .stages import Stages, run_lock


DEVELOPMENT_WINDOW = 25
CLASSIFIER_TOKENS = 192
CLASSIFIER_BATCH_SIZE = 96
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.1
MLM_TOKENS = 256
MLM_PROBABILITY = 0.15
SEED = 42
SIDES = ("issue_i", "issue_j")


def development_split(training):
    """Reserve the last four pre-test sprints, or the last populated sprint."""
    windows = [int(row["window"][1:]) for row in training]
    boundary = DEVELOPMENT_WINDOW
    if not min(windows) < boundary <= max(windows):
        boundary = max(windows)
    if min(windows) == boundary:
        return training, [], None
    earlier = [
        r for r, window in zip(training, windows, strict=True) if window < boundary
    ]
    later = [
        r for r, window in zip(training, windows, strict=True) if window >= boundary
    ]
    return earlier, later, f"W{boundary}"


def jira_corpora(training, held_out, selection_train, boundary, manifest):
    """Build final and development MLM corpora without any held-out endpoints."""
    repo = training[0]["repo"]
    excluded = {r[side]["id"] for r in held_out for side in SIDES}

    def collect(issues):
        texts = {}
        for issue_id, text in issues:
            if issue_id in excluded or not text.strip():
                continue
            if texts.setdefault(issue_id, text) != text:
                raise ValueError(
                    f"Conflicting creation text for {repo} issue {issue_id}"
                )
        return sorted(texts.items())

    snapshot = (manifest or {}).get("creation_snapshot")
    if snapshot is None:

        def endpoints(rows):
            return ((r[side]["id"], r[side]["text"]) for r in rows for side in SIDES)

        return (
            collect(endpoints(training)),
            collect(endpoints(selection_train)) if boundary else [],
            dict(
                source="pre-test pair endpoints",
                held_out_endpoints_excluded=len(excluded),
            ),
        )

    if snapshot not in manifest.get("inputs", {}):
        raise ValueError(
            "TLDBERT requires a creation snapshot verified by the cohort manifest"
        )
    windows = {
        row["window"]: parse_jira_datetime(row["start_at"])
        for row in manifest.get("windows", [])
    }
    start, stop = windows.get("W1"), windows.get("W29")
    dev_stop = windows.get(boundary)
    if not (start and stop and start < stop) or (
        boundary is not None and not (dev_stop and start < dev_stop < stop)
    ):
        raise ValueError("Invalid formal calendar for TLDBERT pretraining")
    final_issues = []
    dev_issues = []
    digest = sha256()
    with resolve_path(snapshot).open("rb") as handle:
        for line in handle:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["source"] != repo or row["issue_key"] in excluded:
                continue
            created = parse_jira_datetime(row["created"])
            if created is None:
                raise ValueError(
                    f"Invalid creation timestamp for {repo} issue {row['issue_key']}"
                )
            if start <= created < stop:
                issue = row["issue_key"], requirement_text(row)
                final_issues.append(issue)
                if dev_stop is not None and created < dev_stop:
                    dev_issues.append(issue)
    if digest.hexdigest() != manifest["inputs"][snapshot]:
        raise ValueError(
            "TLDBERT creation snapshot hash differs from the cohort manifest"
        )
    return (
        collect(final_issues),
        collect(dev_issues),
        dict(
            source="manifest Jira creation snapshot",
            snapshot_sha256=manifest["inputs"][snapshot],
            start=start.isoformat(),
            end_exclusive=stop.isoformat(),
            development_end_exclusive=dev_stop.isoformat() if dev_stop else None,
            held_out_endpoints_excluded=len(excluded),
        ),
    )


def pretrain_jira_bert(records, model_name, destination, *, device, batch_size):
    """Continue BERT on masked Jira tokens and save a reusable MLM checkpoint."""
    import torch
    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        set_seed,
    )

    if not records:
        raise ValueError(
            "TLDBERT requires pre-test Jira creation texts outside held-out endpoints"
        )
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **revision_kwargs(model_name))
    model = AutoModelForMaskedLM.from_pretrained(
        model_name, **revision_kwargs(model_name)
    ).to(device)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm_probability=MLM_PROBABILITY, seed=SEED
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    order = torch.randperm(len(records), generator=torch.Generator().manual_seed(SEED))
    steps = 0
    masked_tokens = 0
    model.train()
    for indices in order.split(batch_size):
        # Keep a copy of the original tokens for the all-unmasked case.
        data = tokenizer(
            [records[i][1] for i in indices.tolist()],
            truncation=True,
            max_length=MLM_TOKENS,
            padding=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        features = [
            {k: v[i].tolist() for k, v in data.items()} for i in range(len(indices))
        ]
        batch = collator(features)
        masked = int((batch["labels"] != -100).sum().item())
        if masked == 0:
            eligible = (
                data["attention_mask"].bool() & ~data["special_tokens_mask"].bool()
            )
            positions = eligible.nonzero()
            if not len(positions):
                continue
            i, j = positions[0]
            batch["labels"][i, j] = data["input_ids"][i, j]
            batch["input_ids"][i, j] = tokenizer.mask_token_id
            masked = 1
        optimizer.zero_grad(set_to_none=True)
        loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        masked_tokens += masked
    if not steps:
        raise RuntimeError("TLDBERT masked language modeling performed no optimization")
    model.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
    return dict(
        method="jira_masked_language_modeling",
        base_model=model_name,
        **revision_kwargs(model_name),
        issue_count=len(records),
        corpus_hash=fingerprint(records),
        optimizer_steps=steps,
        masked_tokens=masked_tokens,
        epochs=1,
        seed=SEED,
        batch_size=batch_size,
        max_length=MLM_TOKENS,
        mlm_probability=MLM_PROBABILITY,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def tokenize_pairs(tokenizer, rows):
    return tokenizer(
        [r["issue_i"]["text"] for r in rows],
        [r["issue_j"]["text"] for r in rows],
        return_tensors="pt",
        padding=True,
        truncation="longest_first",
        max_length=CLASSIFIER_TOKENS,
    )


def classifier_scores(model, tokenizer, rows, *, device, batch_size):
    import torch

    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset : offset + batch_size]
            inputs = tokenize_pairs(tokenizer, batch).to(device)
            scores = model(**inputs).logits.float().softmax(dim=1)
            yield from scores.cpu().tolist()


def fit_classifier(
    training, validation, backbone, *, epochs, device, batch_size, output=None
):
    import torch
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(SEED)
    label_ids = {name: index for index, name in enumerate(active_labels())}
    tokenizer = AutoTokenizer.from_pretrained(backbone, **revision_kwargs(backbone))
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone,
        **revision_kwargs(backbone),
        num_labels=len(label_ids),
        id2label={i: label for label, i in label_ids.items()},
        label2id=label_ids,
        problem_type="single_label_classification",
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    generator = torch.Generator().manual_seed(SEED)
    effective_batch_size = max(CLASSIFIER_BATCH_SIZE, batch_size)
    validation_f1 = []
    losses = []
    steps = 0
    for _ in range(epochs):
        model.train()
        loss_sum = torch.zeros((), device=device)
        order = torch.randperm(len(training), generator=generator)
        for group in order.split(effective_batch_size):
            optimizer.zero_grad(set_to_none=True)
            for indices in group.split(batch_size):
                batch = [training[i] for i in indices.tolist()]
                inputs = tokenize_pairs(tokenizer, batch).to(device)
                targets = torch.tensor(
                    [label_ids[r["label"]] for r in batch], device=device
                )
                loss = model(**inputs, labels=targets).loss
                (loss * (len(batch) / len(group))).backward()
                loss_sum += loss.detach() * len(batch)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
        losses.append(float(loss_sum.item() / len(training)))
        if validation:
            scores = classifier_scores(
                model, tokenizer, validation, device=device, batch_size=batch_size
            )
            guesses = [max(range(len(p)), key=p.__getitem__) for p in scores]
            validation_f1.append(
                float(
                    f1_score(
                        [label_ids[r["label"]] for r in validation],
                        guesses,
                        labels=list(label_ids.values()),
                        average="macro",
                        zero_division=0,
                    )
                )
            )
    if output is not None:
        model.save_pretrained(output)
        tokenizer.save_pretrained(output)
    return dict(
        epochs=epochs,
        steps=steps,
        seed=SEED,
        initial_loss=losses[0],
        final_loss=losses[-1],
        validation_macro_f1=validation_f1,
        max_length=CLASSIFIER_TOKENS,
        batch_size=batch_size,
        effective_batch_size=effective_batch_size,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def train_and_predict(
    method,
    training,
    test,
    held_out,
    directory,
    model_name,
    *,
    epochs,
    batch_size,
    device,
    formal,
    manifest,
):
    """Tune on pre-test data, refit, and reload the recorded classifier for inference."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not training or epochs < 1 or batch_size < 1:
        raise ValueError(
            "BERT requires nonempty training and positive epochs and batch size"
        )
    dev_train, dev, boundary = (
        development_split(training) if formal else (training, [], None)
    )
    corpus_metadata = None
    dev_corpus = []
    if method == "tldbert":
        final_corpus, dev_corpus, corpus_metadata = jira_corpora(
            training, held_out, dev_train, boundary, manifest
        )
    work = Path(directory) / "training"
    identity = fingerprint(
        [
            file_hash(__file__),
            method,
            training,
            model_name,
            revision_kwargs(model_name),
            active_labels(),
            epochs,
            batch_size,
            device,
            formal,
            [r[side]["id"] for r in held_out for side in SIDES]
            if method == "tldbert"
            else None,
            corpus_metadata,
        ]
    )
    fit_args = dict(batch_size=batch_size, device=device)
    with run_lock(work):
        stages = Stages(work, identity)

        def adapt(stage, corpus):
            path = work / stage

            def train():
                receipt = pretrain_jira_bert(corpus, model_name, path, **fit_args)
                write_json(path / "pretraining.json", receipt)
                return sorted(p for p in path.iterdir() if p.is_file())

            commit = stages.run(stage, "mlm", fingerprint(corpus), train)
            return (
                str(path),
                commit,
                json.loads((path / "pretraining.json").read_text()),
            )

        dev_backbone, dev_commit = model_name, identity
        dev_pretraining = None
        select_on_dev = bool(dev) and (method == "bert" or bool(dev_corpus))
        if method == "tldbert" and select_on_dev:
            dev_backbone, dev_commit, dev_pretraining = adapt(
                "development_mlm", dev_corpus
            )

        selection_path = work / "selection.json"

        def select():
            if select_on_dev:
                metrics = fit_classifier(
                    dev_train, dev, dev_backbone, epochs=epochs, **fit_args
                )
                scores = metrics["validation_macro_f1"]
                if len(scores) != epochs or any(not math.isfinite(s) for s in scores):
                    raise RuntimeError("Invalid development macro-F1 history")
                selected_epoch = max(
                    range(1, epochs + 1), key=lambda epoch: scores[epoch - 1]
                )
                policy = "repository_fine_label_macro_f1"
            else:
                scores = []
                selected_epoch = min(3, epochs) if formal else epochs
                policy = "fixed_diagnostic_epochs"
                if formal:
                    policy = (
                        "no_development_mlm_corpus"
                        if dev
                        else "single_pretest_window_default"
                    )
            return [
                write_json(
                    selection_path,
                    dict(
                        policy=policy,
                        start_window=boundary,
                        selected_epoch=selected_epoch,
                        development_training_count=len(dev_train),
                        development_count=len(dev),
                        validation_macro_f1=scores,
                    ),
                )
            ]

        selection_commit = stages.run("selection", "classifier", dev_commit, select)
        selection = json.loads(selection_path.read_text())
        final_backbone, final_commit = model_name, identity
        detail = dict(
            model=model_name, **revision_kwargs(model_name), model_selection=selection
        )
        if method == "tldbert":
            final_backbone, final_commit, receipt = adapt("mlm", final_corpus)
            detail["jira_pretraining"] = dict(
                receipt, **corpus_metadata, development=dev_pretraining
            )

        classifier = work / "classifier"

        def refit():
            receipt = fit_classifier(
                training,
                [],
                final_backbone,
                epochs=selection["selected_epoch"],
                output=classifier,
                **fit_args,
            )
            write_json(classifier / "fit.json", receipt)
            return sorted(p for p in classifier.iterdir() if p.is_file())

        stages.run("refit", "classifier", [final_commit, selection_commit], refit)
        detail.update(json.loads((classifier / "fit.json").read_text()))
        model = AutoModelForSequenceClassification.from_pretrained(classifier).to(
            device
        )
        if model.config.id2label != dict(enumerate(active_labels())):
            raise ValueError(
                "Saved classifier label vocabulary does not match the repository"
            )
        tokenizer = AutoTokenizer.from_pretrained(classifier)
        scores = list(classifier_scores(model, tokenizer, test, **fit_args))
    return scores, detail
