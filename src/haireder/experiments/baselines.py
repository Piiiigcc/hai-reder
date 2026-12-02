"""Supervision-matched baselines for the held-out pair cohort."""

import json
import math
from datetime import datetime
from itertools import product
from string import ascii_letters, ascii_uppercase, digits
from pathlib import Path

from haireder.baselines.tfidf_logreg import TfidfLogRegBaseline
from haireder.taxonomy import active_labels
from haireder.utils.io import write_json, write_jsonl
from haireder.utils.model_versions import revision_kwargs
from .bert import train_and_predict
from .evaluation import (
    aggregate_final_category_metrics,
    aggregate_repository_evaluations,
    evaluation,
    final_category_metrics,
    project_final_labels,
    reject_substituted_turns,
    validate_predictions,
)
from .review import fingerprint


def unordered_pair(row):
    return row["repo"], *sorted((row["issue_i"]["id"], row["issue_j"]["id"]))


def cumulative_supervision(initial, accepted, test):
    if any(r["split"] != "train" for r in initial) or any(
        r["split"] != "test" for r in test
    ):
        raise ValueError("Invalid training or held-out split")
    rows = list(initial)
    for r in accepted:
        reject_substituted_turns(r)
        if (
            r["split"] != "online"
            or r.get("analyst_simulation")
            or r.get("decision_path")
            not in ("low_review", "medium_review", "medium_promoted", "high_auto")
            or r.get("accepted_label") not in active_labels()
        ):
            raise ValueError("Unverified online supervision")
        if r["decision_path"] in ("low_review", "medium_review"):
            receipt = r.get("review_detail") or {}
            if (
                r.get("human_reviewed") is not True
                or receipt.get("pair_id") != r["pair_id"]
                or receipt.get("accepted_label") != r["accepted_label"]
                or not all(
                    str(receipt.get(k) or "").strip()
                    for k in (
                        "reviewer",
                        "reviewed_at",
                        "rationale",
                        "item_hash",
                        "batch_id",
                    )
                )
                or datetime.fromisoformat(
                    receipt["reviewed_at"].replace("Z", "+00:00")
                ).tzinfo
                is None
            ):
                raise ValueError("Human supervision requires a signed matching review")
        elif (
            r.get("human_reviewed") is not False
            or r.get("predicted_label") != r["accepted_label"]
        ):
            raise ValueError(
                "Automatic supervision must preserve the actual model prediction"
            )
        rows.append(dict(r, label=r["accepted_label"]))
    keys = {r["pair_id"] for r in rows}
    if (
        len(keys) != len(rows)
        or keys & {r["pair_id"] for r in test}
        or {unordered_pair(r) for r in rows} & {unordered_pair(r) for r in test}
    ):
        raise ValueError("Duplicate supervision or held-out overlap")
    return rows


PAPER_BASELINES = ("tfidf", "bert", "tldbert", "zero_shot")
PAPER_BASELINE_BATCH_SIZE = 4
BERT_BASE = "google-bert/bert-base-uncased"


def full_supervision(splits):
    """Return every pre-test gold-labelled pair from one repository."""
    ranges = {"train": range(1, 4), "validation": range(4, 5), "online": range(5, 29)}
    rows = []
    for split, windows in ranges.items():
        for row in splits[split]:
            if (
                row["split"] != split
                or row["window"] not in {f"W{i}" for i in windows}
                or row["label"] not in active_labels()
            ):
                raise ValueError(
                    "Baseline supervision must be gold-labelled W1–W28 candidates"
                )
            rows.append(row)
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate full-supervision candidates")
    test = splits["test"]
    if len({r["repo"] for r in [*rows, *test]}) != 1:
        raise ValueError(
            "Baseline supervision and evaluation require a single repository"
        )
    if {r["pair_id"] for r in rows} & {r["pair_id"] for r in test} or {
        unordered_pair(r) for r in rows
    } & {unordered_pair(r) for r in test}:
        raise ValueError("Held-out pair in baseline supervision")
    return rows


def prediction(row, probabilities, name):
    if (
        len(probabilities) != len(active_labels())
        or any(not 0 <= p <= 1 for p in probabilities)
        or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5)
    ):
        raise ValueError(f"Invalid class probabilities for {row['pair_id']}")
    idx = max(range(len(active_labels())), key=probabilities.__getitem__)
    return dict(
        pair_id=row["pair_id"],
        repo=row["repo"],
        window=row["window"],
        split=row["split"],
        issue_i=row["issue_i"],
        issue_j=row["issue_j"],
        gold_label=row["label"],
        predicted_label=active_labels()[idx],
        confidence=float(probabilities[idx]),
        probabilities=dict(zip(active_labels(), map(float, probabilities))),
        method=name,
    )


def zero_shot_choices(tokenizer):
    """Assign unique one-token answer codes without introducing prefix-biased choices."""
    distinct = {}
    codes = [
        *ascii_uppercase,
        *digits,
        *ascii_letters[:26],
        *("".join(pair) for pair in product(ascii_uppercase, repeat=2)),
    ]
    labels = active_labels()
    for code in codes:
        tokens = tokenizer.encode(code, add_special_tokens=False)
        if len(tokens) == 1:
            distinct.setdefault(tokens[0], code)
        if len(distinct) == len(labels):
            return dict(zip(distinct.values(), labels, strict=True)), list(distinct)
    raise ValueError("Tokenizer lacks enough distinct single-token label codes")


def zero_prefix(tokenizer, row, choices=None):
    texts = [
        tokenizer.decode(
            tokenizer.encode(row[k]["text"], add_special_tokens=False)[:750]
        )
        for k in ("issue_i", "issue_j")
    ]
    question = (
        "Select the dependency label. Reply with its code only. "
        + json.dumps(
            choices if choices is not None else zero_shot_choices(tokenizer)[0],
            ensure_ascii=False,
        )
        + "\nRequirement A: "
        + texts[0]
        + "\nRequirement B: "
        + texts[1]
    )
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(chat, add_special_tokens=False)


def zero_predictions(test, model_name, *, device="cpu", model_config=None):
    """Classify by next-token likelihood over unique answer codes."""
    from haireder.training.lora_trainer import _build_inference_model_kwargs
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, **revision_kwargs(model_name))
    kwargs = _build_inference_model_kwargs(model_config)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, **revision_kwargs(model_name), **kwargs
    )
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()
    result = []
    choices, answer_tokens = zero_shot_choices(tokenizer)
    for row in test:
        prefix = zero_prefix(tokenizer, row, choices)
        with torch.inference_mode():
            logits = model(torch.tensor([prefix], device=model.device)).logits[0, -1]
            scores = logits[answer_tokens]
            result.append(
                prediction(
                    row,
                    scores.float().softmax(0).cpu().tolist(),
                    "zero_shot_choice_likelihood",
                )
            )
    return result, dict(
        model=model_name,
        **revision_kwargs(model_name),
        adapter=None,
        train_examples=0,
        choices=choices,
    )


def aggregate_baseline_metrics(repositories, rows):
    result = aggregate_repository_evaluations(repositories)
    if repositories and all(
        "final_categories" in metrics for metrics in repositories.values()
    ):
        result["final_categories"] = aggregate_final_category_metrics(
            {
                repo: metrics["final_categories"]
                for repo, metrics in repositories.items()
            },
            rows,
        )
    return result


def baseline_results(rows, final_labels):
    metrics = evaluation(rows)
    if final_labels is not None:
        rows = [project_final_labels(r, final_labels) for r in rows]
        metrics["final_categories"] = final_category_metrics(rows)
    return rows, metrics


def run_baseline(
    method,
    initial,
    accepted,
    test,
    directory,
    *,
    device="cpu",
    model_cfg=None,
    bert_model=BERT_BASE,
    zero_model="Qwen/Qwen2.5-7B-Instruct",
    epochs=None,
    batch_size=8,
    test_total=None,
    gold_supervision=None,
    final_labels=None,
    held_out=None,
    manifest=None,
):
    test_total = len(test) if test_total is None else test_total
    if not 0 < len(test) <= test_total:
        raise ValueError("Invalid baseline evaluation coverage")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    training = (
        []
        if method == "zero_shot"
        else (
            gold_supervision
            if gold_supervision is not None
            else cumulative_supervision(initial, accepted, test)
        )
    )
    if method == "tfidf":
        model = TfidfLogRegBaseline().fit(training)
        rows = model.predict_rows(test)
        detail = {
            "features_per_side": len(model.pipeline.named_steps["tfidf"].vocabulary_)
        }
    elif method in {"bert", "tldbert"}:
        formal = gold_supervision is not None
        if method == "tldbert" and not formal:
            raise ValueError("TLDBERT requires full pre-test gold supervision")
        held_out = test if held_out is None else held_out
        if method == "tldbert" and (
            len(held_out) != test_total
            or len({r["pair_id"] for r in held_out}) != test_total
            or not {r["pair_id"] for r in test} <= {r["pair_id"] for r in held_out}
        ):
            raise ValueError(
                "TLDBERT requires the full held-out cohort for endpoint exclusion"
            )
        probabilities, detail = train_and_predict(
            method,
            training,
            test,
            held_out,
            directory,
            bert_model,
            epochs=(30 if formal else 3) if epochs is None else epochs,
            batch_size=batch_size,
            device=device,
            formal=formal,
            manifest=manifest,
        )
        name = "bert_finetuned" if method == "bert" else "tldbert_jira_adapted"
        rows = [
            prediction(row, p, name) for row, p in zip(test, probabilities, strict=True)
        ]
    elif method == "zero_shot":
        rows, detail = zero_predictions(
            test, zero_model, device=device, model_config=model_cfg
        )
    else:
        raise ValueError(method)
    validate_predictions(test, rows)
    rows, metrics = baseline_results(rows, final_labels)
    write_jsonl(directory / "predictions.jsonl", rows)
    write_json(directory / "metrics.json", metrics)
    write_json(
        directory / "supervision.json",
        dict(
            method=method,
            training_count=len(training),
            supervision_protocol=(
                "zero_shot"
                if method == "zero_shot"
                else (
                    "pre_test_gold_W1_W28"
                    if gold_supervision is not None
                    else "accepted_diagnostic_labels"
                )
            ),
            train_hash=fingerprint([(r["pair_id"], r["label"]) for r in training]),
            test_hash=fingerprint(test),
            test_total=test_total,
            evaluated=len(rows),
            test_scope="full" if len(rows) == test_total else "diagnostic_subset",
            **detail,
        ),
    )


def zero_mlx_predictions(test, model_name, *, batch_size=4):
    """Score all six choices on the quantized Qwen backbone using causal right padding."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from haireder.utils.llm_client import MLXClient

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    mx.set_cache_limit(96 * 2**20)
    mx.set_memory_limit(
        min(7 * 2**30, mx.device_info()["max_recommended_working_set_size"])
    )
    model, tokenizer = MLXClient(model_name).bundle()
    if model.model_type != "qwen2":
        raise ValueError("The Apple acceleration path targets the Qwen2 family")
    choices, words = zero_shot_choices(tokenizer)
    sequences = [zero_prefix(tokenizer, r, choices) for r in test]
    order = sorted(range(len(test)), key=lambda i: len(sequences[i]))
    out = [None] * len(order)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        lengths = [len(sequences[i]) for i in indices]
        width = max(lengths)
        ids = mx.array(
            [
                sequences[i] + [tokenizer.eos_token_id] * (width - len(sequences[i]))
                for i in indices
            ]
        )
        cache = make_prompt_cache(model)
        # Keep long Jira prompts bounded while preserving all causal positions.
        for begin in range(0, width, 256):
            end = min(begin + 256, width)
            hidden = model.model(ids[:, begin:end], cache=cache)
            finished = [j for j, length in enumerate(lengths) if begin < length <= end]
            if finished:
                last = hidden[
                    mx.array(finished),
                    mx.array([lengths[j] - begin - 1 for j in finished]),
                ]
                logits = (
                    model.model.embed_tokens.as_linear(last)
                    if model.args.tie_word_embeddings
                    else model.lm_head(last)
                )
                probabilities = mx.softmax(
                    logits[:, words].astype(mx.float32), axis=-1
                ).tolist()
                for j, prob in zip(finished, probabilities, strict=True):
                    i = indices[j]
                    out[i] = prediction(
                        test[i], prob, "zero_shot_choice_likelihood_mlx4bit"
                    )
            mx.eval([layer.state for layer in cache])
        del cache, hidden
    return out, dict(
        model=model_name,
        **revision_kwargs(model_name),
        device="Apple MLX",
        quantization="4-bit group quantized",
        adapter=None,
        train_examples=0,
        choices=choices,
        causal_prefill_block=256,
    )
