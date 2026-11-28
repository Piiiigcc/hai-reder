"""Chronological uncertainty-first review with two resumable human handoffs."""

import json
import math
from collections import Counter
from pathlib import Path

from haireder.online_learning.analyst import simulate_analyst_review
from haireder.online_learning.pool_manager import (
    build_pool_record,
    update_pool_snapshot,
)
from haireder.utils.io import read_jsonl, write_json, write_jsonl
from haireder.taxonomy import active_labels
from .evaluation import project_final_labels, reject_substituted_turns, review_workload
from .review import review_queue, read_decisions, fingerprint


def reviewed(row, decision, kind, *, simulated_label=None):
    path = kind if kind == "high_audit" else kind + "_review"
    if simulated_label is not None:
        result = simulate_analyst_review(
            {"predicted_label": row["predicted_label"], "label": simulated_label},
            decision_path=path,
            review_source=path,
        )
        return dict(
            row,
            **dict(
                result,
                label_source="simulated_oracle",
                validated=True,
                promoted_to_high=row.get("promoted_to_high", False),
            ),
        )
    accepted = decision["accepted_label"]
    return dict(
        row,
        accepted_label=accepted,
        label=accepted,
        review_detail=decision,
        decision_path=path,
        review_source=path,
        validated=True,
        label_source="human_review",
        human_reviewed=True,
        analyst_simulation=False,
        analyst_status=(
            "confirmed" if accepted == row["predicted_label"] else "corrected"
        ),
    )


def auto(row, promoted=False):
    return dict(
        row,
        accepted_label=row["predicted_label"],
        label=row["predicted_label"],
        human_reviewed=False,
        analyst_simulation=False,
        validated=False,
        label_source="model_prediction",
        promoted_to_high=promoted,
        decision_path="medium_promoted" if promoted else "high_auto",
        review_source="automatic",
        analyst_status="auto_accepted",
    )


def records(rows, sequence):
    return [
        build_pool_record(
            r,
            pool_sequence=sequence + i,
            has_transcript=bool((r.get("transcript") or {}).get("rounds")),
        )
        for i, r in enumerate(rows)
    ]


def process_sprint(
    predictions,
    pool,
    previous_counts,
    config,
    directory,
    batch_id,
    reinfer,
    *,
    sequence=0,
    simulated_labels=None,
    update_retrieval=True,
    final_labels=None,
):
    directory = Path(directory)
    if (
        not predictions
        or len({r["pair_id"] for r in predictions}) != len(predictions)
        or len({r["window"] for r in predictions}) != 1
    ):
        raise ValueError("Each sprint requires one unique prediction per candidate")
    n = int(predictions[0]["window"][1:])
    if any(int(r["window"][1:]) >= n for r in pool):
        raise ValueError("Starting pool contains current or future evidence")
    low = [r for r in predictions if r["confidence_region"] == "low"]
    medium = [r for r in predictions if r["confidence_region"] == "medium"]
    high = [r for r in predictions if r["confidence_region"] == "high"]
    if len(low) + len(medium) + len(high) != len(predictions):
        raise ValueError("Unrecognized confidence region")

    def review(rows, kind, identity):
        if simulated_labels is not None:
            return [
                reviewed(r, None, kind, simulated_label=simulated_labels[r["pair_id"]])
                for r in rows
            ]
        decisions = read_decisions(review_queue(directory / kind, identity, kind, rows))
        return [reviewed(r, decisions[r["pair_id"]], kind) for r in rows]

    low_done = review(low, "low", batch_id)
    context = pool + records(low_done, sequence) if update_retrieval else pool
    # Keep all current low decisions in working memory regardless of long-term class quotas.
    medium_path = directory / "medium_predictions.jsonl"
    receipt = directory / "reinference.json"
    key = fingerprint([batch_id, medium, context])
    committed = receipt.exists()
    if committed:
        state = json.loads(receipt.read_text())
        corrected = read_jsonl(medium_path)
        if state != {"inputs": key, "outputs": fingerprint(corrected)}:
            raise ValueError("Re-inference evidence or its low-review context changed")
    else:
        corrected = reinfer(medium, context) if medium else []

    if [r["pair_id"] for r in corrected] != [r["pair_id"] for r in medium]:
        raise ValueError("Re-inference coverage mismatch")
    for old, new in zip(medium, corrected, strict=True):
        reject_substituted_turns(new)
        if (
            any(
                new.get(k) != old.get(k)
                for k in ("repo", "window", "split", "issue_i", "issue_j")
            )
            or new.get("predicted_label") not in active_labels()
            or new.get("confidence_region") not in {"low", "medium", "high"}
            or type(new.get("confidence")) not in (int, float)
            or not 0 <= new["confidence"] <= 1
            or new.get("error")
        ):
            raise ValueError(f"Invalid re-inference for {old['pair_id']}")
    if not committed:
        write_jsonl(medium_path, corrected)
        write_json(receipt, {"inputs": key, "outputs": fingerprint(corrected)})
    remaining = [r for r in corrected if r["confidence_region"] != "high"]
    medium_done = review(remaining, "medium", fingerprint([batch_id, low_done]))
    automatic = [auto(r) for r in high] + [
        auto(r, True) for r in corrected if r["confidence_region"] == "high"
    ]
    fraction = config.get("high_audit_fraction", 0.0)
    if not 0 <= fraction <= 1:
        raise ValueError("Invalid high-confidence audit fraction")
    audit_count = math.ceil(fraction * len(automatic))
    audit_order = sorted(
        automatic,
        key=lambda r: fingerprint(
            [config.get("audit_seed", 42), r["repo"], n, r["pair_id"]]
        ),
    )
    audited = (
        review(
            audit_order[:audit_count],
            "high_audit",
            fingerprint([batch_id, audit_order[:audit_count]]),
        )
        if audit_count
        else []
    )
    audited_by_id = {r["pair_id"]: r for r in audited}
    merged = (
        low_done + medium_done + [audited_by_id.get(r["pair_id"], r) for r in automatic]
    )
    acceptance_order = {r["pair_id"]: i for i, r in enumerate(merged)}
    accepted = sorted(
        merged,
        key=lambda r: (
            max(str(r[side].get("created") or "") for side in ("issue_i", "issue_j")),
            acceptance_order[r["pair_id"]],
        ),
    )
    if final_labels is not None:
        accepted = [project_final_labels(r, final_labels) for r in accepted]
    counts = Counter(r["accepted_label"] for r in accepted)
    bounded, quota = (
        update_pool_snapshot(
            pool,
            records(accepted, sequence),
            capacity=config["pool_capacity"],
            recency_partition_ratio=config["recency_partition_ratio"],
            difficulty_partition_ratio=config["difficulty_partition_ratio"],
            quota_label_counts=previous_counts,
        )
        if update_retrieval
        else (pool, None)
    )
    write_jsonl(directory / "accepted.jsonl", accepted)
    write_jsonl(directory / "pool.jsonl", bounded)
    write_json(
        directory / "summary.json",
        dict(
            review_workload(accepted, simulated_labels),
            accepted_counts=counts,
            quota=quota,
        ),
    )
    return accepted, bounded
