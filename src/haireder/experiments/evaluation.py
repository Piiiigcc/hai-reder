"""Coverage, calibration, selective risk, and review workload for formal runs."""

from collections import Counter
from itertools import groupby
import math

from haireder.confidence.calibration import fit_confidence_calibrator
from haireder.confidence.signals import assign_confidence_region, compute_raw_confidence
from haireder.confidence.weight_search import search_confidence_weights
from haireder.evaluation.metrics import compute_metrics
from haireder.taxonomy import LABELS, active_labels
from .review import fingerprint


INFERENCE_FIELDS = ("pair_id", "repo", "window", "split", "issue_i", "issue_j")


def reject_substituted_turns(row):
    trace = row.get("transcript") or row
    turns = [row, trace.get("judge") or {}, trace.get("proposer") or {}]
    for round_ in trace.get("rounds") or []:
        turns.extend([round_.get("proposer") or {}, round_.get("critic") or {}])
    for turn in turns:
        parsed = turn.get("parsed_output") or {}
        if (
            turn.get("error")
            or turn.get("is_fallback_generation")
            or turn.get("repair_applied")
            or turn.get("proposer_is_fallback")
            or turn.get("critic_is_fallback")
            or turn.get("analyst_simulation")
            or turn.get("re_infer_source") == "placeholder_deterministic"
            or parsed.get("is_fallback_generation")
            or parsed.get("repair_applied")
        ):
            raise ValueError(
                f"Unobserved or substituted role output for {row.get('pair_id')}"
            )


def validate_predictions(inputs, predictions, *, require_entities=True, labelled=True):
    expected = {r["pair_id"]: r for r in inputs}
    keys = [r["pair_id"] for r in predictions]
    if (
        not inputs
        or len(expected) != len(inputs)
        or len(set(keys)) != len(keys)
        or set(keys) != set(expected)
    ):
        raise ValueError(
            f"Prediction coverage mismatch: {len(predictions)} predictions for {len(inputs)} input rows"
        )
    for p in predictions:
        reject_substituted_turns(p)
        r = expected[p["pair_id"]]
        if (
            (("label" in r or labelled) and r.get("label") not in active_labels())
            or p.get("predicted_label") not in active_labels()
            or (labelled and p.get("gold_label") != r["label"])
            or (not labelled and {"gold_label", "label", "final_gold_label"} & p.keys())
            or p.get("error")
        ):
            raise ValueError(f"Invalid prediction {p['pair_id']}")
        if (
            type(p.get("confidence")) not in (float, int)
            or not 0 <= p["confidence"] <= 1
            or any(r.get(key) != p.get(key) for key in ("repo", "window", "split"))
        ):
            raise ValueError(f"Prediction metadata mismatch for {p['pair_id']}")
        if require_entities and any(r[k] != p.get(k) for k in ("issue_i", "issue_j")):
            raise ValueError(f"Prediction endpoint mismatch for {p['pair_id']}")


def project_final_labels(row, mapping):
    """Attach coarse labels after fine-grained decisions have already been made."""
    projected = dict(row, final_label=mapping[row["predicted_label"]])
    if "gold_label" in row:
        projected["final_gold_label"] = mapping[row["gold_label"]]
    if "accepted_label" in row:
        projected["final_accepted_label"] = mapping[row["accepted_label"]]
    return projected


def final_category_metrics(rows):
    """Evaluate the projected outcomes independently of fine-label calibration."""
    return compute_metrics(
        [
            dict(
                row,
                predicted_label=row["final_label"],
                gold_label=row["final_gold_label"],
            )
            for row in rows
        ],
        labels=LABELS,
    )


def aggregate_final_category_metrics(repositories, rows):
    result = aggregate_repository_evaluations(repositories)
    return dict(result, pooled=final_category_metrics(rows))


def fit_bundle(
    rows, *, step=0.1, n_bins=10, include_agreement=True, repository_labels=None
):
    if not rows or any(r["split"] != "validation" or r["window"] != "W4" for r in rows):
        raise ValueError("Calibration requires W4 validation predictions")
    for row in rows:
        labels = (
            active_labels()
            if repository_labels is None
            else repository_labels.get(row.get("repo"), ())
        )
        if (
            row["gold_label"] not in labels
            or row["predicted_label"] not in labels
            or any(
                type(row.get(signal)) not in (int, float) or not 0 <= row[signal] <= 1
                for signal in ("s1", "s2", "s3")
            )
        ):
            raise ValueError("Invalid W4 labels or signals")
    search = search_confidence_weights(
        rows, step=step, n_bins=n_bins, include_agreement=include_agreement
    )
    weights = search["best_weights"]
    scores = [raw_score(r, weights) for r in rows]
    model = fit_confidence_calibrator(
        scores, [r["gold_label"] for r in rows], [r["predicted_label"] for r in rows]
    )
    degenerate = model.mode != "platt" or max(scores) == min(scores)
    if degenerate:
        n_correct = sum(r["gold_label"] == r["predicted_label"] for r in rows)
        slope = 0.0
        intercept = math.log((n_correct + 0.5) / (len(rows) - n_correct + 0.5))
    else:
        slope = float(model.estimator.coef_[0, 0])
        intercept = float(model.estimator.intercept_[0])
    return dict(
        weights=weights,
        slope=slope,
        intercept=intercept,
        degenerate=degenerate,
        w4_fingerprint=fingerprint(rows),
        n=len(rows),
        search=search,
        mode="platt",
    )


def raw_score(row, weights):
    signals = {k: row.get(k) for k in ("s1", "s2", "s3")}
    if any(type(v) not in (float, int) or not 0 <= v <= 1 for v in signals.values()):
        raise ValueError(f"Invalid confidence signals for {row.get('pair_id')}")
    return compute_raw_confidence(**signals, weights=weights)


def calibrate(row, bundle, low, high):
    score = raw_score(row, bundle["weights"])
    logit = bundle["slope"] * score + bundle["intercept"]
    exp = math.exp(-abs(logit))
    confidence = 1 / (1 + exp) if logit >= 0 else exp / (1 + exp)
    return dict(
        row,
        raw_confidence=score,
        confidence=confidence,
        calibration_mode="platt",
        confidence_region=assign_confidence_region(
            confidence, tau_low=low, tau_high=high
        ),
    )


def evaluation(rows, *, labels=None):
    result = compute_metrics(rows, compute_ece=True, labels=labels)
    if not rows:
        return dict(result, aurc=None, brier=None)
    result["brier"] = sum(
        (r["confidence"] - (r["predicted_label"] == r["gold_label"])) ** 2 for r in rows
    ) / len(rows)
    count = errors = 0
    area = 0.0
    for _, group in groupby(
        sorted(rows, key=lambda r: -r["confidence"]), key=lambda r: r["confidence"]
    ):
        group = list(group)
        count += len(group)
        errors += sum(r["predicted_label"] != r["gold_label"] for r in group)
        area += len(group) / len(rows) * errors / count
    result["aurc"] = area
    errors = Counter(
        (r["gold_label"], r["predicted_label"])
        for r in rows
        if r["gold_label"] != r["predicted_label"]
    )
    result["confusions"] = [
        {"gold_label": gold, "predicted_label": predicted, "count": count}
        for (gold, predicted), count in sorted(
            errors.items(), key=lambda x: (-x[1], x[0])
        )
    ]
    result["regions"] = {
        name: compute_metrics(
            [r for r in rows if r.get("confidence_region") == name],
            compute_ece=True,
            labels=labels,
        )
        for name in ("low", "medium", "high")
    }
    result["by_window"] = {
        w: compute_metrics(
            [r for r in rows if r["window"] == w], compute_ece=True, labels=labels
        )
        for w in sorted({r["window"] for r in rows})
    }
    return result


def aggregate_repository_evaluations(repositories):
    """Average repository metrics equally, retaining per-type detail for each repository."""
    metrics = (
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "accuracy",
        "ece",
        "aurc",
        "brier",
    )
    result = {}
    for metric in metrics:
        values = [
            r.get(metric) for r in repositories.values() if r.get(metric) is not None
        ]
        result[metric] = sum(values) / len(values) if values else None
    return dict(
        result,
        count=sum(r["count"] for r in repositories.values()),
        by_repository=repositories,
    )


def review_workload(accepted, gold=None):
    paths = Counter(r["decision_path"] for r in accepted)
    low = paths["low_review"]
    medium = paths["medium_review"]
    audit = paths["high_audit"]
    promoted = sum(
        r.get("promoted_to_high", r["decision_path"] == "medium_promoted")
        for r in accepted
    )
    total = len(accepted)
    auto = [
        r
        for r in accepted
        if r["decision_path"] in {"high_auto", "medium_promoted", "high_audit"}
    ]
    audit_rows = [r for r in auto if r["decision_path"] == "high_audit"]

    def precision(rows):
        if not rows or gold is None:
            return None
        return sum(r["predicted_label"] == gold[r["pair_id"]] for r in rows) / len(rows)

    return dict(
        review_measurement=(
            "simulated_oracle"
            if any(r.get("analyst_simulation") for r in accepted)
            else "verified_human_entries"
        ),
        total_rows=total,
        low_review_count=low,
        medium_review_count=medium,
        audit_count=audit,
        initial_medium_count=medium + promoted,
        promoted_to_high_count=promoted,
        auto_accept_count=len(auto),
        total_review_count=low + medium + audit,
        low_review_rate=low / total if total else None,
        medium_review_rate=medium / total if total else None,
        audit_rate=audit / total if total else None,
        review_rate=(low + medium) / total if total else None,
        total_review_rate=(low + medium + audit) / total if total else None,
        workload_reduction=1 - (low + medium) / total if total else None,
        audit_adjusted_workload_reduction=(
            1 - (low + medium + audit) / total if total else None
        ),
        auto_accept_precision=precision(auto),
        audit_precision=precision(audit_rows),
        triage_saving=promoted / (medium + promoted) if medium + promoted else None,
    )


def aggregate_repository_workload(pooled, repositories):
    """Retain total counts and use equal repository weight for paper rates."""
    metrics = (
        "low_review_rate",
        "medium_review_rate",
        "audit_rate",
        "review_rate",
        "total_review_rate",
        "workload_reduction",
        "audit_adjusted_workload_reduction",
        "auto_accept_precision",
        "audit_precision",
        "triage_saving",
    )
    averages = {}
    for metric in metrics:
        values = [
            r.get(metric) for r in repositories.values() if r.get(metric) is not None
        ]
        averages[metric] = sum(values) / len(values) if values else None
    return dict(
        pooled,
        **dict(
            averages,
            pooled_rates={m: pooled.get(m) for m in metrics},
            by_repository=repositories,
        ),
    )


def missing_link_robustness(rows, reviewed):
    """Measure sensitivity to verified links among sampled held-out No-Link rows."""
    from haireder.taxonomy import NO_LINK

    indexed = {r["pair_id"]: r for r in rows}
    if not reviewed or len(reviewed) != len({r["pair_id"] for r in reviewed}):
        raise ValueError("Provide nonempty, unique missing-link review decisions")
    for review in reviewed:
        row = indexed.get(review["pair_id"])
        if (
            row is None
            or row["split"] != "test"
            or row["gold_label"] != NO_LINK
            or review["label"] not in active_labels()
        ):
            raise ValueError(
                "Missing-link overrides must identify a held-out No-Link row and valid label"
            )
    corrections = {r["pair_id"]: r["label"] for r in reviewed}
    revised = [
        dict(r, gold_label=corrections.get(r["pair_id"], r["gold_label"])) for r in rows
    ]
    return dict(
        reviewed=len(corrections),
        discovered_links=sum(label != NO_LINK for label in corrections.values()),
        held_out_no_link=sum(r["gold_label"] == NO_LINK for r in rows),
        before=evaluation(rows),
        after=evaluation(revised),
    )
