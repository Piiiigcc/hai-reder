#!/usr/bin/env python
"""Evaluate HAI-ReDeR prediction JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haireder.evaluation.metrics import compute_metrics_by_split, render_metrics_markdown
from haireder.data.formal import final_labels_for_manifest
from haireder.experiments.evaluation import (
    aggregate_final_category_metrics,
    aggregate_repository_evaluations,
    evaluation,
    final_category_metrics,
    project_final_labels,
    missing_link_robustness,
)
from haireder.taxonomy import repository_taxonomy, use_taxonomy
from haireder.utils.config import resolve_path
from haireder.utils.io import read_jsonl, write_json, write_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", help="Prediction JSONL file(s).")
    parser.add_argument("--json-out", default="outputs/metrics/evaluation_metrics.json")
    parser.add_argument("--md-out", default="outputs/tables/evaluation_metrics.md")
    parser.add_argument("--title", default="Evaluation Metrics")
    parser.add_argument(
        "--compute-ece",
        action="store_true",
        help="Compute ECE for methods with calibrated confidence outputs.",
    )
    parser.add_argument(
        "--manifest", help="Formal cohort manifest declaring repository labels"
    )
    parser.add_argument(
        "--reviewed-no-link",
        help="JSONL with independently checked held-out pair_id and label",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = []
    for path in args.predictions:
        rows.extend(read_jsonl(resolve_path(path)))
    if args.reviewed_no_link and not args.manifest:
        raise ValueError("Missing-link diagnosis requires the formal manifest")
    if args.manifest:
        manifest = json.loads(resolve_path(args.manifest).read_text())
        definitions = manifest["repository_label_definitions"]
        final_labels = final_labels_for_manifest(manifest)

        def evaluate_by_repository(items):
            results = {}
            final_metrics = {}
            projected = [project_final_labels(r, final_labels) for r in items]
            for repo in sorted({r["repo"] for r in items}):
                with use_taxonomy(repository_taxonomy(definitions[repo])):
                    local = [r for r in items if r["repo"] == repo]
                    results[repo] = evaluation(local)
                    final_metrics[repo] = final_category_metrics(
                        [r for r in projected if r["repo"] == repo]
                    )
            return dict(
                aggregate_repository_evaluations(results),
                pooled=evaluation(items, labels=sorted(final_labels)),
                final_categories=aggregate_final_category_metrics(final_metrics, projected),
            )

        report = dict(
            overall=evaluate_by_repository(rows),
            by_split={
                split: evaluate_by_repository([r for r in rows if r["split"] == split])
                for split in sorted({r["split"] for r in rows})
            },
        )
        if args.reviewed_no_link:
            decisions = read_jsonl(resolve_path(args.reviewed_no_link))
            by_id = {r["pair_id"]: r for r in rows}
            if (
                not decisions
                or len(rows) != len(by_id)
                or any(r["pair_id"] not in by_id for r in decisions)
            ):
                raise ValueError(
                    "Missing-link decisions require unique covered prediction rows"
                )
            repositories = {by_id[r["pair_id"]]["repo"] for r in decisions}
            robustness = {}
            for repo in sorted(repositories):
                with use_taxonomy(repository_taxonomy(definitions[repo])):
                    robustness[repo] = missing_link_robustness(
                        [r for r in rows if r["repo"] == repo and r["split"] == "test"],
                        [r for r in decisions if by_id[r["pair_id"]]["repo"] == repo],
                    )
            report["missing_link_robustness"] = dict(
                by_repository=robustness,
                before=aggregate_repository_evaluations(
                    {r: d["before"] for r, d in robustness.items()}
                ),
                after=aggregate_repository_evaluations(
                    {r: d["after"] for r, d in robustness.items()}
                ),
            )
    else:
        report = compute_metrics_by_split(rows, compute_ece=args.compute_ece)
    display = report
    if args.manifest:
        display = dict(
            overall=report["overall"]["final_categories"]["pooled"],
            by_split={
                split: metrics["final_categories"]["pooled"]
                for split, metrics in report["by_split"].items()
            },
        )
    write_json(PROJECT_ROOT / args.json_out, report)
    write_text(PROJECT_ROOT / args.md_out, render_metrics_markdown(display, title=args.title))
    print(f"Metrics JSON written: {args.json_out}")
    print(f"Metrics Markdown written: {args.md_out}")
    print("Overall macro-F1:", display["overall"]["macro_f1"])
    print("Overall accuracy:", display["overall"]["accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
