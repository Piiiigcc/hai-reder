#!/usr/bin/env python
"""Validate prediction JSONL files against the project prediction schema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from haireder.data.formal import final_labels_for_manifest
from haireder.taxonomy import LABELS, repository_taxonomy, use_taxonomy
from haireder.utils.config import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", help="Prediction JSONL file(s).")
    parser.add_argument("--schema", default="configs/experiments/prediction_schema.json")
    parser.add_argument("--max-errors", type=int, default=10)
    parser.add_argument("--expected", help="Check one prediction file against its exact labelled input cohort")
    parser.add_argument(
        "--manifest", help="Formal cohort manifest declaring repository labels"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with resolve_path(args.schema).open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    manifest = (
        json.loads(resolve_path(args.manifest).read_text()) if args.manifest else None
    )
    vocabularies = manifest["repository_label_definitions"] if manifest else None
    final_labels = final_labels_for_manifest(manifest) if manifest else None
    validator = Draft202012Validator(schema)
    errors = []
    rows = 0
    bad_confidence = 0
    predicted_labels = set()
    for prediction_path in args.predictions:
        seen = set()
        path = resolve_path(prediction_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                rows += 1
                try:
                    row=json.loads(line)
                except ValueError as exc:
                    errors.append({"path":str(path),"line":line_number,"message":str(exc)})
                    break
                if not isinstance(row,dict) or not isinstance(row.get("pair_id"),str):
                    errors.append({"path":str(path),"line":line_number,"message":"Expected an object with a string pair_id"})
                    break
                key = row.get("pair_id")
                if key in seen:
                    errors.append({"path":str(path),"line":line_number,"message":"Duplicate pair_id"})
                seen.add(key)
                if isinstance(row.get("predicted_label"),str):
                    predicted_labels.add(row["predicted_label"])
                confidence = row.get("confidence")
                if not isinstance(confidence, int | float) or not 0 <= confidence <= 1:
                    bad_confidence += 1
                labels = (
                    vocabularies.get(row.get("repo"), {})
                    if vocabularies is not None
                    else LABELS
                )
                if any(
                    row.get(k) not in labels for k in ("gold_label", "predicted_label")
                ):
                    errors.append(
                        dict(
                            path=str(path),
                            line=line_number,
                            pair_id=key,
                            message="Label outside the applicable repository vocabulary",
                        )
                    )
                if (
                    final_labels is not None
                    and {"final_label", "final_gold_label"} & row.keys()
                ):
                    if any(
                        final_field not in row
                        or row[final_field] != final_labels.get(row.get(fine_field))
                        for final_field, fine_field in (
                            ("final_label", "predicted_label"),
                            ("final_gold_label", "gold_label"),
                        )
                    ):
                        errors.append(
                            dict(
                                path=str(path),
                                line=line_number,
                                pair_id=key,
                                message="Final category disagrees with the cohort mapping",
                            )
                        )
                for error in validator.iter_errors(row):
                    errors.append(
                        {
                            "path": str(path),
                            "line": line_number,
                            "pair_id": row.get("pair_id"),
                            "message": error.message,
                        }
                    )
                    if len(errors) >= args.max_errors:
                        break
                if len(errors) >= args.max_errors:
                    break
        if not seen:
            errors.append({"path":str(path),"message":"Empty prediction file"})
        if len(errors) >= args.max_errors:
            break

    print("rows", rows)
    print("schema_errors", len(errors))
    print("bad_confidence", bad_confidence)
    print("predicted_labels", sorted(label for label in predicted_labels if label is not None))
    if errors:
        print(json.dumps(errors, ensure_ascii=False, indent=2))
        return 1
    if bad_confidence:
        return 2
    if args.expected:
        from haireder.experiments.evaluation import validate_predictions
        from haireder.utils.io import read_jsonl
        if len(args.predictions)!=1:
            raise ValueError("--expected requires exactly one prediction file")
        expected = read_jsonl(resolve_path(args.expected))
        predicted = read_jsonl(resolve_path(args.predictions[0]))
        if vocabularies is None:
            validate_predictions(expected, predicted)
        else:
            repositories = {r["repo"] for r in expected}
            if (
                repositories != {r["repo"] for r in predicted}
                or not repositories <= vocabularies.keys()
            ):
                raise ValueError("Unexpected repository coverage")
            for repo in repositories:
                with use_taxonomy(repository_taxonomy(vocabularies[repo])):
                    validate_predictions(
                        [r for r in expected if r["repo"] == repo],
                        [r for r in predicted if r["repo"] == repo],
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
