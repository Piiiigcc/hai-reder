"""Run a repository-specific baseline on frozen paper cohorts without online decisions."""

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from haireder.data.formal import final_labels_for_manifest
from haireder.experiments.baselines import (
    PAPER_BASELINES,
    PAPER_BASELINE_BATCH_SIZE,
    aggregate_baseline_metrics,
    baseline_results,
    full_supervision,
    run_baseline,
    zero_mlx_predictions,
)
from haireder.experiments.evaluation import validate_predictions
from haireder.experiments.review import fingerprint
from haireder.experiments.runner import (
    dataset_files,
    implementation_hash,
    repository_splits,
)
from haireder.experiments.stages import Stages, run_lock
from haireder.taxonomy import use_taxonomy
from haireder.utils.config import load_yaml
from haireder.utils.io import read_jsonl, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=PAPER_BASELINES)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/splits")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", help="Run an individual repository")
    parser.add_argument(
        "--device", choices=["cpu", "cuda", "mps", "mlx"], default="cuda"
    )
    parser.add_argument("--batch-size", type=int, default=PAPER_BASELINE_BATCH_SIZE)
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit predictions per repository while retaining full training and held-out exclusion",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    if args.device == "mlx" and args.method != "zero_shot":
        parser.error("MLX is available for the zero-shot baseline")
    manifest, splits = dataset_files(args.data)
    final_labels = final_labels_for_manifest(manifest)
    if args.repo is not None and args.repo not in manifest["repositories"]:
        parser.error("unknown repository")
    cfg = (
        load_yaml("configs/models/formal_qwen_qlora.yaml")
        if args.device == "cuda" and args.method == "zero_shot"
        else None
    )
    identity = fingerprint(
        [
            args.method,
            args.device,
            args.batch_size,
            args.limit,
            args.repo,
            cfg,
            manifest["artifacts"],
            manifest["inputs"],
            manifest.get("creation_snapshot"),
            manifest.get("windows"),
            manifest["repository_label_definitions"],
            final_labels,
            implementation_hash(),
        ]
    )
    with run_lock(args.out):
        stages = Stages(args.out, identity)
        predictions = []
        metrics = {}
        details = {}
        for repo, taxonomy, parts in repository_splits(manifest, splits):
            if args.repo and repo != args.repo:
                continue
            directory = args.out / "repositories" / quote(repo, safe="")
            with use_taxonomy(taxonomy):
                test = parts["test"][: args.limit]

                def execute():
                    if args.device != "mlx":
                        run_baseline(
                            args.method,
                            [],
                            [],
                            test,
                            directory,
                            device=args.device,
                            model_cfg=cfg,
                            batch_size=args.batch_size,
                            test_total=len(parts["test"]),
                            held_out=parts["test"],
                            manifest=manifest,
                            final_labels=final_labels,
                            gold_supervision=(
                                full_supervision(parts)
                                if args.method != "zero_shot"
                                else None
                            ),
                        )
                    else:
                        rows, receipt = zero_mlx_predictions(
                            test,
                            "mlx-community/Qwen2.5-7B-Instruct-4bit",
                            batch_size=args.batch_size,
                        )
                        validate_predictions(test, rows)
                        rows, result = baseline_results(rows, final_labels)
                        write_jsonl(directory / "predictions.jsonl", rows)
                        write_json(directory / "metrics.json", result)
                        write_json(
                            directory / "supervision.json",
                            dict(
                                receipt,
                                test_hash=fingerprint(test),
                                test_total=len(parts["test"]),
                                evaluated=len(rows),
                                test_scope=(
                                    "full"
                                    if len(rows) == len(parts["test"])
                                    else "diagnostic_subset"
                                ),
                            ),
                        )
                    return [
                        directory / "predictions.jsonl",
                        directory / "metrics.json",
                        directory / "supervision.json",
                        *sorted(
                            p
                            for p in (directory / "training").rglob("*")
                            if p.is_file()
                            and p.name
                            not in {".run.lock", ".pending_compute_seconds.json"}
                        ),
                    ]

                stages.run(repo, "baselines", identity, execute)
                predictions.extend(read_jsonl(directory / "predictions.jsonl"))
                metrics[repo] = json.loads((directory / "metrics.json").read_text())
                details[repo] = json.loads((directory / "supervision.json").read_text())
        write_jsonl(args.out / "predictions.jsonl", predictions)
        write_json(
            args.out / "metrics.json", aggregate_baseline_metrics(metrics, predictions)
        )
        write_json(args.out / "supervision.json", details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
