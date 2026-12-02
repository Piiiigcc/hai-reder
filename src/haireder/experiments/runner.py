"""Execute the full paper method, its three ablations, and the specified 64 configurations."""

from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
from urllib.parse import quote

from haireder.data.formal import file_hash, final_labels_for_manifest
from haireder.online_learning.refresh_corpus import (
    build_refresh_corpus,
    eligible_refresh_rows,
)
from haireder.taxonomy import LABELS, repository_taxonomy, use_taxonomy
from haireder.utils.config import resolve_path
from haireder.utils.io import read_jsonl, write_json, write_jsonl
from .augmentation import generate_pairs
from .baselines import (
    PAPER_BASELINES,
    PAPER_BASELINE_BATCH_SIZE,
    aggregate_baseline_metrics,
    full_supervision,
)
from .review import PendingReviews
from .evaluation import (
    INFERENCE_FIELDS,
    aggregate_final_category_metrics,
    final_category_metrics,
    project_final_labels,
    aggregate_repository_evaluations,
    aggregate_repository_workload,
    fit_bundle,
    calibrate,
    evaluation,
    validate_predictions,
    review_workload,
)
from .review import fingerprint
from .roles import RoleSystem, ExampleIndex, train_roles
from .sprint import records, process_sprint
from .stages import Stages, materialize_shared_stage, run_lock


FORMAL_WINDOWS = {
    "train": range(1, 4),
    "validation": range(4, 5),
    "online": range(5, 29),
    "test": range(29, 33),
}


def plans(suite, low=0.4, high=0.8, period=4):
    if not 0 <= low < high <= 1 or period < 1:
        raise ValueError("Invalid thresholds or refresh period")

    def entry(variant, l, h, k):
        name = f"{variant}_low{l:g}_high{h:g}_k{k}"
        triage = variant not in {"static", "online_static"}
        return dict(
            name=name,
            variant=variant,
            low=l,
            high=h,
            period=k,
            single=variant == "single",
            dynamic=triage,
            triage=triage,
            rag_updates=variant not in {"static", "online_static", "lora_only"},
            lora_refresh=variant not in {"static", "online_static", "rag_only"},
            augmentation=variant != "no_augmentation",
            negatives="sbert",
        )

    if suite == "grid":
        return [
            entry("full", l, h, k)
            for l, h, k in product(
                (0.1, 0.2, 0.3, 0.4), (0.6, 0.7, 0.8, 0.9), (2, 4, 6, 8)
            )
        ]
    if suite == "online_learning":
        return [
            entry(v, low, high, period)
            for v in ("online_static", "rag_only", "lora_only", "full")
        ]
    variants = (
        ("full", "single", "static", "no_augmentation")
        if suite == "ablations"
        else (suite,)
    )
    if any(
        v
        not in {
            "full",
            "single",
            "static",
            "no_augmentation",
            "online_static",
            "rag_only",
            "lora_only",
        }
        for v in variants
    ):
        raise ValueError(suite)
    return [entry(v, low, high, period) for v in variants]


def implementation_hash():
    root = resolve_path(".")
    paths = sorted((root / "src/haireder").rglob("*.py")) + sorted(
        (root / "prompts").rglob("*.md")
    )
    paths.append(root / "scripts/workflow/run_formal_pipeline.py")
    return fingerprint({str(p.relative_to(root)): file_hash(p) for p in paths})


def dataset_files(directory):
    directory = Path(directory)
    m = json.loads((directory / "formal_manifest.json").read_text())
    required = {f"formal_{split}.jsonl" for split in FORMAL_WINDOWS}
    if m.get("mode") != "formal" or required - m.get("artifacts", {}).keys():
        raise ValueError("Formal manifest lacks verified split files")
    for name, h in m["artifacts"].items():
        if file_hash(directory / name) != h:
            raise ValueError(f"Dataset artifact changed: {name}")
    for path, h in m["inputs"].items():
        if file_hash(resolve_path(path)) != h:
            raise ValueError(f"Dataset input changed: {path}")
    splits = {}
    seen = set()
    definitions = m.get("repository_label_definitions", {})
    for split, windows in FORMAL_WINDOWS.items():
        rows = read_jsonl(directory / f"formal_{split}.jsonl")
        if not rows or len(rows) != m["split_counts"][split]:
            raise ValueError(f"Unexpected row count in formal {split} split")
        allowed = {f"W{i}" for i in windows}
        for row in rows:
            key = row.get("pair_id")
            if (
                not isinstance(key, str)
                or not key
                or key in seen
                or row.get("split") != split
                or row.get("window") not in allowed
                or row.get("label") not in definitions.get(row.get("repo"), LABELS)
                or row.get("repo") not in m["repositories"]
            ):
                raise ValueError(f"Invalid or duplicate formal {split} row: {key}")
            seen.add(key)
        splits[split] = rows
    return m, splits


def artifact_files(directory):
    directory = Path(directory)
    return [
        p
        for p in sorted(directory.rglob("*"))
        if p.is_file()
        and "trainer_state" not in p.relative_to(directory).parts
        and not (p.parent.name == "human_review" and p.name == "review.csv")
    ]


def score(predictor, rows, pool, cfg, bundle, plan, *, labels=False, final_labels=None):
    if not rows:
        return []
    s = cfg["confidence"]["sbert"]
    index = ExampleIndex(pool, s["model_name"], s["k"]) if pool else None
    results = []
    for row in rows:
        item = predictor.infer({k: row[k] for k in INFERENCE_FIELDS}, index)
        if bundle:
            item = calibrate(item, bundle, plan["low"], plan["high"])
        results.append(item)
    validate_predictions(rows, results, labelled=False)
    if labels:
        gold = {r["pair_id"]: r["label"] for r in rows}
        results = [dict(item, gold_label=gold[item["pair_id"]]) for item in results]
    if final_labels is not None:
        results = [project_final_labels(r, final_labels) for r in results]
    return results


def repository_splits(manifest, splits):
    definitions = manifest.get("repository_label_definitions")
    if not definitions or set(definitions) != set(manifest["repositories"]):
        raise ValueError(
            "Rebuild the formal dataset to declare all repository fine-grained vocabularies"
        )
    for repo in manifest["repositories"]:
        parts = {
            stage: [row for row in rows if row["repo"] == repo]
            for stage, rows in splits.items()
        }
        if any(not parts[split] for split in ("train", "test")):
            raise ValueError(f"{repo} has an empty required chronological split")
        yield repo, repository_taxonomy(definitions[repo]), parts


def execute(
    plan,
    directory,
    dataset_dir,
    config,
    model_config,
    *,
    from_stage=None,
    checkpoint=None,
    with_baselines=True,
    device="cpu",
):
    """Select repository adapters, calibrate on pooled W4 and evaluate each repository."""
    directory = Path(directory).resolve()
    manifest, splits = dataset_files(dataset_dir)
    repositories = list(repository_splits(manifest, splits))
    final_labels = final_labels_for_manifest(manifest)
    with run_lock(directory):
        identity = fingerprint(
            [
                plan,
                manifest["artifacts"],
                manifest.get("inputs", {}),
                manifest["repository_label_definitions"],
                final_labels,
                config,
                model_config,
                implementation_hash(),
                device,
            ]
        )
        stages = Stages(directory, identity, checkpoint=checkpoint)
        write_json(
            directory / "configuration.json",
            dict(
                identity=identity,
                plan=plan,
                dataset=manifest["artifacts"],
                config=config,
                model=model_config,
                device=device,
                repositories=manifest["repositories"],
                fine_to_broad=final_labels,
            ),
        )
        children = {
            repo: directory / "repositories" / quote(repo, safe="")
            for repo, _, _ in repositories
        }

        def run_repository(repo, taxonomy, parts, **kwargs):
            with use_taxonomy(taxonomy):
                return _execute_repository(
                    plan,
                    children[repo],
                    manifest,
                    parts,
                    config,
                    model_config,
                    repository=repo,
                    final_labels=final_labels,
                    from_stage=from_stage,
                    with_baselines=with_baselines,
                    device=device,
                    initial_cache=directory.parent / ".initial_models",
                    **kwargs,
                )

        shared_calibration = None
        if plan["triage"]:
            if (
                from_stage in {"online_learning", "final_evaluation", "baselines"}
                and "calibration" not in stages.state["stages"]
            ):
                raise ValueError(
                    f"--from-stage {from_stage} requires a verified pooled calibration checkpoint"
                )
            selections = {
                repo: run_repository(repo, taxonomy, parts, prepare_only=True)
                for repo, taxonomy, parts in repositories
            }
            calibration_path = directory / "calibration.json"

            def calibrate_w4():
                by_repo = {
                    repo: read_jsonl(dest / "w4_predictions.jsonl")
                    for repo, dest in children.items()
                }
                search = config["confidence"]["weight_search"]
                bundle = fit_bundle(
                    [row for rows in by_repo.values() for row in rows],
                    step=search["step"],
                    n_bins=search["n_bins"],
                    include_agreement=not plan["single"],
                    repository_labels=manifest["repository_label_definitions"],
                )
                return [
                    write_json(
                        calibration_path,
                        dict(
                            bundle,
                            scope="pooled_W4",
                            counts={repo: len(rows) for repo, rows in by_repo.items()},
                        ),
                    )
                ]

            calibration_commit = stages.run(
                "calibration", "calibration", selections, calibrate_w4
            )
            shared_calibration = (
                calibration_commit,
                json.loads(calibration_path.read_text()),
            )

        pending = []
        for repo, taxonomy, parts in repositories:
            try:
                run_repository(
                    repo, taxonomy, parts, shared_calibration=shared_calibration
                )
            except PendingReviews as exc:
                pending.append(exc)
        if pending:
            raise pending[0]
        receipts = {
            repo: json.loads((dest / "checkpoint.json").read_text())["stages"]
            for repo, dest in children.items()
        }
        dependencies = {
            repo: records["final_evaluation"]["commit"]
            for repo, records in receipts.items()
        }

        def final():
            summaries = {
                repo: json.loads((dest / "summary.json").read_text())
                for repo, dest in children.items()
            }
            held_out = aggregate_repository_evaluations(
                {repo: result["held_out"] for repo, result in summaries.items()}
            )
            rows = [
                row
                for dest in children.values()
                for row in read_jsonl(dest / "test_predictions.jsonl")
            ]
            held_out["pooled"] = evaluation(rows, labels=sorted(final_labels))
            confidence = {}
            if shared_calibration is not None:
                raw = evaluation(
                    [dict(row, confidence=row["raw_confidence"]) for row in rows],
                    labels=sorted(final_labels),
                )
                scores = ("ece", "brier", "aurc")
                confidence = {
                    "raw": {key: raw[key] for key in scores},
                    "calibrated": {
                        key: held_out["pooled"][key] for key in (*scores, "regions")
                    },
                }
            gold = {r["pair_id"]: r["label"] for r in splits["online"]}
            online_final = {
                f"W{i}": [
                    {
                        "final_label": row["final_label"],
                        "final_gold_label": final_labels[gold[row["pair_id"]]],
                    }
                    for dest in children.values()
                    for row in read_jsonl(dest / f"W{i}/predictions.jsonl")
                ]
                for i in FORMAL_WINDOWS["online"]
            }
            accepted = [
                row
                for dest in children.values()
                for step in sorted(dest.glob("W*/accepted.jsonl"))
                for row in read_jsonl(step)
            ]
            online = {
                f"W{i}": aggregate_repository_evaluations(
                    {
                        repo: result["online"][f"W{i}"]
                        for repo, result in summaries.items()
                    }
                )
                for i in range(5, 29)
            }
            phases = {
                phase: dict(
                    **aggregate_repository_evaluations(
                        {
                            repo: result["phases"][phase]
                            for repo, result in summaries.items()
                        }
                    ),
                    workload=aggregate_repository_workload(
                        review_workload(
                            [
                                r
                                for r in accepted
                                if int(r["window"][1:]) in range(start, start + 4)
                            ],
                            gold,
                        ),
                        {
                            repo: result["phases"][phase]["workload"]
                            for repo, result in summaries.items()
                        },
                    ),
                )
                for start in range(5, 29, 4)
                for phase in [f"W{start}–W{start + 3}"]
            }
            augmentation_inputs = (
                "balance.json",
                "qualified.jsonl",
                "human_review/batch.json",
                "human_review/items.jsonl",
            )
            augmentation_artifacts = [
                path
                for dest in children.values()
                for name in augmentation_inputs
                if (path := dest / "initial/augmentation" / name).is_file()
            ]
            return [
                write_jsonl(directory / "test_predictions.jsonl", rows),
                write_json(
                    directory / "summary.json",
                    dict(
                        held_out=held_out,
                        held_out_final_categories=aggregate_final_category_metrics(
                            {
                                repo: result["held_out_final_categories"]
                                for repo, result in summaries.items()
                            },
                            rows,
                        ),
                        online=online,
                        online_final_categories=dict(
                            pooled=final_category_metrics(
                                [row for rows in online_final.values() for row in rows]
                            ),
                            by_window={
                                f"W{i}": final_category_metrics(online_final[f"W{i}"])
                                for i in range(5, 29)
                            },
                            by_phase={
                                f"W{i}–W{i + 3}": final_category_metrics(
                                    [
                                        row
                                        for sprint in range(i, i + 4)
                                        for row in online_final[f"W{sprint}"]
                                    ]
                                )
                                for i in range(5, 29, 4)
                            },
                        ),
                        confidence=confidence,
                        phases=phases,
                        online_overall=aggregate_repository_evaluations(
                            {
                                repo: result["online_overall"]
                                for repo, result in summaries.items()
                            }
                        ),
                        workload=aggregate_repository_workload(
                            review_workload(accepted, gold),
                            {
                                repo: result["workload"]
                                for repo, result in summaries.items()
                            },
                        ),
                        cohort=fingerprint(splits["test"]),
                        plan=plan,
                        split_fingerprints={
                            name: fingerprint(rows) for name, rows in splits.items()
                        },
                        repository_summaries=summaries,
                        elapsed_compute_seconds=sum(
                            stage["elapsed_seconds"]
                            for records in receipts.values()
                            for name, stage in records.items()
                            if name not in PAPER_BASELINES
                        ),
                        refresh_rounds=sum(
                            name.endswith("_refresh")
                            for records in receipts.values()
                            for name in records
                        ),
                        timing_by_repository={
                            repo: {
                                name: stage["elapsed_seconds"]
                                for name, stage in records.items()
                            }
                            for repo, records in receipts.items()
                        },
                    ),
                ),
                *(dest / "summary.json" for dest in children.values()),
                *(dest / "test_predictions.jsonl" for dest in children.values()),
                *augmentation_artifacts,
                *([calibration_path] if shared_calibration is not None else []),
            ]

        stages.run("final_evaluation", "final_evaluation", dependencies, final)
        if with_baselines and plan["variant"] == "full":
            for method in PAPER_BASELINES:
                dest = directory / "baselines" / method

                def combine_baseline():
                    sources = {
                        repo: root / "baselines" / method
                        for repo, root in children.items()
                    }
                    rows = [
                        r
                        for source in sources.values()
                        for r in read_jsonl(source / "predictions.jsonl")
                    ]
                    return [
                        write_jsonl(dest / "predictions.jsonl", rows),
                        write_json(
                            dest / "metrics.json",
                            aggregate_baseline_metrics(
                                {
                                    repo: json.loads(
                                        (source / "metrics.json").read_text()
                                    )
                                    for repo, source in sources.items()
                                }
                            ),
                        ),
                        write_json(
                            dest / "supervision.json",
                            {
                                repo: json.loads(
                                    (source / "supervision.json").read_text()
                                )
                                for repo, source in sources.items()
                            },
                            rows,
                        ),
                    ]

                baseline_inputs = {
                    repo: records[method]["commit"]
                    for repo, records in receipts.items()
                }
                stages.run(method, "baselines", baseline_inputs, combine_baseline)
        write_status(directory, stages, identity, checkpoint)


def write_status(directory, stages, identity, checkpoint=None):
    write_json(
        directory / "status.json",
        dict(
            status="complete",
            identity=identity,
            checkpoint=str(stages.path.resolve()) if checkpoint else "checkpoint.json",
            checkpoint_sha256=file_hash(stages.path),
            configuration_sha256=file_hash(directory / "configuration.json"),
            completed_baselines=[
                k for k in PAPER_BASELINES if k in stages.state["stages"]
            ],
        ),
    )


def _execute_repository(
    plan,
    directory,
    manifest,
    splits,
    config,
    model_config,
    *,
    repository,
    final_labels,
    initial_cache,
    from_stage=None,
    with_baselines=True,
    device="cpu",
    prepare_only=False,
    shared_calibration=None,
):
    directory = Path(directory).resolve()
    with run_lock(directory):
        if manifest["negative_mining_backend"] != plan["negatives"]:
            raise ValueError("Dataset mining backend disagrees with experiment variant")
        identity = fingerprint(
            [
                plan,
                repository,
                manifest["repository_label_definitions"][repository],
                final_labels,
                manifest["artifacts"],
                manifest.get("inputs", {}),
                manifest.get("data_version"),
                config,
                model_config,
                implementation_hash(),
                device,
            ]
        )
        stages = Stages(directory, identity, from_stage)
        write_json(
            directory / "configuration.json",
            dict(
                plan=plan,
                identity=identity,
                model=model_config,
                dataset=manifest["artifacts"],
                dataset_sources=manifest.get("inputs", {}),
                dataset_version=manifest.get("data_version"),
                config=config,
                device=device,
            ),
        )
        train = splits["train"]
        online_cfg = config["online_learning"]
        roles = ("proposer",) if plan["single"] else ("proposer", "critic", "judge")
        val = splits["validation"]

        initial_identity = fingerprint(
            [
                repository,
                manifest["repository_label_definitions"][repository],
                fingerprint(train),
                model_config,
                config["training"],
                config["debate"],
                config["confidence"],
                plan["single"],
                plan["augmentation"],
                implementation_hash(),
                device,
            ]
        )
        seed_cache = initial_cache / initial_identity

        def training_stage(
            name, rows, parents, previous, initial, *, model=None, augment=True
        ):
            base = directory / name
            if plan["augmentation"] and augment:
                out = base / "augmentation"

                def augment_rows(destination):
                    generate_pairs(
                        rows,
                        destination,
                        config,
                        human_sample=(
                            config["training"]["augmentation"].get(
                                "manual_review_sample_size", 100
                            )
                            if initial
                            else 0
                        ),
                    )
                    return artifact_files(destination)

                def aug():
                    if not initial:
                        return augment_rows(out)
                    return materialize_shared_stage(
                        seed_cache / "augmentation",
                        out,
                        augment_rows,
                        editable=("human_review/review.csv",),
                    )

                previous = stages.run(
                    name + "_augmentation",
                    "training" if initial else "online_learning",
                    [previous, fingerprint(rows)],
                    aug,
                )
                rows = rows + read_jsonl(out / "qualified.jsonl")

            def fit_adapters(destination):
                from haireder.training.lora_trainer import _prepare_device

                if (
                    model_config.get("quantization", {}).get("enabled")
                    and _prepare_device(model_config) != "cuda"
                ):
                    raise RuntimeError(
                        "This model configuration requires CUDA NF4 QLoRA"
                    )
                train_roles(
                    rows,
                    destination,
                    model if model is not None else model_config,
                    config,
                    parents=parents,
                    single=plan["single"],
                )
                return artifact_files(destination)

            def fit():
                if initial:
                    return materialize_shared_stage(
                        seed_cache / name, base / "adapters", fit_adapters
                    )
                return fit_adapters(base / "adapters")

            commit = stages.run(
                name,
                "training" if initial else "online_learning",
                [previous, fingerprint(rows)],
                fit,
            )
            return {r: base / "adapters" / r for r in roles}, commit

        def score_repository(model, rows, pool, bundle=None, *, labels=False):
            return score(
                model,
                rows,
                pool,
                config,
                bundle,
                plan,
                labels=labels,
                final_labels=final_labels,
            )

        initial, commit = training_stage("initial", train, None, identity, True)
        candidates = {"initial": initial}
        selection_epochs = config["training"].get("selection_epochs", []) if val else ()
        for epochs in selection_epochs:
            if epochs == model_config["training"]["epochs"]:
                continue
            name = f"initial_epochs_{epochs:g}"
            candidate_model = deepcopy(model_config)
            candidate_model["training"]["epochs"] = epochs
            augmented = directory / "initial/augmentation/qualified.jsonl"
            candidate_rows = (
                train + read_jsonl(augmented) if augmented.is_file() else train
            )
            candidates[name], commit = training_stage(
                name,
                candidate_rows,
                None,
                commit,
                True,
                model=candidate_model,
                augment=False,
            )

        def predictor(adapters):
            return RoleSystem(adapters, model_config, config, single=plan["single"])

        def initial_pool(adapters):
            path = next(iter(adapters.values())).parent / "judge_observations.jsonl"
            transcripts = (
                {r["pair_id"]: r["observation"] for r in read_jsonl(path)}
                if path.exists()
                else {}
            )
            records_ = records(
                [
                    dict(
                        r,
                        accepted_label=r["label"],
                        review_source="initial_training",
                        confidence=1.0,
                        confidence_region="high",
                        analyst_status="initial",
                        validated=True,
                        label_source="initial_gold",
                        transcript=transcripts.get(r["pair_id"]),
                    )
                    for r in train
                ],
                0,
            )
            from haireder.online_learning.pool_manager import update_pool_snapshot

            return update_pool_snapshot(
                [],
                records_,
                capacity=online_cfg["pool_capacity"],
                recency_partition_ratio=online_cfg["recency_partition_ratio"],
                difficulty_partition_ratio=online_cfg["difficulty_partition_ratio"],
                quota_label_counts=Counter(r["label"] for r in train),
            )[0]

        def select_model():
            ranked = []
            for name, adapters in candidates.items():
                evidence = initial_pool(adapters)
                rows = (
                    score_repository(predictor(adapters), val, evidence, labels=True)
                    if val
                    else []
                )
                if val:
                    validate_predictions(val, rows)
                ranked.append((name, evaluation(rows)["macro_f1"], rows, evidence))
            selected, _, rows, evidence = max(ranked, key=lambda r: r[1])
            selected_adapters = candidates[selected]
            weights = {
                name: {
                    str(p.relative_to(path)): file_hash(p) for p in artifact_files(path)
                }
                for name, path in selected_adapters.items()
            }
            return [
                write_jsonl(directory / "w4_predictions.jsonl", rows),
                write_jsonl(directory / "initial_pool.jsonl", evidence),
                write_json(
                    directory / "model_selection.json",
                    dict(
                        selected=selected,
                        metric="W4_macro_f1" if val else "configured_epochs_no_W4_rows",
                        candidates={name: value for name, value, _, _ in ranked},
                        initial_weights_fingerprint=fingerprint(weights),
                    ),
                ),
            ]

        commit = stages.run("model_selection", "calibration", commit, select_model)
        if prepare_only:
            return commit
        model_selection = json.loads((directory / "model_selection.json").read_text())
        active = candidates[model_selection["selected"]]
        fixed_pool = read_jsonl(directory / "initial_pool.jsonl")
        pool = fixed_pool
        prev_counts = Counter(r["label"] for r in train)
        bundle = None
        if shared_calibration is not None:
            calibration_commit, bundle = shared_calibration
            commit = fingerprint([commit, calibration_commit])

        accepted_all = []
        new = []
        history = fixed_pool
        pending_comparison = None
        initial_online = []
        gold = {r["pair_id"]: r["label"] for r in splits["online"]}
        for i in range(5, 29):
            w = f"W{i}"
            group = [r for r in splits["online"] if r["window"] == w]
            dest = directory / w

            def initial_predictions():
                raw = (
                    score_repository(
                        predictor(active),
                        group,
                        pool if plan["rag_updates"] else fixed_pool,
                        bundle,
                    )
                    if group
                    else []
                )
                write_jsonl(dest / "predictions.jsonl", raw)
                return [dest / "predictions.jsonl"]

            commit = stages.run(
                w + "_inference", "online_learning", commit, initial_predictions
            )
            raw = read_jsonl(dest / "predictions.jsonl")
            held_labels = {r["pair_id"]: r["label"] for r in group}
            actual = [
                project_final_labels(
                    dict(r, gold_label=held_labels[r["pair_id"]]), final_labels
                )
                for r in raw
            ]
            initial_online.extend(actual)
            if group:
                validate_predictions(group, actual)
            commit = stages.run(
                w + "_metrics",
                "online_learning",
                commit,
                lambda: [write_json(dest / "metrics.json", evaluation(actual))],
            )
            if pending_comparison and group:

                def compare():
                    earlier = score_repository(
                        predictor(pending_comparison),
                        group,
                        pool if plan["rag_updates"] else fixed_pool,
                        bundle,
                        labels=True,
                    )
                    validate_predictions(group, earlier)
                    write_jsonl(dest / "before_refresh.jsonl", earlier)
                    write_json(
                        dest / "refresh_comparison.json",
                        dict(
                            window=w,
                            cohort=fingerprint(group),
                            before=evaluation(earlier),
                            after=evaluation(actual),
                        ),
                    )
                    return [
                        dest / "before_refresh.jsonl",
                        dest / "refresh_comparison.json",
                    ]

                commit = stages.run(
                    w + "_refresh_comparison", "online_learning", commit, compare
                )
                pending_comparison = None
            if not plan["triage"]:
                continue

            def finalize():
                def reinfer(rows, working):
                    return score_repository(predictor(active), rows, working, bundle)

                if raw:
                    process_sprint(
                        raw,
                        pool if plan["rag_updates"] else fixed_pool,
                        prev_counts,
                        online_cfg,
                        dest,
                        fingerprint([identity, w, commit]),
                        reinfer,
                        sequence=len(train) + len(accepted_all),
                        simulated_labels=(
                            held_labels
                            if online_cfg.get("feedback_mode", "simulated")
                            == "simulated"
                            else None
                        ),
                        update_retrieval=plan["rag_updates"],
                        final_labels=final_labels,
                    )
                else:
                    write_jsonl(dest / "accepted.jsonl", [])
                    write_jsonl(dest / "pool.jsonl", pool)
                    write_json(
                        dest / "summary.json",
                        dict(review_workload([]), accepted_counts={}),
                    )
                return [
                    dest / "accepted.jsonl",
                    dest / "pool.jsonl",
                    dest / "summary.json",
                    *sorted(dest.glob("*/review.csv")),
                    *sorted(dest.glob("*/items.jsonl")),
                    *sorted(dest.glob("*/batch.json")),
                    *sorted(dest.glob("reinference.json")),
                    *sorted(dest.glob("medium_predictions.jsonl")),
                ]

            commit = stages.run(w + "_decisions", "online_learning", commit, finalize)
            done = read_jsonl(dest / "accepted.jsonl")
            accepted_all.extend(done)
            new.extend(eligible_refresh_rows(done))
            if plan["rag_updates"]:
                pool = read_jsonl(dest / "pool.jsonl")
            prev_counts = Counter(r["accepted_label"] for r in done)
            if plan["lora_refresh"] and (i - 4) % plan["period"] == 0 and new:
                corpus, summary = build_refresh_corpus(
                    new,
                    eligible_refresh_rows(history),
                    augment_to_balance=False,
                    new_data_ratio=online_cfg["new_data_ratio"],
                    replay_ratio=online_cfg["replay_ratio"],
                    seed=42 + i,
                )
                selection = dict(
                    summary,
                    new_ids=[r["pair_id"] for r in new],
                    replay_ids=[r["pair_id"] for r in corpus[len(new) :]],
                )
                commit = stages.run(
                    w + "_refresh_sources",
                    "online_learning",
                    [commit, fingerprint(selection)],
                    lambda: [write_json(dest / "refresh_sources.json", selection)],
                )
                pending_comparison = active
                active, commit = training_stage(
                    w + "_refresh", corpus, active, commit, False
                )
                if plan["rag_updates"]:
                    history = pool
                else:
                    # LoRA-only retains training evidence separately from frozen inference retrieval.
                    from haireder.online_learning.pool_manager import (
                        update_pool_snapshot,
                    )

                    history, _ = update_pool_snapshot(
                        history,
                        records(new, len(train) + len(accepted_all) - len(new)),
                        capacity=online_cfg["pool_capacity"],
                        recency_partition_ratio=online_cfg["recency_partition_ratio"],
                        difficulty_partition_ratio=online_cfg[
                            "difficulty_partition_ratio"
                        ],
                        quota_label_counts=prev_counts,
                    )
                new = []
        test = splits["test"]

        def final():
            rows = score_repository(
                predictor(active),
                test,
                pool if plan["rag_updates"] else fixed_pool,
                bundle,
                labels=True,
            )
            validate_predictions(test, rows)
            paths = []
            write_jsonl(directory / "test_predictions.jsonl", rows)
            metrics = evaluation(rows)
            if pending_comparison:
                first = [r for r in test if r["window"] == "W29"]
                if first:
                    earlier = score_repository(
                        predictor(pending_comparison),
                        first,
                        pool if plan["rag_updates"] else fixed_pool,
                        bundle,
                        labels=True,
                    )
                    validate_predictions(first, earlier)
                    write_jsonl(directory / "w29_before_refresh.jsonl", earlier)
                    paths.append(directory / "w29_before_refresh.jsonl")
                    write_json(
                        directory / "w29_refresh_comparison.json",
                        dict(
                            window="W29",
                            cohort=fingerprint(first),
                            before=evaluation(earlier),
                            after=evaluation([r for r in rows if r["window"] == "W29"]),
                        ),
                    )
                    paths.append(directory / "w29_refresh_comparison.json")
            write_json(
                directory / "summary.json",
                dict(
                    held_out=metrics,
                    held_out_final_categories=final_category_metrics(rows),
                    workload=review_workload(accepted_all, gold),
                    online_overall=evaluation(initial_online),
                    online={
                        f"W{i}": evaluation(
                            [r for r in initial_online if r["window"] == f"W{i}"]
                        )
                        for i in range(5, 29)
                    },
                    phases={
                        f"W{i}–W{i + 3}": dict(
                            **evaluation(
                                [
                                    r
                                    for r in initial_online
                                    if i <= int(r["window"][1:]) < i + 4
                                ]
                            ),
                            workload=review_workload(
                                [
                                    r
                                    for r in accepted_all
                                    if i <= int(r["window"][1:]) < i + 4
                                ],
                                gold,
                            ),
                        )
                        for i in range(5, 29, 4)
                    },
                    initial_weights_fingerprint=model_selection[
                        "initial_weights_fingerprint"
                    ],
                    augmentation=(
                        json.loads(
                            (
                                directory / "initial/augmentation/balance.json"
                            ).read_text()
                        )
                        if plan["augmentation"]
                        else None
                    ),
                    cohort=fingerprint(test),
                    plan=plan,
                ),
            )
            return [
                directory / "test_predictions.jsonl",
                directory / "summary.json",
                *paths,
            ]

        commit = stages.run("final_evaluation", "final_evaluation", commit, final)
        if with_baselines and plan["variant"] == "full":
            from .baselines import run_baseline

            training = full_supervision(splits)
            for key in PAPER_BASELINES:
                dest = directory / "baselines" / key

                def baseline():
                    run_baseline(
                        key,
                        train,
                        [],
                        test,
                        dest,
                        device=device,
                        model_cfg=model_config,
                        batch_size=PAPER_BASELINE_BATCH_SIZE,
                        gold_supervision=training,
                        final_labels=final_labels,
                        held_out=test,
                        manifest=manifest,
                    )
                    return artifact_files(dest)

                stages.run(key, "baselines", commit, baseline)
        if stages.seek:
            raise ValueError(f"Unknown start stage {stages.seek}")
        write_status(directory, stages, identity)
