"""Construct the paper cohort on the fixed UTC calendar."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import tempfile

from .table1 import (
    identity_hashes,
    load_table1_catalog,
    load_table1_inputs,
    verify_table1_reference,
)
from .pair_construction import (
    mine_hard_negatives_for_window,
    stratified_sample_positive,
)
from .windowing import (
    build_positive_pairs,
    build_fixed_sprints,
    parse_jira_datetime,
    pair_identity,
    format_datetime,
    requirement_text,
)
from haireder.taxonomy import NO_LINK, repository_taxonomy, resolve_final_label_mapping
from haireder.utils.io import read_jsonl, write_json, write_jsonl


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_recorded_edge(source, target, label, direction, *, symmetric=False):
    """Orient Jira inward/outward mirrors according to the link type."""
    if direction == "inward":
        source, target = target, source
    elif direction != "outward":
        raise ValueError(f"Unknown Jira link direction: {direction}")
    if symmetric:
        source, target = sorted((source, target))
    return source, target, label


def final_labels_for_manifest(manifest):
    definitions = manifest["repository_label_definitions"]
    return resolve_final_label_mapping(
        (label for vocabulary in definitions.values() for label in vocabulary),
        manifest.get("fine_to_broad"),
    )


def build_formal(
    config,
    taxonomy,
    root,
    output,
    config_path,
    taxonomy_path,
    backend=None,
    *,
    shared_test_dir=None,
    positive_counts_only=False,
    frozen_table1_pairs=None,
    allow_resampled_table1_negatives=False,
):
    cfg = config["formal_run"]
    profile = config.get("cohort_profile", "archive_wide")
    if profile not in {"table1", "archive_wide"}:
        raise ValueError(f"Unknown formal cohort profile: {profile}")
    table1 = profile == "table1"
    if not table1 and (frozen_table1_pairs or allow_resampled_table1_negatives):
        raise ValueError(
            "Frozen Table 1 options require the Table 1 dataset configuration"
        )
    repos = config["target_repositories"]
    backend = backend or config["pair_construction"]["negative_mining_backend"]
    if frozen_table1_pairs and backend != "sbert":
        raise ValueError("A frozen Table 1 input is for the original SBERT cohort")
    model = config["pair_construction"]["sbert_model_name"]
    canonical_dir = (
        Path(shared_test_dir)
        if shared_test_dir is not None
        else root / "data/processed/splits"
    )
    shared_test = canonical_dir / "formal_test.jsonl"
    if backend == "random" and (
        not shared_test.exists() or output.resolve() == shared_test.parent.resolve()
    ):
        raise ValueError(
            "Random training negatives require a separate directory and a frozen canonical test split"
        )

    def portable(path):
        try:
            return str(Path(path).relative_to(root))
        except ValueError:
            return str(path)

    history = root / config["raw_sources"]["creation_history"]
    archive = root / config["raw_sources"]["public_jira_zip"]
    input_paths = [history, config_path, taxonomy_path, archive]
    if table1:
        input_paths.extend(
            (
                root / config["raw_sources"]["processed_pairs_json"],
                root / config["table1_reference"],
            )
        )
    if not history.exists():
        raise FileNotFoundError(f"Build creation-time issue histories first: {history}")
    if backend == "random":
        canonical = json.loads((canonical_dir / "formal_manifest.json").read_text())
        if canonical["artifacts"].get(shared_test.name) != file_hash(
            shared_test
        ) or any(
            canonical["inputs"].get(portable(path)) != file_hash(path)
            for path in input_paths
        ):
            raise ValueError("Unverified shared test cohort")
    _, calendar = build_fixed_sprints(
        [], cfg["start_date"], cfg["end_date"], cfg["sprint_days"], cfg
    )
    declared = sum(
        (cfg[f"{role}_windows"] for role in ("train", "validation", "online", "test")),
        [],
    )
    if sorted(declared) != sorted(w.window for w in calendar):
        raise ValueError("Every calendar window must have exactly one split")
    validation_start = parse_jira_datetime(
        next(w.start_at for w in calendar if w.role == "validation")
    )
    if table1:
        source = root / config["raw_sources"]["processed_pairs_json"]
        reference_path = root / config["table1_reference"]
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing historical requirement pairs: {source}. "
                "Run extract_public_jira_requirements.py and clean_public_jira_dependency_data.py --pairs-only."
            )
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        eligible, known, positives, metadata, duplicates = load_table1_inputs(
            history, source, repos, taxonomy
        )
        catalogue = load_table1_catalog(archive, repos, taxonomy)
        repository_definitions = {
            repo: repository_taxonomy(catalogue[repo]).label_definitions
            for repo in repos
        }
        final_labels = resolve_final_label_mapping(
            {
                label
                for vocabulary in repository_definitions.values()
                for label in vocabulary
            },
            config.get("fine_to_broad"),
            taxonomy=taxonomy,
        )
    else:
        (
            eligible,
            known,
            positives,
            metadata,
            duplicates,
            repository_definitions,
            final_labels,
        ) = _load_archive_wide_inputs(
            history, repos, config, taxonomy, validation_start
        )
    for repo, rows in positives.items():
        positives[repo], _ = build_fixed_sprints(
            rows, cfg["start_date"], cfg["end_date"], cfg["sprint_days"], cfg
        )
        if table1:
            for row in positives[repo]:
                fine = row["dependency_type"]
                if (
                    fine not in repository_definitions[repo]
                    or final_labels[fine] != row["label"]
                ):
                    raise ValueError(
                        f"Historical target is outside the pinned taxonomy: {row['pair_id']}"
                    )
                row["label"] = fine

    by_window = defaultdict(list)
    for rows in positives.values():
        for row in rows:
            by_window[row["window"]].append(row)
    cap = cfg.get("max_pairs_per_window")
    ratio = cfg["negative_ratio"]
    if ratio != 1:
        raise ValueError("Paper cohort requires one negative for each positive")
    rng = random.Random(cfg["seed"])
    selected = defaultdict(list)
    for window, rows in by_window.items():
        for row in stratified_sample_positive(rows, cap // 2, rng) if cap else rows:
            selected[row["repo"], window].append(row)
    if positive_counts_only or table1:
        counts = {
            repo: dict.fromkeys(("train", "validation", "online", "test"), 0)
            for repo in repos
        }
        for (repo, _), rows in selected.items():
            counts[repo][rows[0]["split"]] += len(rows)
        projected = {
            repo: {split: 2 * n for split, n in splits.items()}
            for repo, splits in counts.items()
        }
        report = {"positive_counts": counts, "projected_balanced_counts": projected}
        if table1:
            hashes = identity_hashes(row for rows in selected.values() for row in rows)
            report["matches_table1_positive_ids"] = all(
                group["positive"] == reference["identity_hashes"][split]["positive"]
                for split, group in hashes.items()
            )
            report["matches_table1_counts"] = (
                projected == reference["repository_split_counts"]
            )
        if positive_counts_only:
            return report
        if (
            not report["matches_table1_positive_ids"]
            or not report["matches_table1_counts"]
        ):
            raise ValueError(
                f"Historical positives differ before negative sampling: {report}"
            )
    frozen = defaultdict(list)
    if frozen_table1_pairs:
        for row in read_jsonl(frozen_table1_pairs):
            if not row["is_positive"]:
                frozen[row["repo"], row["window"]].append(row)
        if set(frozen) != set(selected):
            raise ValueError(
                "Frozen negative groups differ from the expected repositories and windows"
            )
    result = []
    for repo in repos:
        issues = []
        for r in eligible[repo]:
            issues.append(
                (
                    parse_jira_datetime(r["created"]),
                    dict(
                        id=r["issue_key"],
                        created=r["created"],
                        project=r["project_key"],
                        text=requirement_text(r),
                    ),
                )
            )
        issues.sort(key=lambda item: (item[0], item[1]["id"]))
        times = [x[0] for x in issues]
        frozen_issues = {issue["id"]: issue for _, issue in issues} if frozen else {}
        from bisect import bisect_left

        for w in calendar:
            if backend == "random" and w.role == "test":
                continue
            pos = selected[repo, w.window]
            if not pos:
                continue
            if frozen:
                negatives = frozen[repo, w.window]
                if len(negatives) != len(pos):
                    raise ValueError(
                        f"{repo} {w.window}: frozen negative quota differs"
                    )
                for row in negatives:
                    left, right = row["issue_i"]["id"], row["issue_j"]["id"]
                    if (
                        left == right
                        or (left, right) in known[repo]
                        or (right, left) in known[repo]
                        or row["split"] != w.role
                        or row["negative_mining"]["backend"] != "sbert"
                        or row["pair_id"] != pair_identity(repo, left, right)
                        or row["pair_available_at"]
                        != format_datetime(
                            max(
                                parse_jira_datetime(row[k]["created"])
                                for k in ("issue_i", "issue_j")
                            )
                        )
                        or any(
                            frozen_issues.get(row[k]["id"]) != row[k]
                            for k in ("issue_i", "issue_j")
                        )
                    ):
                        raise ValueError(f"Invalid frozen negative: {row['pair_id']}")
                    row["label"] = NO_LINK
                result.extend(pos + negatives)
                continue
            lo = bisect_left(times, parse_jira_datetime(w.start_at))
            hi = bisect_left(times, parse_jira_datetime(w.end_at))
            current = [v for _, v in issues[lo:hi]]
            limit = cfg.get("max_negative_candidate_issues_per_window")
            if limit and len(current) > limit:
                current = rng.sample(current, limit)
            pool = {v["id"]: v for v in current}
            anchors = set(pool)
            args = (w.window, w.role, pos, pool, known[repo], len(pos), rng)

            def mine(method):
                return mine_hard_negatives_for_window(
                    *args, backend=method, sbert_model_name=model, anchor_ids=anchors
                )

            actual = "sbert" if backend == "random" and w.role == "test" else backend
            # The random-negative ablation reuses the published held-out file.
            negatives = mine(actual)
            if len(negatives) < len(pos):
                for _, issue in reversed(issues[:lo]):
                    pool[issue["id"]] = issue
                    if len(pool) >= len(anchors) + max(128, 2 * len(pos)):
                        break
                negatives = mine(actual)
            if len(negatives) != len(pos):
                raise ValueError(
                    f"{repo} {w.window}: only {len(negatives)} unlinked negatives for {len(pos)} positives"
                )
            for negative in negatives:
                negative["label"] = NO_LINK
                if any(
                    negative[side]["id"] not in anchors
                    for side in ("issue_i", "issue_j")
                ):
                    negative["negative_mining"]["candidate_source"] = (
                        "current_and_prior_repository_requirements"
                    )
            result.extend(pos + negatives)
        print(f"{repo}: {len(positives[repo])} eligible directed positives", flush=True)
    if backend == "random":
        with shared_test.open() as handle:
            result.extend(json.loads(line) for line in handle)
    result.sort(key=lambda row: (row["pair_available_at"], row["pair_id"]))
    if len(result) != len({r["pair_id"] for r in result}):
        raise ValueError("Duplicate entity identity")
    if table1:
        counts, identity, matches = verify_table1_reference(result, reference)
        if not all(match["positive"] for match in matches.values()):
            raise ValueError(
                "Table 1 ordered positive IDs or fine targets differ from the frozen reference"
            )
        mismatched_negatives = [
            split
            for split, match in matches.items()
            if not match["negative"] and (backend != "random" or split == "test")
        ]
        if mismatched_negatives and (
            frozen_table1_pairs or not allow_resampled_table1_negatives
        ):
            raise ValueError(
                f"Re-mined Table 1 negatives differ in {mismatched_negatives}. "
                "Use --frozen-table1-pairs with the private historical file for exact replay, "
                "or --allow-resampled-table1-negatives to explicitly record the different IDs."
            )
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        mode="formal",
        identical_raw_duplicates=duplicates,
        data_version=config["data_version"],
        cohort_profile=profile,
        dataset_config=portable(config_path),
        repository_label_definitions=repository_definitions,
        creation_snapshot=portable(history),
        fine_to_broad=final_labels,
        label_availability="retrospective_archive_without_link_creation_timestamps",
        vocabulary_policy={
            repo: (
                "pinned_public_jira_link_catalogue"
                if table1
                else "configured_jira_catalogue"
                if repo in config.get("repository_label_definitions", {})
                else "pre_validation_endpoint_edges"
            )
            for repo in repos
        },
        candidate_protocol="one semantic hard negative per positive, current-window anchor with prior-window backfill",
        negative_mining_backend=backend,
        sbert_model=model,
        repositories=repos,
        window_count=len(calendar),
        window_strategy="fixed_sprints",
        start_date=cfg["start_date"],
        end_date=cfg["end_date"],
        sprint_days=cfg["sprint_days"],
        split_config=cfg,
        seed=cfg["seed"],
        repository_reports=metadata,
        total_positive_pairs=len(result) // 2,
        total_negative_pairs=len(result) // 2,
        total_pairs=len(result),
        split_counts={},
        class_counts={},
        artifacts={},
        inputs={portable(path): file_hash(path) for path in input_paths},
        windows=[],
    )
    if table1:
        if mismatched_negatives:
            manifest["data_version"] += "_resampled_negatives"
        manifest["processed_pairs_json"] = portable(source)
        manifest["table1_reference"] = dict(
            reference=portable(reference_path),
            repository_split_counts=counts,
            identity_hashes=identity,
            matches=matches,
            matches_frozen_samples=all(
                all(group.values()) for group in matches.values()
            ),
            negative_source="private_frozen_pairs"
            if frozen
            else "sbert_replay"
            if backend == "sbert"
            else backend,
        )
    if backend == "sbert" and frozen:
        manifest["sbert_revision"] = reference["sbert_revision"]
    if backend == "sbert" and not frozen:
        from .pair_construction import sentence_encoder

        backbone = sentence_encoder(model)[0].auto_model
        manifest["sbert_revision"] = getattr(backbone.config, "_commit_hash", None)
    for w in calendar:
        counts = Counter(r["label"] for r in result if r["window"] == w.window)
        manifest["windows"].append(
            dict(asdict(w), count=sum(counts.values()), label_counts=dict(counts))
        )
    with tempfile.TemporaryDirectory(dir=output) as directory:
        tmp = Path(directory)
        write_jsonl(tmp / "formal_pairs.jsonl", result)
        for split in ("train", "validation", "online", "test"):
            rows = [r for r in result if r["split"] == split]
            write_jsonl(tmp / f"formal_{split}.jsonl", rows)
            manifest["split_counts"][split] = len(rows)
            counts = Counter(r["label"] for r in rows)
            manifest["class_counts"][split] = {
                label: counts[label]
                for label in sorted(set().union(*repository_definitions.values()))
            }
        for path in sorted(tmp.glob("*.jsonl")):
            manifest["artifacts"][path.name] = file_hash(path)
            path.replace(output / path.name)
        write_json(tmp / "formal_manifest.json", manifest).replace(
            output / "formal_manifest.json"
        )
    print(json.dumps(manifest["split_counts"]), flush=True)
    return manifest


def _load_archive_wide_inputs(history, repos, config, taxonomy, validation_start):
    eligible = defaultdict(list)
    graph = defaultdict(dict)
    known = defaultdict(set)
    definitions = defaultdict(lambda: defaultdict(set))
    link_definitions = defaultdict(list)
    created_by_repository = defaultdict(dict)
    raw_counts = defaultdict(Counter)
    seen = {}
    duplicates = 0
    with history.open() as handle:
        for line in handle:
            snap = json.loads(line)
            repo, key = snap["source"], snap["issue_key"]
            if repo not in repos:
                continue
            if "recorded_links" not in snap:
                raise ValueError(
                    "Rebuild the creation snapshot with recorded link types and directions"
                )
            ident = (repo, key)
            digest = sha256(json.dumps(snap, sort_keys=True).encode()).digest()
            if ident in seen:
                if seen[ident] != digest:
                    raise ValueError(f"Conflicting raw issue versions {ident}")
                duplicates += 1
                continue
            seen[ident] = digest
            created_by_repository[repo][key] = parse_jira_datetime(snap["created"])
            raw_counts[repo]["snapshot_issues"] += 1
            raw_counts[repo][f"issue_type:{snap.get('issue_type') or 'unknown'}"] += 1
            for link in snap["recorded_links"]:
                target, label = link["target"], link["label"]
                known[repo].add((key, target))
                if label is None:
                    raw_counts[repo][
                        "untyped_link_records_excluded_from_negatives"
                    ] += 1
                    continue
                left, right, _ = canonical_recorded_edge(
                    key,
                    target,
                    label,
                    link["direction"],
                    symmetric=link.get("symmetric", False) or label == "Relate",
                )
                link_definitions[repo].append((key, target, label, link["definition"]))
                raw_counts[repo]["link_records"] += 1
                edge_key = (left, right, label)
                if edge_key in graph[repo]:
                    raw_counts[repo]["duplicate_or_mirrored_links"] += 1
                else:
                    graph[repo][edge_key] = dict(
                        source_issue_key=left,
                        target_issue_key=right,
                        source_source=repo,
                        target_source=repo,
                        dependency_type=label,
                        raw_link_type=link["raw_type"],
                    )
            if snap["creation_text"]:
                eligible[repo].append(
                    dict(
                        source=repo,
                        issue_key=key,
                        project_key=snap.get("project"),
                        created=snap["created"],
                        creation_text=snap["creation_text"],
                    )
                )
            else:
                raw_counts[repo]["excluded_incomplete_creation_text"] += 1
    del seen
    # Freeze the vocabulary before validation. A documented Jira catalogue can supply it.
    # Later-only types stay excluded from negatives and are itemized in the cohort manifest.
    supplied_vocabularies = config.get("repository_label_definitions", {})
    if not supplied_vocabularies.keys() <= set(repos):
        raise ValueError("Unknown repository in configured label vocabularies")
    repository_definitions = {}
    for repo in repos:
        if repo in supplied_vocabularies:
            vocabulary = supplied_vocabularies[repo]
        else:
            timestamps = created_by_repository[repo]
            for source, target, label, definition in link_definitions[repo]:
                if all(
                    timestamps.get(key) is not None
                    and timestamps[key] < validation_start
                    for key in (source, target)
                ):
                    definitions[repo][label].add(definition)
            vocabulary = {
                label: min(choices) for label, choices in definitions[repo].items()
            }
        repository_definitions[repo] = repository_taxonomy(vocabulary).label_definitions
    final_labels = resolve_final_label_mapping(
        (
            label
            for vocabulary in repository_definitions.values()
            for label in vocabulary
        ),
        config.get("fine_to_broad"),
        taxonomy=taxonomy,
    )
    positives = {}
    metadata = {}
    for repo in repos:
        rows, metadata[repo] = build_positive_pairs(
            dict(
                requirements=eligible[repo], dependency_pairs=list(graph[repo].values())
            ),
            repo,
            repository_taxonomy(repository_definitions[repo]),
        )
        vocabulary = repository_definitions[repo]
        endpoints = {r["issue_key"] for r in eligible[repo]}
        unknown = Counter(
            edge["dependency_type"]
            for edge in graph[repo].values()
            if edge["dependency_type"] not in vocabulary
            and {edge["source_issue_key"], edge["target_issue_key"]} <= endpoints
        )
        metadata[repo]["unseen_link_types_outside_closed_set"] = dict(unknown)
        rows = [dict(row, source="public_jira_creation_snapshot") for row in rows]
        metadata[repo]["source_counts"] = dict(raw_counts[repo])
        positives[repo] = rows
    return (
        eligible,
        known,
        positives,
        metadata,
        duplicates,
        repository_definitions,
        final_labels,
    )
