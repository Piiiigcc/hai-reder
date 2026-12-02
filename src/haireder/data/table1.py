"""Reproduce and verify the ordered cohort behind HAILink Table 1."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile

from .link_catalog import LINK_TYPE_MAPPING
from .windowing import build_positive_pairs, parse_jira_datetime


SPLITS = ("train", "validation", "online", "test")


def load_table1_inputs(history, source, repositories, taxonomy):
    """Apply the historical requirement intersection and record-backed link screen."""
    with source.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    requirements = {
        (row["source"], row["issue_key"]): (row["created"], row["project_key"])
        for row in payload.pop("requirements")
        if row["source"] in repositories
    }
    eligible = defaultdict(list)
    recorded = defaultdict(set)
    duplicate_checks = {}
    duplicates = 0
    with history.open(encoding="utf-8") as handle:
        for line in handle:
            snap = json.loads(line)
            repo, key = snap["source"], snap["issue_key"]
            if repo not in repositories:
                continue
            recorded[repo].update((key, target) for target in snap["recorded_targets"])
            identity = (repo, key)
            fingerprint = sha256(
                json.dumps(
                    [snap["created"], snap["creation_text"]], sort_keys=True
                ).encode()
            ).digest()
            if identity in duplicate_checks:
                if duplicate_checks[identity] != fingerprint:
                    raise ValueError(
                        f"Conflicting creation snapshot copies: {identity}"
                    )
                duplicates += 1
                continue
            duplicate_checks[identity] = fingerprint
            if identity in requirements and snap["creation_text"]:
                created, project = requirements[identity]
                if parse_jira_datetime(created) != parse_jira_datetime(snap["created"]):
                    raise ValueError(f"Creation date mismatch for {identity}")
                eligible[repo].append(
                    dict(
                        source=repo,
                        issue_key=key,
                        project_key=project,
                        created=snap["created"],
                        creation_text=snap["creation_text"],
                    )
                )
    return _table1_positives(
        payload["dependency_pairs"],
        recorded,
        eligible,
        repositories,
        taxonomy,
        duplicates,
    )


def _table1_positives(edges, recorded, eligible, repositories, taxonomy, duplicates):
    verified = defaultdict(list)
    known = {repo: set(recorded[repo]) for repo in repositories}
    for edge in edges:
        repo = edge["source_source"]
        if repo not in known or repo != edge["target_source"]:
            continue
        left, right = edge["source_issue_key"], edge["target_issue_key"]
        known[repo].add((left, right))
        if (left, right) in recorded[repo] or (right, left) in recorded[repo]:
            verified[repo].append(edge)
    positives, metadata = {}, {}
    for repo in repositories:
        positives[repo], metadata[repo] = build_positive_pairs(
            dict(requirements=eligible[repo], dependency_pairs=verified[repo]),
            repo,
            taxonomy,
        )
    return eligible, known, positives, metadata, duplicates


def load_table1_catalog(archive_path, repositories, taxonomy):
    """Freeze each label vocabulary from the published Jira schema."""
    with ZipFile(archive_path) as archive:
        member = next(
            name
            for name in archive.namelist()
            if name.endswith("/jira_issuelinktype_information.json")
        )
        catalogue = json.loads(archive.read(member))
    definitions = {}
    for repo in repositories:
        normalized = {}
        for raw_name, schema in sorted(catalogue[repo].items()):
            name = LINK_TYPE_MAPPING.get(raw_name, raw_name)
            if taxonomy.map_normalized_type(name) is not None:
                outward = schema.get("outward") or raw_name
                inward = schema.get("inward") or raw_name
                normalized.setdefault(
                    name,
                    f"Jira link type {name}. Outward: {outward}. Inward: {inward}. "
                    "Both ordered views of the recorded link share this label.",
                )
        definitions[repo] = normalized
    return definitions


def identity_hashes(rows):
    """Hash sets of ordered IDs, timestamps and normalized targets by split and polarity."""
    members = defaultdict(list)
    for row in rows:
        positive = row["is_positive"]
        key = row["split"], "positive" if positive else "negative"
        members[key].append(
            [
                row["pair_id"],
                row["window"],
                row["pair_available_at"],
                row["dependency_type"] if positive else None,
            ]
        )
    return {
        split: {
            polarity: sha256(
                json.dumps(
                    sorted(members[split, polarity]),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            for polarity in ("positive", "negative")
        }
        for split in SPLITS
    }


def verify_table1_reference(rows, reference):
    actual_counts = Counter((row["repo"], row["split"]) for row in rows)
    actual = {
        repo: {split: actual_counts[repo, split] for split in SPLITS}
        for repo in sorted({row["repo"] for row in rows})
    }
    expected = reference["repository_split_counts"]
    if actual != expected:
        raise ValueError(f"Table 1 repository/split counts differ: {actual}")
    fingerprints = identity_hashes(rows)
    matches = {
        split: {
            kind: observed == reference["identity_hashes"][split][kind]
            for kind, observed in group.items()
        }
        for split, group in fingerprints.items()
    }
    return actual, fingerprints, matches
