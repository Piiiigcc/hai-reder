"""Regression coverage for the historical ordered cohort and its fine targets."""

import json
from zipfile import ZipFile

import pytest

from haireder.data.formal import build_formal
from haireder.data.table1 import identity_hashes
from haireder.taxonomy import load_taxonomy
from haireder.utils.config import load_yaml, project_root
from haireder.utils.io import read_jsonl, write_json, write_jsonl


def test_table1_preserves_reverse_views_and_verifies_frozen_negatives(tmp_path):
    root = project_root()
    cfg_path = root / "configs/dataset/formal_6repos.yaml"
    taxonomy_path = (
        root / "data/external/taxonomy_mapping/haireder_dependency_taxonomy.yaml"
    )
    cfg = load_yaml(cfg_path)
    cfg["target_repositories"] = ["Apache"]
    cfg["table1_reference"] = "reference.json"
    cfg["raw_sources"] = {
        "public_jira_zip": "archive.zip",
        "processed_pairs_json": "clean.json",
        "creation_history": "snapshot.jsonl",
    }
    cached_model = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    created = "2018-01-12T00:00:00+00:00"
    with ZipFile(tmp_path / "archive.zip", "w") as archive:
        archive.writestr(
            "source/jira_issuelinktype_information.json",
            json.dumps(
                {
                    "Apache": {
                        "Blocker": {"outward": "blocks", "inward": "is blocked by"},
                        "Dependency": {
                            "outward": "depends on",
                            "inward": "is dependency of",
                        },
                    }
                }
            ),
        )
    write_json(
        tmp_path / "clean.json",
        {
            "requirements": [
                dict(source="Apache", issue_key=key, project_key="A", created=created)
                for key in "abcdef"
            ],
            "dependency_pairs": [
                dict(
                    source_source="Apache",
                    target_source="Apache",
                    source_issue_key=left,
                    target_issue_key=right,
                    dependency_type=fine,
                    raw_link_type=raw,
                )
                for left, right in [("a", "b"), ("b", "a")]
                for fine, raw in [("Block", "Blocker"), ("Depend", "Dependency")]
            ],
        },
    )
    write_jsonl(
        tmp_path / "snapshot.jsonl",
        [
            dict(
                source="Apache",
                issue_key=key,
                created=created,
                creation_text=dict(summary=key, description=""),
                recorded_targets={"a": ["b"], "b": ["a"]}.get(key, []),
            )
            for key in "abcdef"
        ],
    )

    def candidate(left, right, positive):
        return dict(
            pair_id=f"jira:Apache:{left}:{right}",
            repo="Apache",
            window="W1",
            split="train",
            is_positive=positive,
            pair_available_at=created,
            dependency_type="Block" if positive else None,
            label="Temporal/Causal" if positive else "None",
            issue_i=dict(
                id=left, project="A", created=created, text=f"Summary: {left}"
            ),
            issue_j=dict(
                id=right, project="A", created=created, text=f"Summary: {right}"
            ),
            negative_mining=dict(backend="sbert", similarity=0.5),
        )

    reference = [
        candidate("a", "b", True),
        candidate("b", "a", True),
        candidate("c", "d", False),
        candidate("e", "f", False),
    ]
    write_json(
        tmp_path / "reference.json",
        dict(
            repository_split_counts={
                "Apache": dict(train=4, validation=0, online=0, test=0)
            },
            identity_hashes=identity_hashes(reference),
            sbert_revision=cached_model,
        ),
    )
    frozen = write_jsonl(tmp_path / "frozen.jsonl", reference)
    out = tmp_path / "output"
    args = (cfg, load_taxonomy(taxonomy_path), tmp_path, out, cfg_path, taxonomy_path)
    quick = build_formal(*args, positive_counts_only=True)
    assert quick["matches_table1_positive_ids"] and quick["matches_table1_counts"]
    assert not out.exists()

    manifest = build_formal(*args, frozen_table1_pairs=frozen)
    rows = read_jsonl(out / "formal_pairs.jsonl")
    assert [(r["pair_id"], r["label"]) for r in rows] == [
        ("jira:Apache:a:b", "Block"),
        ("jira:Apache:b:a", "Block"),
        ("jira:Apache:c:d", "No-Link"),
        ("jira:Apache:e:f", "No-Link"),
    ]
    assert all(r["dependency_types"] == ["Block", "Depend"] for r in rows[:2])
    assert manifest["table1_reference"]["matches_frozen_samples"]
    assert manifest["sbert_revision"] == cached_model
    assert manifest["repository_label_definitions"]["Apache"].keys() == {
        "Block",
        "Depend",
        "No-Link",
    }

    write_jsonl(frozen, reference[:3] + [candidate("c", "f", False)])
    with pytest.raises(ValueError, match="Re-mined Table 1 negatives differ"):
        build_formal(*args, frozen_table1_pairs=frozen)
    assert read_jsonl(out / "formal_pairs.jsonl") == rows
