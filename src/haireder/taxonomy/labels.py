"""Canonical HAI-ReDeR dependency labels and mapping helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from haireder.utils.config import resolve_path
from haireder.utils.config import load_yaml


LABEL_NONE = "None"
LABEL_GENERAL = "General Relation"
LABEL_DUPLICATION = "Duplication"
LABEL_COMPOSITION = "Composition"
LABEL_TEMPORAL = "Temporal/Causal"
LABEL_WORKFLOW = "Workflow"

LABELS = [
    LABEL_NONE,
    LABEL_GENERAL,
    LABEL_DUPLICATION,
    LABEL_COMPOSITION,
    LABEL_TEMPORAL,
    LABEL_WORKFLOW,
]


@dataclass(frozen=True)
class Taxonomy:
    """In-memory taxonomy mapping."""

    labels: list[str]
    label_definitions: dict[str, str]
    normalized_dependency_type_to_label: dict[str, str]

    def map_normalized_type(self, dependency_type: str) -> str | None:
        """Map a normalized Public Jira dependency type to a HAI-ReDeR label."""
        return self.normalized_dependency_type_to_label.get(dependency_type)

    def require_label(self, label: str) -> str:
        """Validate and return a canonical label."""
        if label not in self.labels:
            raise ValueError(f"Unknown HAI-ReDeR label: {label}")
        return label


def load_taxonomy(path: str | Path = "data/external/taxonomy_mapping/haireder_dependency_taxonomy.yaml") -> Taxonomy:
    """Load the taxonomy YAML file."""
    payload: dict[str, Any] = load_yaml(resolve_path(path))
    labels = list(payload.get("labels", []))
    if labels != LABELS:
        raise ValueError(f"Taxonomy labels do not match canonical order: {labels}")
    mapping = dict(payload.get("normalized_dependency_type_to_label", {}))
    invalid_labels = sorted({label for label in mapping.values() if label not in labels})
    if invalid_labels:
        raise ValueError(f"Mapping contains invalid labels: {invalid_labels}")
    return Taxonomy(
        labels=labels,
        label_definitions=dict(payload.get("label_definitions", {})),
        normalized_dependency_type_to_label=mapping,
    )


NO_LINK = "No-Link"
_REPOSITORY_TAXONOMY: ContextVar[Taxonomy | None] = ContextVar(
    "repository_taxonomy", default=None
)


def repository_taxonomy(definitions: dict[str, str]) -> Taxonomy:
    """Create a fixed repository vocabulary from the released Jira link schema."""
    labels = [
        NO_LINK,
        *sorted(set(definitions) - {NO_LINK}, key=lambda name: (name.casefold(), name)),
    ]
    return Taxonomy(
        labels,
        dict(
            definitions,
            **{
                NO_LINK: "No issue link is recorded in either direction in the dataset."
            },
        ),
        {name: name for name in labels[1:]},
    )


def resolve_final_label_mapping(
    fine_labels: Iterable[str],
    overrides: Mapping[str, str | None] | None = None,
    *,
    taxonomy: Taxonomy | None = None,
) -> dict[str, str]:
    """Resolve the prediction-to-category crosswalk for a closed fine-label vocabulary."""
    broad = taxonomy or load_taxonomy()
    mapping = {label: label for label in LABELS}
    mapping.update(broad.normalized_dependency_type_to_label)
    mapping[NO_LINK] = LABEL_NONE
    # Older formal manifests used null for types without an explicit broad class.
    if overrides is not None:
        mapping.update(
            {fine: final for fine, final in overrides.items() if final is not None}
        )
    invalid = {
        fine: final
        for fine, final in mapping.items()
        if final not in LABELS
        or (final == LABEL_NONE) != (fine in {LABEL_NONE, NO_LINK})
    }
    if invalid:
        raise ValueError(f"Invalid final category mapping: {invalid}")
    labels = sorted(set(fine_labels))
    missing = [label for label in labels if label not in mapping]
    if missing:
        raise ValueError(
            f"Missing final categories for {missing}. Set fine_to_broad in the dataset configuration and rebuild the cohort."
        )
    return {label: mapping[label] for label in labels}


@contextmanager
def use_taxonomy(taxonomy: Taxonomy):
    """Scope a repository run, including its prompts and metrics, to its vocabulary."""
    token = _REPOSITORY_TAXONOMY.set(taxonomy)
    try:
        yield
    finally:
        _REPOSITORY_TAXONOMY.reset(token)


def active_taxonomy() -> Taxonomy:
    return _REPOSITORY_TAXONOMY.get() or load_taxonomy()


def active_labels() -> list[str]:
    taxonomy = _REPOSITORY_TAXONOMY.get()
    return taxonomy.labels if taxonomy is not None else LABELS
