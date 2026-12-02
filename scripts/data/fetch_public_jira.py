#!/usr/bin/env python3
"""Download and verify the pinned Public Jira archive used by the formal cohort."""

import argparse
from hashlib import sha256
from pathlib import Path
from subprocess import CalledProcessError, run


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/raw/public_jira/2025-06-23 ThePublicJiraDataset.zip"
URL = "https://zenodo.org/records/15719919/files/2025-06-23%20ThePublicJiraDataset.zip?download=1"
SIZE = 5_813_135_238
SHA256 = "b68e3b73b7745a33bea9539e09acb0a98c7076942037b8ba79b8e0460fdf009a"


def verify_archive(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"Unexpected archive size: {path}. Expected {SIZE:,} bytes.")
    with path.open("rb") as handle:
        digest = sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch: {path}. Expected {SHA256}.")


def fetch_archive(path):
    if path.exists():
        verify_archive(path)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    if not partial.exists() or partial.stat().st_size < SIZE:
        run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                URL,
            ],
            check=True,
        )
    verify_archive(partial)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        action = verify_archive if args.verify_only else fetch_archive
        action(args.archive)
    except FileNotFoundError as exc:
        parser.exit(1, f"Required file or executable is missing: {exc.filename}\n")
    except (CalledProcessError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {args.archive} ({SHA256})")


if __name__ == "__main__":
    main()
