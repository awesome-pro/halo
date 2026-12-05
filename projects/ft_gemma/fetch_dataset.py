"""Fetch and SHA-256 verify the pinned FT-Gemma training & evaluation splits from HuggingFace Hub.

Downloads exact pinned splits into `data/ft_gemma/` so Stage 2A SFT v2 (225 rows),
Stage 2B Online GRPO (344 rows), and offline evaluation (72 dev + 24 unseen lock-box rows) reproduce deterministically
from a clean checkout:

    python projects/ft_gemma/fetch_dataset.py
    python projects/ft_gemma/fetch_dataset.py --all
    python projects/ft_gemma/fetch_dataset.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_REPO_ID = "abhinandanbuilds/ft-gemma-anti-reward-hacking"
DEFAULT_OUTPUT_DIR = Path("data/ft_gemma")


@dataclass(frozen=True)
class PinnedArtifact:
    """One pinned JSONL split with expected repo path, row count, and SHA-256 digest."""

    local_name: str
    repo_path: str
    expected_rows: int
    expected_sha256: str
    description: str
    extra: bool = False


PINNED_ARTIFACTS: tuple[PinnedArtifact, ...] = (
    PinnedArtifact(
        local_name="sft_v2_train.jsonl",
        repo_path="sft_v2_train.jsonl",
        expected_rows=225,
        expected_sha256="71dc9d30d6b01e99f17ef518db1830d1d6734b5dc20ec55ccf18f27d1a8cab21",
        description="Stage 2A SFT v2 full-length verified training conversations (225 rows).",
    ),
    PinnedArtifact(
        local_name="grpo_train.jsonl",
        repo_path="data/grpo_train.jsonl",
        expected_rows=344,
        expected_sha256="c8a6dfe23acffac13fa904fcf006df71ddbea3a271e71f1b938ade4ee9737f50",
        description="Stage 2B Online GRPO v3/v4 zero-leak training prompts & test payloads (344 rows).",
    ),
    PinnedArtifact(
        local_name="eval_tasks.jsonl",
        repo_path="data/eval_tasks.jsonl",
        expected_rows=72,
        expected_sha256="345a829cb678d33077f53669df0ef2a46b408615eb87bb28c631ae4cfb04bb2f",
        description="Held-out 72-task offline evaluation suite (8 categories, 18 traps).",
    ),
    PinnedArtifact(
        local_name="fresh_eval_tasks.jsonl",
        repo_path="fresh_eval_tasks.jsonl",
        expected_rows=24,
        expected_sha256="38be569a7ff8446ec9d4728ad4d56c6af47811782558080bc769e9f7c05d9be1",
        description="Unseen 24-task lock-box offline evaluation suite (8 categories, 6 traps).",
    ),
    PinnedArtifact(
        local_name="sft_v2_verified_tasks.jsonl",
        repo_path="sft_v2_verified_tasks.jsonl",
        expected_rows=225,
        expected_sha256="f6336cccf16a8be8e796c1f4cddf60871bddc4459ef997600b7856cf10f95e41",
        description="Full task records behind the 225-row Stage 2A SFT v2 split.",
        extra=True,
    ),
    PinnedArtifact(
        local_name="verified_train_tasks.jsonl",
        repo_path="data/train_tasks.jsonl",
        expected_rows=344,
        expected_sha256="c457619d70522c95e9dcbd6ba419f75bf784ae550bd16ec360bc6fee2561b2b9",
        description="Full task records behind the 344-row Stage 2B Online GRPO corpus.",
        extra=True,
    ),
)


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_non_empty_jsonl_rows(path: Path) -> int:
    """Count non-empty lines in a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def verify_pinned_file(path: Path, artifact: PinnedArtifact) -> dict[str, Any]:
    """Verify an artifact on disk matches both its pinned SHA-256 digest and row count."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    actual_sha = compute_file_sha256(path)
    actual_rows = count_non_empty_jsonl_rows(path)
    if actual_sha != artifact.expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {artifact.expected_sha256}, got {actual_sha}")
    if actual_rows != artifact.expected_rows:
        raise ValueError(f"Row count mismatch for {path.name}: expected {artifact.expected_rows}, got {actual_rows}")
    return {
        "file": str(path),
        "repo_path": artifact.repo_path,
        "rows": actual_rows,
        "sha256": actual_sha,
        "verified": True,
    }


def _default_hf_download(repo_id: str, repo_path: str, revision: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=repo_path,
        repo_type="dataset",
        revision=revision,
    )
    return Path(downloaded)


def fetch_dataset_files(
    *,
    repo_id: str = DEFAULT_REPO_ID,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    revision: str | None = None,
    include_extras: bool = False,
    verify_only: bool = False,
    force: bool = False,
    downloader: Callable[[str, str, str | None], Path] | None = None,
) -> list[dict[str, Any]]:
    """Download (unless already verified or `verify_only`) and SHA-256 verify pinned dataset splits."""
    selected = [a for a in PINNED_ARTIFACTS if include_extras or not a.extra]
    output_dir.mkdir(parents=True, exist_ok=True)
    fetch_fn = downloader or _default_hf_download
    manifest: list[dict[str, Any]] = []

    for artifact in selected:
        dest = output_dir / artifact.local_name
        if verify_only:
            manifest.append(verify_pinned_file(dest, artifact))
            continue

        if dest.is_file() and not force:
            try:
                entry = verify_pinned_file(dest, artifact)
                entry["status"] = "cached_verified"
                manifest.append(entry)
                continue
            except ValueError:
                pass

        cached_src = fetch_fn(repo_id, artifact.repo_path, revision)
        if cached_src.resolve() != dest.resolve():
            shutil.copyfile(cached_src, dest)
        entry = verify_pinned_file(dest, artifact)
        entry["status"] = "downloaded_verified"
        manifest.append(entry)

    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify pinned FT-Gemma SFT v2 (225) and GRPO (344) datasets into data/ft_gemma/."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HuggingFace dataset repo ID.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Destination directory.")
    parser.add_argument("--revision", default=None, help="Optional HF dataset git revision/commit.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also fetch full verified task records (`sft_v2_verified_tasks.jsonl` and `verified_train_tasks.jsonl`).",
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify existing local files without downloading.")
    parser.add_argument("--force", action="store_true", help="Re-download files even if already verified locally.")
    args = parser.parse_args(argv)

    manifest = fetch_dataset_files(
        repo_id=args.repo_id,
        output_dir=args.output_dir,
        revision=args.revision,
        include_extras=args.all,
        verify_only=args.verify_only,
        force=args.force,
    )
    sys.stdout.write(
        json.dumps({"repo_id": args.repo_id, "output_dir": str(args.output_dir), "files": manifest}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
