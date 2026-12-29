"""Command-line interface for building and verifying ``ghost-atlas-v1``.

Usage:
    python -m ghost.atlas.cli build --output-dir artifacts/ghost-atlas-v1
    python -m ghost.atlas.cli verify --atlas-dir artifacts/ghost-atlas-v1

Invariants: ZERO bare ``assert`` statements, ZERO ``pickle`` / ``torch.save`` /
``torch.load`` / ``ghost.viz`` imports.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ghost.atlas.builder import build_ghost_atlas_v1, verify_ghost_atlas_v1
from ghost.atlas.schema import MAX_ATLAS_PACKAGE_BYTES, strict_json_dumps


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``ghost.atlas.cli``."""
    parser = argparse.ArgumentParser(
        prog="python -m ghost.atlas.cli",
        description="Build and verify the 4-track ghost-atlas-v1 benchmark package (< 500 MB).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="Build and verify a ghost-atlas-v1 package directory.",
    )
    p_build.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the built ghost-atlas-v1 package.",
    )
    p_build.add_argument(
        "--exp15-dir",
        type=Path,
        default=None,
        help="Optional exp15_group_ood directory (defaults to <repo-root>/artifacts/exp15_group_ood).",
    )
    p_build.add_argument(
        "--exp16-dir",
        type=Path,
        default=None,
        help="Optional exp16_6world_lora_wd output directory containing trained safetensors checkpoints.",
    )
    p_build.add_argument(
        "--exp13-dir",
        type=Path,
        default=None,
        help="Optional exp13_u35_anchored_rocket directory (defaults to <repo-root>/artifacts/exp13_u35_anchored_rocket).",
    )
    p_build.add_argument(
        "--pilot-dir",
        type=Path,
        default=None,
        help="Optional exp16_w6wd_pilot directory (defaults to <repo-root>/artifacts/exp16_w6wd_pilot).",
    )
    p_build.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root path override.",
    )
    p_build.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_ATLAS_PACKAGE_BYTES,
        help=f"Strict package size ceiling in decimal bytes (default: {MAX_ATLAS_PACKAGE_BYTES}).",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify an existing ghost-atlas-v1 package directory.",
    )
    p_verify.add_argument(
        "--atlas-dir",
        type=Path,
        required=True,
        help="Path to the ghost-atlas-v1 package directory to verify.",
    )
    p_verify.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_ATLAS_PACKAGE_BYTES,
        help=f"Strict package size ceiling in decimal bytes (default: {MAX_ATLAS_PACKAGE_BYTES}).",
    )
    p_verify.add_argument(
        "--no-datasets-check",
        action="store_true",
        help="Skip optional HuggingFace datasets.load_dataset check even if datasets is installed.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``ghost.atlas.cli``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "build":
        res = build_ghost_atlas_v1(
            args.output_dir,
            exp15_dir=args.exp15_dir,
            exp16_dir=args.exp16_dir,
            exp13_dir=args.exp13_dir,
            pilot_dir=args.pilot_dir,
            repo_root=args.repo_root,
            max_bytes=int(args.max_bytes),
        )
        print(strict_json_dumps(res, indent=2))
        return 0

    if args.command == "verify":
        res = verify_ghost_atlas_v1(
            args.atlas_dir,
            max_bytes=int(args.max_bytes),
            check_datasets=not bool(args.no_datasets_check),
        )
        print(strict_json_dumps(res, indent=2))
        return 0

    raise ValueError(f"Unsupported command: {args.command!r}")


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
