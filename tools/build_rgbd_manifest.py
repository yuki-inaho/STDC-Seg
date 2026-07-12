from __future__ import annotations

import argparse
from pathlib import Path

from rgbd_seg.manifest import DatasetPairSuffixes, PairManifestError, build_split_manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build RGB-D pair manifest JSONL")
    parser.add_argument("--root", required=True, help="D-01 root directory")
    parser.add_argument("--split", required=True, choices=["train", "valid"], help="Dataset split")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--rgb-suffix", default="_rgb.jpg")
    parser.add_argument("--depth-suffix", default="_depth.png")
    parser.add_argument("--mask-suffix", default="_ann.png")
    parser.add_argument(
        "--class-values",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Allowed mask labels",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    suffixes = DatasetPairSuffixes(args.rgb_suffix, args.depth_suffix, args.mask_suffix)

    try:
        records = build_split_manifest(
            root=Path(args.root),
            split=args.split,
            output=Path(args.output),
            suffixes=suffixes,
            class_values=args.class_values,
        )
    except PairManifestError as exc:
        print(f"MANIFEST_ERROR: {exc}")
        for item in exc.errors:
            print(f"- {item}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}")
        return 1

    print(f"manifest generated: {args.output} (count={len(records)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
