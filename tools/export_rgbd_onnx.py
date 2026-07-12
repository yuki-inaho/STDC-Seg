from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgbd_seg.export import (  # noqa: E402
    EVALUATION_LOGITS_PROFILE,
    RELEASE_MASK_PROFILE,
    export_evaluation_logits_profile,
    export_release_mask_profile,
)
from tools.train_rgbd import compose_rgbd_config  # noqa: E402


def _normalize_overrides(raw_args: list[str]) -> tuple[str | None, list[str], Path | None]:
    checkpoint: str | None = None
    output_dir: Path | None = None
    normalized: list[str] = []

    for arg in raw_args:
        if arg.startswith("checkpoint="):
            checkpoint = arg.split("=", 1)[1]
            continue
        if arg.startswith("output_dir="):
            output_dir = Path(arg.split("=", 1)[1])
            continue
        if arg.startswith("export="):
            profile = arg.split("=", 1)[1].strip()
            if profile == "evaluation_logits":
                normalized.append("export=logits")
            elif profile == "logits":
                normalized.append("export=logits")
            elif profile in {"mask", RELEASE_MASK_PROFILE}:
                normalized.append("export=mask")
            else:
                raise ValueError(f"unsupported export profile: {profile!r}")
            continue
        normalized.append(arg)

    return checkpoint, normalized, output_dir


def main() -> int:
    try:
        checkpoint, overrides, output_dir = _normalize_overrides(sys.argv[1:])
        if checkpoint is None:
            raise ValueError("checkpoint path is required")

        cfg = compose_rgbd_config(overrides=["export=logits", *overrides])
        command = " ".join(["python", *sys.argv])
        profile = str(cfg.export.profile)
        output_dir = output_dir or Path(cfg.hydra.run.dir) / "export" / profile

        if profile == RELEASE_MASK_PROFILE:
            summary = export_release_mask_profile(
                checkpoint,
                cfg,
                output_dir=output_dir,
                command=command,
            )
        elif profile == EVALUATION_LOGITS_PROFILE:
            summary = export_evaluation_logits_profile(
                checkpoint,
                cfg,
                output_dir=output_dir,
                command=command,
            )
        else:
            raise ValueError(f"unsupported export profile in config: {profile!r}")

        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "error",
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "command": " ".join(["python", *sys.argv]),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
