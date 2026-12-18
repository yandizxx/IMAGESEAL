"""Minimal runnable demo for Imageseal (zero-GPU L1 hygiene batch audit)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from imageseal import load_preset, run_batch_qa


def _sharp_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:512, 0:512]
    rad = np.hypot(xx - 256.0, yy - 256.0)
    rings = 38.0 * np.sin(rad / 2.6) + 22.0 * np.cos((xx - yy) / 5.5)
    r = np.clip(92 + 0.18 * xx + rings + rng.integers(-1, 2, (512, 512)), 20, 235)
    g = np.clip(108 + 0.14 * yy + rings + rng.integers(-1, 2, (512, 512)), 20, 235)
    b = np.clip(124 + 0.12 * (512 - xx) + rings + rng.integers(-1, 2, (512, 512)), 20, 235)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _run(in_dir: Path, out_dir: Path) -> dict[str, object]:
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = _sharp_frame(1)
    Image.fromarray(clean).save(in_dir / "01_clean.png")
    Image.fromarray(clean).save(in_dir / "02_duplicate.png")
    Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(in_dir / "03_flat_collapse.png")
    summary = run_batch_qa(in_dir, out_dir, load_preset("t2i_batch_hygiene"), route_mode="copy")
    return {
        "total": summary.total,
        "passed": summary.passed,
        "reviewed": summary.reviewed,
        "rejected": summary.rejected,
        "report": str(summary.report_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run minimal Imageseal L1 hygiene demo.")
    parser.add_argument("--out", type=str, default=None, help="Output directory for demo QA report and routed files.")
    args = parser.parse_args(argv)
    if args.out:
        out_dir = Path(args.out)
        with tempfile.TemporaryDirectory(prefix="imageseal_demo_in_") as tmp_in:
            res = _run(Path(tmp_in), out_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="imageseal_demo_") as tmp:
            root = Path(tmp)
            res = _run(root / "inputs", root / "qa_out")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
