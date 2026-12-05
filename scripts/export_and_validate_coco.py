"""Export X-AnyLabeling annotations to COCO JSON and validate ADR-006 + geometry invariants."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

FRAME_TS_PATTERN = re.compile(r"_f(?P<frame_idx>\d+)_t(?P<timestamp>\d+(?:\.\d+)?)s$")
ALLOWED_CLASS_NAME = "bag"
BAG_CATEGORY_ID = 1


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    """Validation parameters matching ADR-006 temporal split and RTMDet single-class contract."""

    dataset_dir: Path = Path("data/dataset")
    split_boundary_sec: float = 420.0
    embargo_half_sec: float = 2.0
    clip_bounds: bool = False
    check_only: bool = False

    @property
    def train_max_sec(self) -> float:
        return self.split_boundary_sec - self.embargo_half_sec

    @property
    def val_min_sec(self) -> float:
        return self.split_boundary_sec + self.embargo_half_sec


@dataclass(frozen=True, slots=True)
class ParsedImageRecord:
    """Parsed image + validated boxes from one X-AnyLabeling frame."""

    file_name: str
    frame_idx: int
    timestamp_sec: float
    width: int
    height: int
    bboxes_xywh: tuple[tuple[float, float, float, float], ...]


def parse_frame_metadata(image_path: Path) -> tuple[int, float]:
    """Extract frame_idx and timestamp_sec encoded in the image stem."""
    match = FRAME_TS_PATTERN.search(image_path.stem)
    if match is None:
        raise ValueError(
            f"Image filename '{image_path.name}' does not match '*_f<idx>_t<sec>s.<ext>' pattern."
        )
    return int(match.group("frame_idx")), float(match.group("timestamp"))


def _extract_rect_xyxy(
    shape: dict[str, Any],
    width: int,
    height: int,
    clip_bounds: bool,
    context: str,
) -> tuple[float, float, float, float]:
    """Normalize a 2-point or 4-point X-AnyLabeling rectangle/polygon to (x1, y1, x2, y2)."""
    label = str(shape.get("label", "")).strip()
    if label != ALLOWED_CLASS_NAME:
        raise ValueError(f"{context}: unexpected label '{label}' (expected '{ALLOWED_CLASS_NAME}')")

    shape_type = str(shape.get("shape_type", "rectangle"))
    if shape_type not in {"rectangle", "polygon"}:
        raise ValueError(f"{context}: unsupported shape_type '{shape_type}'")

    raw_points = shape.get("points")
    if not isinstance(raw_points, list) or len(raw_points) < 2:
        raise ValueError(f"{context}: shape has fewer than 2 points")

    xs: list[float] = []
    ys: list[float] = []
    for pt in raw_points:
        if not isinstance(pt, list) or len(pt) != 2:
            raise ValueError(f"{context}: malformed point {pt!r}")
        px, py = float(pt[0]), float(pt[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError(f"{context}: non-finite coordinate ({px}, {py})")
        xs.append(px)
        ys.append(py)

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    if clip_bounds:
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))

    if x1 < 0.0 or y1 < 0.0 or x2 > float(width) or y2 > float(height):
        raise ValueError(
            f"{context}: bbox ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}) "
            f"out of image bounds {width}x{height} (pass --clip-bounds to clamp edge drag)"
        )
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"{context}: degenerate bbox with non-positive area ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})"
        )

    return x1, y1, x2, y2


def load_split_records(
    split_dir: Path,
    clip_bounds: bool,
) -> tuple[list[ParsedImageRecord], list[str]]:
    """Read all images and matching X-AnyLabeling JSONs in a split directory."""
    if not split_dir.exists():
        return [], [f"Split directory does not exist: {split_dir}"]

    image_paths = sorted(
        p
        for p in split_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        return [], [f"No image files found in {split_dir}"]

    records: list[ParsedImageRecord] = []
    errors: list[str] = []

    for img_path in image_paths:
        try:
            frame_idx, timestamp_sec = parse_frame_metadata(img_path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        with Image.open(img_path) as im:
            width, height = im.size

        json_path = img_path.with_suffix(".json")
        bboxes: list[tuple[float, float, float, float]] = []
        if json_path.exists():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"{json_path.name}: invalid JSON ({exc})")
                continue

            shapes = payload.get("shapes", [])
            if not isinstance(shapes, list):
                errors.append(f"{json_path.name}: 'shapes' must be a list")
                continue

            for idx, shape in enumerate(shapes):
                context = f"{json_path.name}[shape #{idx}]"
                try:
                    x1, y1, x2, y2 = _extract_rect_xyxy(shape, width, height, clip_bounds, context)
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                bboxes.append((round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)))

        records.append(
            ParsedImageRecord(
                file_name=img_path.name,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                width=width,
                height=height,
                bboxes_xywh=tuple(bboxes),
            )
        )

    return records, errors


def validate_temporal_split(
    train_records: Sequence[ParsedImageRecord],
    val_records: Sequence[ParsedImageRecord],
    cfg: ValidationConfig,
) -> list[str]:
    """Verify ADR-006 temporal ordering, embargo window, and zero overlap."""
    errors: list[str] = []
    if not train_records:
        errors.append("Train split is empty.")
    if not val_records:
        errors.append("Validation split is empty.")
    if errors:
        return errors

    for rec in train_records:
        if rec.timestamp_sec > cfg.train_max_sec + 1e-6:
            errors.append(
                f"ADR-006 leakage: train image '{rec.file_name}' has t={rec.timestamp_sec:.2f}s "
                f"> train_max={cfg.train_max_sec:.2f}s"
            )

    for rec in val_records:
        if rec.timestamp_sec < cfg.val_min_sec - 1e-6:
            errors.append(
                f"ADR-006 leakage: val image '{rec.file_name}' has t={rec.timestamp_sec:.2f}s "
                f"< val_min={cfg.val_min_sec:.2f}s"
            )

    train_frames = {r.frame_idx for r in train_records}
    val_frames = {r.frame_idx for r in val_records}
    overlap_frames = train_frames & val_frames
    if overlap_frames:
        errors.append(f"Frame overlap between train and val: {sorted(overlap_frames)[:10]}")

    train_files = {r.file_name for r in train_records}
    val_files = {r.file_name for r in val_records}
    overlap_files = train_files & val_files
    if overlap_files:
        errors.append(f"Filename overlap between train and val: {sorted(overlap_files)[:10]}")

    max_train_frame = max(train_frames)
    min_val_frame = min(val_frames)
    if max_train_frame >= min_val_frame:
        errors.append(
            f"Temporal ordering violated: max(train.frame_idx)={max_train_frame} "
            f">= min(val.frame_idx)={min_val_frame}"
        )

    return errors


def records_to_coco(
    records: Sequence[ParsedImageRecord],
    split_name: str,
) -> dict[str, Any]:
    """Convert validated records into MMDetection 3.x CocoDataset JSON."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, rec in enumerate(sorted(records, key=lambda r: r.frame_idx), start=1):
        images.append(
            {
                "id": img_id,
                "file_name": rec.file_name,
                "width": rec.width,
                "height": rec.height,
                "frame_idx": rec.frame_idx,
                "timestamp_sec": round(rec.timestamp_sec, 3),
            }
        )
        for x, y, w, h in rec.bboxes_xywh:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": BAG_CATEGORY_ID,
                    "bbox": [x, y, w, h],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": f"Conveyor bag cleaned dataset ({split_name})",
            "version": "1.0",
        },
        "licenses": [],
        "categories": [
            {"id": BAG_CATEGORY_ID, "name": ALLOWED_CLASS_NAME, "supercategory": "object"}
        ],
        "images": images,
        "annotations": annotations,
    }


def _count_raw_backup_boxes(ann_path: Path) -> int | None:
    if not ann_path.exists():
        return None
    try:
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        anns = data.get("annotations", [])
        return len(anns) if isinstance(anns, list) else None
    except Exception:
        return None


def run_export_and_validation(cfg: ValidationConfig) -> int:
    """Validate both splits and optionally write train_clean.json and val_clean.json."""
    train_dir = cfg.dataset_dir / "images" / "train"
    val_dir = cfg.dataset_dir / "images" / "val"
    ann_dir = cfg.dataset_dir / "annotations"

    train_records, train_errors = load_split_records(train_dir, clip_bounds=cfg.clip_bounds)
    val_records, val_errors = load_split_records(val_dir, clip_bounds=cfg.clip_bounds)
    temporal_errors = validate_temporal_split(train_records, val_records, cfg)

    all_errors = [*train_errors, *val_errors, *temporal_errors]
    if all_errors:
        print(f"[FAIL] Found {len(all_errors)} validation error(s):", file=sys.stderr)
        for err in all_errors[:30]:
            print(f"  - {err}", file=sys.stderr)
        if len(all_errors) > 30:
            print(f"  ... and {len(all_errors) - 30} more", file=sys.stderr)
        return 1

    train_coco = records_to_coco(train_records, "train")
    val_coco = records_to_coco(val_records, "val")

    raw_train_boxes = _count_raw_backup_boxes(ann_dir / "raw_pseudo_train.json")
    raw_val_boxes = _count_raw_backup_boxes(ann_dir / "raw_pseudo_val.json")

    if not cfg.check_only:
        ann_dir.mkdir(parents=True, exist_ok=True)
        (ann_dir / "train_clean.json").write_text(
            json.dumps(train_coco, indent=2), encoding="utf-8"
        )
        (ann_dir / "val_clean.json").write_text(json.dumps(val_coco, indent=2), encoding="utf-8")

    train_boxes = len(train_coco["annotations"])
    val_boxes = len(val_coco["annotations"])
    train_empty = sum(1 for r in train_records if not r.bboxes_xywh)
    val_empty = sum(1 for r in val_records if not r.bboxes_xywh)

    print("[OK] All ADR-006 temporal split and bbox geometry checks passed.")
    print(
        f"  TRAIN: {len(train_records)} images ({train_empty} empty), {train_boxes} boxes"
        + (f" (raw backup: {raw_train_boxes})" if raw_train_boxes is not None else "")
        + f" | frames {min(r.frame_idx for r in train_records)}..{max(r.frame_idx for r in train_records)}"
    )
    print(
        f"  VAL:   {len(val_records)} images ({val_empty} empty), {val_boxes} boxes"
        + (f" (raw backup: {raw_val_boxes})" if raw_val_boxes is not None else "")
        + f" | frames {min(r.frame_idx for r in val_records)}..{max(r.frame_idx for r in val_records)}"
    )
    if not cfg.check_only:
        print(f"  Saved: {ann_dir / 'train_clean.json'}")
        print(f"  Saved: {ann_dir / 'val_clean.json'}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> ValidationConfig:
    parser = argparse.ArgumentParser(
        description="Validate X-AnyLabeling dataset against ADR-006 and export COCO JSON."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/dataset"))
    parser.add_argument("--split-boundary-sec", type=float, default=420.0)
    parser.add_argument("--embargo-half-sec", type=float, default=2.0)
    parser.add_argument(
        "--clip-bounds",
        action="store_true",
        help="Clamp tiny manual drag overshoots to [0, W] x [0, H]",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate only without writing train_clean.json / val_clean.json",
    )
    args = parser.parse_args(argv)
    return ValidationConfig(
        dataset_dir=args.dataset_dir,
        split_boundary_sec=args.split_boundary_sec,
        embargo_half_sec=args.embargo_half_sec,
        clip_bounds=args.clip_bounds,
        check_only=args.check_only,
    )


def main(argv: Sequence[str] | None = None) -> None:
    cfg = parse_args(argv)
    raise SystemExit(run_export_and_validation(cfg))


if __name__ == "__main__":
    main()
