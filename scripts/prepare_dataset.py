"""Prepare a stratified conveyor bag dataset for X-AnyLabeling with ADR-006 temporal split.

Scans the source video with the current detector (and optional SQLite anomaly records),
selects a representative validation split (422..600s) and a priority-ordered training
split (0..418s) with a 4-second embargo around the 420s boundary, and writes:
  - JPEG frames + native X-AnyLabeling (LabelMe) per-image JSON files
  - Immutable raw pseudo-label backups in COCO JSON format
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv.base import Detection  # noqa: E402
from src.cv.detector import MMDetectionDetector  # noqa: E402

SplitName = Literal["train", "val"]
BucketName = Literal["p0_hard", "p1_base", "p2_neg", "val"]

# Same conveyor ROI mask bounds used to detect belt motion vs idle pauses.
BELT_ROI_SLICE = (slice(60, 360), slice(30, 380))
XANYLABELING_VERSION = "2.4.4"
BAG_CATEGORY_ID = 1
BAG_CLASS_NAME = "bag"


@dataclass(frozen=True, slots=True)
class DatasetPrepConfig:
    """Configuration for stratified frame sampling and ADR-006 temporal splitting."""

    video_path: Path = Path("input.mp4")
    output_dir: Path = Path("data/dataset")
    db_path: Path | None = Path("data/tasks.db")
    split_boundary_sec: float = 420.0
    embargo_half_sec: float = 2.0
    val_total: int = 60
    val_neg_target: int = 6
    train_hard_target: int = 70
    train_base_target: int = 80
    train_neg_target: int = 20
    min_gap_sec: float = 1.2
    hard_box_threshold: int = 3
    motion_diff_threshold: float = 1.8
    sample_step_frames: int = 5
    force: bool = False

    @property
    def train_max_sec(self) -> float:
        return self.split_boundary_sec - self.embargo_half_sec

    @property
    def val_min_sec(self) -> float:
        return self.split_boundary_sec + self.embargo_half_sec


@dataclass(frozen=True, slots=True)
class FrameCandidate:
    """Metadata and pre-label detections for a scanned video frame."""

    frame_idx: int
    timestamp_sec: float
    width: int
    height: int
    detections: tuple[Detection, ...]
    roi_motion: float
    is_db_anomaly: bool
    hard_score: float

    @property
    def num_boxes(self) -> int:
        return len(self.detections)


@dataclass(frozen=True, slots=True)
class SelectedFrame:
    """A chosen frame assigned to a split and priority bucket."""

    candidate: FrameCandidate
    split: SplitName
    bucket: BucketName

    @property
    def image_filename(self) -> str:
        c = self.candidate
        return f"{self.bucket}_f{c.frame_idx:05d}_t{c.timestamp_sec:06.2f}s.jpg"


def compute_box_iou(a: Detection, b: Detection) -> float:
    """Compute IoU between two axis-aligned detections."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / max(union, 1e-6)


def compute_hard_score(
    detections: Sequence[Detection],
    roi_motion: float,
    is_db_anomaly: bool,
    hard_box_threshold: int,
    motion_diff_threshold: float,
) -> float:
    """Rank training frames by likelihood of detector errors (FP bursts, overlaps, edge cuts)."""
    score = 0.0
    n = len(detections)

    if n >= hard_box_threshold:
        score += 100.0 + 25.0 * float(n - hard_box_threshold)

    if is_db_anomaly:
        score += 40.0

    for det in detections:
        area = det.area
        aspect = det.width / max(det.height, 1.0)
        if area < 1200.0 or area > 9500.0:
            score += 30.0
        if aspect < 0.50 or aspect > 2.20:
            score += 20.0
        if det.y1 < 85.0 or det.y2 > 335.0:
            score += 15.0

    max_iou = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            max_iou = max(max_iou, compute_box_iou(detections[i], detections[j]))
    if max_iou > 0.15:
        score += 25.0 + 40.0 * max_iou

    if n == 2 and roi_motion >= motion_diff_threshold:
        score += 10.0

    return round(score, 2)


def load_train_anomaly_frames(
    db_path: Path | None,
    fps: float,
    train_max_sec: float,
) -> set[int]:
    """Load distinct frame indices of overlap/size anomalies strictly within the train segment."""
    if db_path is None or not db_path.exists():
        return set()

    max_frame = int(train_max_sec * fps)
    anomaly_frames: set[int] = set()
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT DISTINCT frame_idx, type
                FROM anomalies
                WHERE frame_idx IS NOT NULL AND frame_idx <= ?
                """,
                (max_frame,),
            ).fetchall()
            for frame_idx, anomaly_type in rows:
                t_lower = str(anomaly_type).lower()
                if "overlap" in t_lower or "abnormal_size" in t_lower:
                    anomaly_frames.add(int(frame_idx))
        finally:
            conn.close()
    except sqlite3.Error:
        return set()

    return anomaly_frames


def _has_min_gap(
    timestamp_sec: float,
    selected_timestamps: Sequence[float],
    min_gap_sec: float,
) -> bool:
    return all(abs(timestamp_sec - ts) >= min_gap_sec for ts in selected_timestamps)


def _select_uniform(
    pool: Sequence[FrameCandidate],
    target_count: int,
    already_selected_ts: list[float],
    min_gap_sec: float,
) -> list[FrameCandidate]:
    """Pick frames evenly spaced across time from pool while respecting min_gap_sec."""
    if target_count <= 0 or not pool:
        return []

    ordered = sorted(pool, key=lambda c: c.frame_idx)
    t_start = ordered[0].timestamp_sec
    t_end = ordered[-1].timestamp_sec

    if target_count == 1 or t_end <= t_start:
        anchors = [0.5 * (t_start + t_end)]
    else:
        step = (t_end - t_start) / float(target_count - 1)
        anchors = [t_start + i * step for i in range(target_count)]

    picked: list[FrameCandidate] = []
    used_indices: set[int] = set()

    for anchor in anchors:
        best: FrameCandidate | None = None
        best_dist = float("inf")
        for cand in ordered:
            if cand.frame_idx in used_indices:
                continue
            if not _has_min_gap(cand.timestamp_sec, already_selected_ts, min_gap_sec):
                continue
            dist = abs(cand.timestamp_sec - anchor)
            if dist < best_dist:
                best_dist = dist
                best = cand
        if best is not None:
            picked.append(best)
            used_indices.add(best.frame_idx)
            already_selected_ts.append(best.timestamp_sec)

    return picked


def select_stratified_frames(
    candidates: Sequence[FrameCandidate],
    cfg: DatasetPrepConfig,
) -> tuple[list[SelectedFrame], list[SelectedFrame]]:
    """Select train and validation frames enforcing ADR-006 temporal split and embargo."""
    train_pool = [c for c in candidates if c.timestamp_sec <= cfg.train_max_sec]
    val_pool = [c for c in candidates if c.timestamp_sec >= cfg.val_min_sec]

    # --- Validation split: strictly representative (no hard-example selection bias) ---
    val_ts: list[float] = []
    val_active = [
        c for c in val_pool if c.num_boxes > 0 and c.roi_motion >= cfg.motion_diff_threshold
    ]
    if len(val_active) < cfg.val_total - cfg.val_neg_target:
        val_active = [c for c in val_pool if c.num_boxes > 0]
    val_empty = [c for c in val_pool if c.num_boxes == 0]

    val_pos_target = max(0, cfg.val_total - cfg.val_neg_target)
    val_picked_pos = _select_uniform(val_active, val_pos_target, val_ts, cfg.min_gap_sec)
    val_picked_neg = _select_uniform(val_empty, cfg.val_neg_target, val_ts, cfg.min_gap_sec)

    val_picked_ids = {c.frame_idx for c in val_picked_pos} | {c.frame_idx for c in val_picked_neg}
    val_shortfall = cfg.val_total - len(val_picked_ids)
    val_extra: list[FrameCandidate] = []
    if val_shortfall > 0:
        remaining_val = [c for c in val_pool if c.frame_idx not in val_picked_ids]
        val_extra = _select_uniform(remaining_val, val_shortfall, val_ts, cfg.min_gap_sec)

    val_selected = [
        SelectedFrame(candidate=c, split="val", bucket="val")
        for c in sorted(
            [*val_picked_pos, *val_picked_neg, *val_extra],
            key=lambda x: x.frame_idx,
        )
    ]

    # --- Train split: p0_hard (priority) + p1_base (uniform active) + p2_neg (hard negatives) ---
    train_ts: list[float] = []
    used_train_ids: set[int] = set()

    hard_candidates = sorted(
        [c for c in train_pool if c.hard_score > 0.0],
        key=lambda c: (-c.hard_score, -c.num_boxes, c.frame_idx),
    )
    train_hard: list[FrameCandidate] = []
    for cand in hard_candidates:
        if len(train_hard) >= cfg.train_hard_target:
            break
        if _has_min_gap(cand.timestamp_sec, train_ts, cfg.min_gap_sec):
            train_hard.append(cand)
            train_ts.append(cand.timestamp_sec)
            used_train_ids.add(cand.frame_idx)

    base_pool = [
        c
        for c in train_pool
        if c.frame_idx not in used_train_ids
        and c.num_boxes > 0
        and c.roi_motion >= cfg.motion_diff_threshold
    ]
    if len(base_pool) < cfg.train_base_target:
        base_pool = [c for c in train_pool if c.frame_idx not in used_train_ids and c.num_boxes > 0]
    train_base = _select_uniform(base_pool, cfg.train_base_target, train_ts, cfg.min_gap_sec)
    used_train_ids.update(c.frame_idx for c in train_base)

    neg_pool = [c for c in train_pool if c.frame_idx not in used_train_ids and c.num_boxes == 0]
    train_neg = _select_uniform(neg_pool, cfg.train_neg_target, train_ts, cfg.min_gap_sec)
    used_train_ids.update(c.frame_idx for c in train_neg)

    train_target_total = cfg.train_hard_target + cfg.train_base_target + cfg.train_neg_target
    train_shortfall = train_target_total - len(used_train_ids)
    if train_shortfall > 0:
        remaining_train = [c for c in train_pool if c.frame_idx not in used_train_ids]
        extra_base = _select_uniform(remaining_train, train_shortfall, train_ts, cfg.min_gap_sec)
        train_base.extend(extra_base)
        used_train_ids.update(c.frame_idx for c in extra_base)

    train_selected = [
        *[
            SelectedFrame(candidate=c, split="train", bucket="p0_hard")
            for c in sorted(train_hard, key=lambda x: (-x.hard_score, x.frame_idx))
        ],
        *[
            SelectedFrame(candidate=c, split="train", bucket="p1_base")
            for c in sorted(train_base, key=lambda x: x.frame_idx)
        ],
        *[
            SelectedFrame(candidate=c, split="train", bucket="p2_neg")
            for c in sorted(train_neg, key=lambda x: x.frame_idx)
        ],
    ]

    return train_selected, val_selected


def build_xanylabeling_payload(selected: SelectedFrame) -> dict[str, Any]:
    """Serialize a selected frame's detections into X-AnyLabeling (LabelMe) JSON format."""
    c = selected.candidate
    shapes: list[dict[str, Any]] = []
    for det in c.detections:
        x1 = max(0.0, min(float(c.width), round(det.x1, 2)))
        y1 = max(0.0, min(float(c.height), round(det.y1, 2)))
        x2 = max(0.0, min(float(c.width), round(det.x2, 2)))
        y2 = max(0.0, min(float(c.height), round(det.y2, 2)))
        if x2 <= x1 or y2 <= y1:
            continue
        shapes.append(
            {
                "label": BAG_CLASS_NAME,
                "score": round(float(det.confidence), 4),
                "points": [[x1, y1], [x2, y2]],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
            }
        )

    return {
        "version": XANYLABELING_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": selected.image_filename,
        "imageData": None,
        "imageHeight": c.height,
        "imageWidth": c.width,
    }


def build_coco_backup(selected_frames: Sequence[SelectedFrame]) -> dict[str, Any]:
    """Build a standard COCO JSON payload for raw pseudo-label archiving."""
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, item in enumerate(
        sorted(selected_frames, key=lambda s: s.candidate.frame_idx), start=1
    ):
        c = item.candidate
        images.append(
            {
                "id": img_id,
                "file_name": item.image_filename,
                "width": c.width,
                "height": c.height,
                "frame_idx": c.frame_idx,
                "timestamp_sec": round(c.timestamp_sec, 3),
                "bucket": item.bucket,
            }
        )
        for det in c.detections:
            x1 = max(0.0, min(float(c.width), det.x1))
            y1 = max(0.0, min(float(c.height), det.y1))
            x2 = max(0.0, min(float(c.width), det.x2))
            y2 = max(0.0, min(float(c.height), det.y2))
            w = x2 - x1
            h = y2 - y1
            if w <= 0.0 or h <= 0.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": BAG_CATEGORY_ID,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                    "score": round(float(det.confidence), 4),
                }
            )
            ann_id += 1

    return {
        "info": {
            "description": "Conveyor bag raw pseudo-labels (pre-manual cleanup backup)",
            "version": "1.0",
        },
        "licenses": [],
        "categories": [{"id": BAG_CATEGORY_ID, "name": BAG_CLASS_NAME, "supercategory": "object"}],
        "images": images,
        "annotations": annotations,
    }


def scan_video_candidates(cfg: DatasetPrepConfig) -> tuple[list[FrameCandidate], float, int]:
    """Pass 1: scan video with current detector and collect per-frame statistics."""
    if not cfg.video_path.exists():
        raise FileNotFoundError(f"Video file not found: {cfg.video_path}")

    cap = cv2.VideoCapture(str(cfg.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {cfg.video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    anomaly_frames = load_train_anomaly_frames(cfg.db_path, fps, cfg.train_max_sec)

    detector = MMDetectionDetector(device="cpu")
    detector.load_model()

    candidates: list[FrameCandidate] = []
    prev_roi_gray: np.ndarray | None = None
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_idx % cfg.sample_step_frames == 0:
                h, w = frame.shape[:2]
                timestamp_sec = frame_idx / fps

                roi = frame[BELT_ROI_SLICE[0], BELT_ROI_SLICE[1]]
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                if prev_roi_gray is not None and prev_roi_gray.shape == roi_gray.shape:
                    roi_motion = float(np.mean(cv2.absdiff(roi_gray, prev_roi_gray)))
                else:
                    roi_motion = 0.0
                prev_roi_gray = roi_gray

                batch = detector.detect(frame, frame_idx=frame_idx, timestamp=timestamp_sec)
                dets = tuple(batch.detections)

                is_train_anomaly = timestamp_sec <= cfg.train_max_sec and any(
                    (frame_idx + offset) in anomaly_frames for offset in range(-2, 3)
                )
                hard_score = (
                    compute_hard_score(
                        detections=dets,
                        roi_motion=roi_motion,
                        is_db_anomaly=is_train_anomaly,
                        hard_box_threshold=cfg.hard_box_threshold,
                        motion_diff_threshold=cfg.motion_diff_threshold,
                    )
                    if timestamp_sec <= cfg.train_max_sec
                    else 0.0
                )

                candidates.append(
                    FrameCandidate(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        width=w,
                        height=h,
                        detections=dets,
                        roi_motion=roi_motion,
                        is_db_anomaly=is_train_anomaly,
                        hard_score=hard_score,
                    )
                )

            frame_idx += 1
    finally:
        cap.release()

    return candidates, fps, total_frames


def export_selected_frames(
    cfg: DatasetPrepConfig,
    train_selected: Sequence[SelectedFrame],
    val_selected: Sequence[SelectedFrame],
) -> dict[str, Any]:
    """Pass 2: sequentially extract selected JPEG frames, X-AnyLabeling JSONs, and COCO backups."""
    train_img_dir = cfg.output_dir / "images" / "train"
    val_img_dir = cfg.output_dir / "images" / "val"
    ann_dir = cfg.output_dir / "annotations"

    existing_jsons = list(train_img_dir.glob("*.json")) + list(val_img_dir.glob("*.json"))
    if existing_jsons and not cfg.force:
        raise FileExistsError(
            f"Found {len(existing_jsons)} existing annotation JSONs under {cfg.output_dir}. "
            "Pass --force to overwrite (warning: wipes manual edits)."
        )

    for folder in (train_img_dir, val_img_dir, ann_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if cfg.force:
        for folder in (train_img_dir, val_img_dir):
            for old_file in folder.glob("*"):
                if old_file.is_file():
                    old_file.unlink()

    target_by_idx: dict[int, SelectedFrame] = {
        item.candidate.frame_idx: item for item in [*train_selected, *val_selected]
    }
    written_count = 0

    cap = cv2.VideoCapture(str(cfg.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen video for extraction: {cfg.video_path}")

    frame_idx = 0
    try:
        while written_count < len(target_by_idx):
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            selected = target_by_idx.get(frame_idx)
            if selected is not None:
                target_dir = train_img_dir if selected.split == "train" else val_img_dir
                img_path = target_dir / selected.image_filename
                json_path = img_path.with_suffix(".json")

                cv2.imwrite(str(img_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                payload = build_xanylabeling_payload(selected)
                json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                written_count += 1

            frame_idx += 1
    finally:
        cap.release()

    for folder in (train_img_dir, val_img_dir):
        (folder / "classes.txt").write_text(f"{BAG_CLASS_NAME}\n", encoding="utf-8")

    raw_train = build_coco_backup(train_selected)
    raw_val = build_coco_backup(val_selected)
    (ann_dir / "raw_pseudo_train.json").write_text(
        json.dumps(raw_train, indent=2), encoding="utf-8"
    )
    (ann_dir / "raw_pseudo_val.json").write_text(json.dumps(raw_val, indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "video_path": str(cfg.video_path),
        "split_boundary_sec": cfg.split_boundary_sec,
        "embargo_range_sec": [cfg.train_max_sec, cfg.val_min_sec],
        "min_gap_sec": cfg.min_gap_sec,
        "train_count": len(train_selected),
        "val_count": len(val_selected),
        "train_buckets": {
            "p0_hard": sum(1 for s in train_selected if s.bucket == "p0_hard"),
            "p1_base": sum(1 for s in train_selected if s.bucket == "p1_base"),
            "p2_neg": sum(1 for s in train_selected if s.bucket == "p2_neg"),
        },
        "train_ge3_boxes": sum(
            1 for s in train_selected if s.candidate.num_boxes >= cfg.hard_box_threshold
        ),
        "val_ge3_boxes": sum(
            1 for s in val_selected if s.candidate.num_boxes >= cfg.hard_box_threshold
        ),
        "train_total_boxes": len(raw_train["annotations"]),
        "val_total_boxes": len(raw_val["annotations"]),
        "train_time_range_sec": [
            round(min(s.candidate.timestamp_sec for s in train_selected), 2),
            round(max(s.candidate.timestamp_sec for s in train_selected), 2),
        ]
        if train_selected
        else [],
        "val_time_range_sec": [
            round(min(s.candidate.timestamp_sec for s in val_selected), 2),
            round(max(s.candidate.timestamp_sec for s in val_selected), 2),
        ]
        if val_selected
        else [],
    }
    (ann_dir / "prep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> DatasetPrepConfig:
    """Parse CLI arguments into a DatasetPrepConfig."""
    parser = argparse.ArgumentParser(
        description="Extract stratified train/val frames and X-AnyLabeling pre-labels."
    )
    parser.add_argument("--video", type=Path, default=Path("input.mp4"), help="Source video path")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/dataset"), help="Output dataset root"
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data/tasks.db"),
        help="Optional SQLite DB with anomalies",
    )
    parser.add_argument("--split-boundary-sec", type=float, default=420.0)
    parser.add_argument("--embargo-half-sec", type=float, default=2.0)
    parser.add_argument("--val-total", type=int, default=60)
    parser.add_argument("--val-neg", type=int, default=6)
    parser.add_argument("--train-hard", type=int, default=70)
    parser.add_argument("--train-base", type=int, default=80)
    parser.add_argument("--train-neg", type=int, default=20)
    parser.add_argument("--min-gap-sec", type=float, default=1.2)
    parser.add_argument("--sample-step-frames", type=int, default=5)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing images/JSONs in output directory",
    )
    args = parser.parse_args(argv)
    return DatasetPrepConfig(
        video_path=args.video,
        output_dir=args.output_dir,
        db_path=args.db_path if args.db_path.exists() else None,
        split_boundary_sec=args.split_boundary_sec,
        embargo_half_sec=args.embargo_half_sec,
        val_total=args.val_total,
        val_neg_target=args.val_neg,
        train_hard_target=args.train_hard,
        train_base_target=args.train_base,
        train_neg_target=args.train_neg,
        min_gap_sec=args.min_gap_sec,
        sample_step_frames=args.sample_step_frames,
        force=args.force,
    )


def main(argv: Sequence[str] | None = None) -> None:
    cfg = parse_args(argv)
    print(f"[*] Scanning {cfg.video_path} (step={cfg.sample_step_frames} frames)...")
    candidates, fps, total_frames = scan_video_candidates(cfg)
    ge3_total = sum(1 for c in candidates if c.num_boxes >= cfg.hard_box_threshold)
    print(
        f"[+] Scanned {len(candidates)} candidate frames "
        f"(video: {total_frames} frames @ {fps:.2f} FPS, >=3 boxes in {ge3_total} candidates)"
    )

    train_selected, val_selected = select_stratified_frames(candidates, cfg)
    manifest = export_selected_frames(cfg, train_selected, val_selected)

    print("\n" + "=" * 68)
    print("DATASET PREPARATION SUMMARY (ADR-006 TEMPORAL SPLIT + X-ANYLABELING)")
    print("=" * 68)
    print(f"Output dir:          {cfg.output_dir}")
    print(f"Embargo window:      {manifest['embargo_range_sec']} sec (excluded)")
    print(
        f"VAL  frames:         {manifest['val_count']} "
        f"| time={manifest['val_time_range_sec']}s "
        f"| raw boxes={manifest['val_total_boxes']} "
        f"| >=3 boxes={manifest['val_ge3_boxes']}"
    )
    print(
        f"TRAIN frames:        {manifest['train_count']} "
        f"| time={manifest['train_time_range_sec']}s "
        f"| raw boxes={manifest['train_total_boxes']} "
        f"| >=3 boxes={manifest['train_ge3_boxes']}"
    )
    print(f"TRAIN buckets:       {manifest['train_buckets']}")
    print("=" * 68)


if __name__ == "__main__":
    main()
