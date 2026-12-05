"""Unit tests for dataset preparation, X-AnyLabeling export, and ADR-006 temporal split guards."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from scripts.export_and_validate_coco import (
    ValidationConfig,
    parse_frame_metadata,
    run_export_and_validation,
)
from scripts.prepare_dataset import (
    DatasetPrepConfig,
    FrameCandidate,
    build_xanylabeling_payload,
    compute_hard_score,
    select_stratified_frames,
)
from src.cv.base import Detection


def _det(x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> Detection:
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, class_id=0, class_name="bag")


def _write_dummy_jpeg(path: Path, size: tuple[int, int] = (640, 360)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(20, 20, 20)).save(path, format="JPEG")


def test_select_stratified_frames_enforces_adr006_embargo_and_hard_priority() -> None:
    cfg = DatasetPrepConfig(
        split_boundary_sec=420.0,
        embargo_half_sec=2.0,
        val_total=8,
        val_neg_target=2,
        train_hard_target=4,
        train_base_target=6,
        train_neg_target=2,
        min_gap_sec=1.2,
    )

    candidates: list[FrameCandidate] = []
    fps = 25.0
    for sec in range(0, 600, 2):
        frame_idx = int(sec * fps)
        if sec in {50, 120, 200, 310}:
            dets = (_det(100, 100, 180, 170), _det(140, 160, 220, 230), _det(80, 240, 160, 310))
        elif sec % 20 == 0:
            dets = ()
        else:
            dets = (_det(120, 140, 200, 220),)

        hard_score = (
            compute_hard_score(
                dets,
                roi_motion=5.0,
                is_db_anomaly=False,
                hard_box_threshold=3,
                motion_diff_threshold=1.8,
            )
            if sec <= 418
            else 0.0
        )
        candidates.append(
            FrameCandidate(
                frame_idx=frame_idx,
                timestamp_sec=float(sec),
                width=640,
                height=360,
                detections=dets,
                roi_motion=5.0,
                is_db_anomaly=False,
                hard_score=hard_score,
            )
        )

    train_sel, val_sel = select_stratified_frames(candidates, cfg)

    assert len(train_sel) == 12
    assert len(val_sel) == 8

    # Strict temporal split + 418..422s embargo
    assert all(s.candidate.timestamp_sec <= 418.0 for s in train_sel)
    assert all(s.candidate.timestamp_sec >= 422.0 for s in val_sel)
    assert max(s.candidate.frame_idx for s in train_sel) < min(
        s.candidate.frame_idx for s in val_sel
    )

    # All 4 frames with >= 3 boxes must land in p0_hard
    hard_timestamps = {s.candidate.timestamp_sec for s in train_sel if s.bucket == "p0_hard"}
    assert {50.0, 120.0, 200.0, 310.0}.issubset(hard_timestamps)

    # Filename encodes exact frame_idx & timestamp parseable by validator
    for item in [*train_sel, *val_sel]:
        parsed_idx, parsed_ts = parse_frame_metadata(Path(item.image_filename))
        assert parsed_idx == item.candidate.frame_idx
        assert abs(parsed_ts - item.candidate.timestamp_sec) < 0.02


def test_export_and_validate_coco_roundtrip_handles_2pt_and_4pt_shapes(tmp_path: Path) -> None:
    train_dir = tmp_path / "images" / "train"
    val_dir = tmp_path / "images" / "val"

    train_img = train_dir / "p0_hard_f01000_t040.00s.jpg"
    val_img = val_dir / "val_f11000_t440.00s.jpg"
    _write_dummy_jpeg(train_img)
    _write_dummy_jpeg(val_img)

    # Reversed 2-point rectangle + 4-point rectangle (both produced by X-AnyLabeling)
    train_json = {
        "version": "2.4.4",
        "flags": {},
        "shapes": [
            {"label": "bag", "points": [[200.0, 180.0], [100.0, 90.0]], "shape_type": "rectangle"},
            {
                "label": "bag",
                "points": [[220.0, 100.0], [300.0, 100.0], [300.0, 190.0], [220.0, 190.0]],
                "shape_type": "rectangle",
            },
        ],
        "imagePath": train_img.name,
        "imageData": None,
        "imageHeight": 360,
        "imageWidth": 640,
    }
    train_img.with_suffix(".json").write_text(json.dumps(train_json), encoding="utf-8")

    # Empty frame (hard negative) in val
    val_json = build_xanylabeling_payload(
        select_stratified_frames(
            [
                FrameCandidate(
                    frame_idx=11000,
                    timestamp_sec=440.0,
                    width=640,
                    height=360,
                    detections=(),
                    roi_motion=0.0,
                    is_db_anomaly=False,
                    hard_score=0.0,
                )
            ],
            DatasetPrepConfig(val_total=1, val_neg_target=1),
        )[1][0]
    )
    val_img.with_suffix(".json").write_text(json.dumps(val_json), encoding="utf-8")

    rc = run_export_and_validation(ValidationConfig(dataset_dir=tmp_path))
    assert rc == 0

    train_coco = json.loads(
        (tmp_path / "annotations" / "train_clean.json").read_text(encoding="utf-8")
    )
    val_coco = json.loads((tmp_path / "annotations" / "val_clean.json").read_text(encoding="utf-8"))
    assert len(train_coco["annotations"]) == 2
    assert train_coco["annotations"][0]["bbox"] == [100.0, 90.0, 100.0, 90.0]
    assert train_coco["annotations"][1]["bbox"] == [220.0, 100.0, 80.0, 90.0]
    assert len(val_coco["images"]) == 1
    assert len(val_coco["annotations"]) == 0


def test_validator_rejects_temporal_leakage_and_bad_labels(tmp_path: Path) -> None:
    train_dir = tmp_path / "images" / "train"
    val_dir = tmp_path / "images" / "val"

    # Train frame inside forbidden embargo (419.0s > 418.0s)
    leaked_train = train_dir / "p1_base_f10475_t419.00s.jpg"
    valid_val = val_dir / "val_f11000_t440.00s.jpg"
    _write_dummy_jpeg(leaked_train)
    _write_dummy_jpeg(valid_val)

    leaked_train.with_suffix(".json").write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "Bag",
                        "points": [[10.0, 10.0], [50.0, 50.0]],
                        "shape_type": "rectangle",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    valid_val.with_suffix(".json").write_text(json.dumps({"shapes": []}), encoding="utf-8")

    rc = run_export_and_validation(ValidationConfig(dataset_dir=tmp_path, check_only=True))
    assert rc == 1
