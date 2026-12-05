"""Unit and integration tests for ONNX Runtime RTMDet inference and detector factory."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cv.detector import (
    MMDetectionDetector,
    ONNXBagDetector,
    create_detector,
    nms_boxes,
    preprocess_rtmdet_frame,
)

REAL_ONNX_PATH = Path("data/models/rtmdet_tiny_bag.onnx")


def test_preprocess_rtmdet_frame_preserves_aspect_and_pads() -> None:
    """640x360 frame should keep scale=1.0 and pad bottom region with value 114."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    tensor, scale_w, scale_h = preprocess_rtmdet_frame(frame, input_size=(640, 640))

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert scale_w == pytest.approx(1.0)
    assert scale_h == pytest.approx(1.0)

    # Top-left pixel was 0 -> (0 - 103.53) / 57.375
    assert tensor[0, 0, 0, 0] == pytest.approx(-103.53 / 57.375, abs=1e-4)
    # Bottom padded pixel (y=500) was 114 -> (114 - 103.53) / 57.375
    assert tensor[0, 0, 500, 10] == pytest.approx((114.0 - 103.53) / 57.375, abs=1e-4)


def _reference_preprocess(
    frame: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
    mean_bgr: np.ndarray | None = None,
    std_bgr: np.ndarray | None = None,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, float]:
    """Reference NumPy implementation matching MMDetection DetDataPreprocessor."""
    mean = np.array([103.53, 116.28, 123.675], dtype=np.float32) if mean_bgr is None else mean_bgr
    std = np.array([57.375, 57.12, 58.395], dtype=np.float32) if std_bgr is None else std_bgr
    target_h, target_w = input_size
    orig_h, orig_w = frame.shape[:2]
    scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    new_w = max(1, int(orig_w * scale + 0.5))
    new_h = max(1, int(orig_h * scale + 0.5))
    resized = (
        cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w != orig_w or new_h != orig_h)
        else frame
    )
    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    img = (canvas.astype(np.float32) - mean) / std
    nchw = np.ascontiguousarray(img.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)
    return nchw, new_w / float(orig_w), new_h / float(orig_h)


@pytest.mark.parametrize(
    "shape",
    [
        (360, 640, 3),  # 16:9 native width, bottom pad only
        (640, 360, 3),  # portrait, right pad only (strided dst slice)
        (1080, 1920, 3),  # downscale + bottom pad
        (640, 640, 3),  # exact match, no pad
        (200, 300, 3),  # upscale + pad
    ],
)
def test_preprocess_rtmdet_frame_bit_exact_against_reference(shape: tuple[int, int, int]) -> None:
    """Optimized OpenCV LUT preprocessing must be bit-for-bit identical to NumPy reference."""
    rng = np.random.default_rng(1234)
    frame = rng.integers(0, 256, size=shape, dtype=np.uint8)

    got, sw, sh = preprocess_rtmdet_frame(frame, input_size=(640, 640))
    ref, ref_sw, ref_sh = _reference_preprocess(frame, input_size=(640, 640))

    assert sw == ref_sw
    assert sh == ref_sh
    assert got.flags["C_CONTIGUOUS"]
    assert np.array_equal(got, ref)


def test_preprocess_rtmdet_frame_custom_stats_and_buffer_reuse() -> None:
    """Custom mean/std/pad_value and preallocated buffer reuse must stay bit-exact."""
    rng = np.random.default_rng(99)
    mean = np.array([100.0, 110.5, 120.25], dtype=np.float32)
    std = np.array([50.0, 55.25, 60.5], dtype=np.float32)
    pad_value = 96

    buf = np.empty((1, 3, 640, 640), dtype=np.float32)
    planes = [np.empty((360, 640), dtype=np.uint8) for _ in range(3)]

    frame1 = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    out1, _, _ = preprocess_rtmdet_frame(
        frame1,
        input_size=(640, 640),
        mean_bgr=mean,
        std_bgr=std,
        pad_value=pad_value,
        out=buf,
        fill_pad=True,
        split_planes=planes,
    )
    assert out1 is buf
    ref1, _, _ = _reference_preprocess(frame1, (640, 640), mean, std, pad_value)
    assert np.array_equal(out1, ref1)

    # Second frame of same shape skips pad refill and still stays bit-exact
    frame2 = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    out2, _, _ = preprocess_rtmdet_frame(
        frame2,
        input_size=(640, 640),
        mean_bgr=mean,
        std_bgr=std,
        pad_value=pad_value,
        out=buf,
        fill_pad=False,
        split_planes=planes,
    )
    assert out2 is buf
    ref2, _, _ = _reference_preprocess(frame2, (640, 640), mean, std, pad_value)
    assert np.array_equal(out2, ref2)

    # Resolution change with fill_pad=True refills newly exposed padding
    frame3 = rng.integers(0, 256, size=(640, 360, 3), dtype=np.uint8)
    out3, _, _ = preprocess_rtmdet_frame(
        frame3,
        input_size=(640, 640),
        mean_bgr=mean,
        std_bgr=std,
        pad_value=pad_value,
        out=buf,
        fill_pad=True,
    )
    ref3, _, _ = _reference_preprocess(frame3, (640, 640), mean, std, pad_value)
    assert np.array_equal(out3, ref3)


def test_nms_boxes_suppresses_overlapping_keeps_distinct() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],  # high score
            [14.0, 12.0, 112.0, 108.0],  # overlaps heavily with #0 -> suppress
            [300.0, 200.0, 400.0, 300.0],  # distinct -> keep
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.75, 0.88], dtype=np.float32)

    keep = nms_boxes(boxes, scores, iou_threshold=0.35)
    assert keep == [0, 2]


def test_onnx_postprocess_rescales_and_filters() -> None:
    detector = ONNXBagDetector(
        onnx_path="unused.onnx",
        confidence_threshold=0.40,
        nms_iou_threshold=0.35,
        device="cpu",
    )
    boxes = np.array(
        [
            [
                [100.0, 50.0, 300.0, 150.0],  # keep (scale 2.0 -> 50, 25, 150, 75)
                [105.0, 52.0, 298.0, 148.0],  # suppressed by NMS
                [400.0, 200.0, 500.0, 300.0],  # below confidence threshold
            ]
        ],
        dtype=np.float32,
    )
    scores = np.array([[[0.91], [0.65], [0.20]]], dtype=np.float32)

    dets = detector.postprocess(
        boxes=boxes,
        scores=scores,
        orig_shape=(360, 640),
        scale_w=2.0,
        scale_h=2.0,
    )
    assert len(dets) == 1
    assert dets[0].bbox == pytest.approx((50.0, 25.0, 150.0, 75.0))
    assert dets[0].confidence == pytest.approx(0.91, abs=1e-4)
    assert dets[0].class_name == "bag"


def test_create_detector_backend_selection(tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    fallback = create_detector(backend="auto", onnx_path=missing)
    assert isinstance(fallback, MMDetectionDetector)
    assert fallback.backend_name == "heuristic"

    with pytest.raises(FileNotFoundError):
        create_detector(backend="onnx", onnx_path=missing)

    if REAL_ONNX_PATH.exists():
        onnx_det = create_detector(backend="auto", onnx_path=REAL_ONNX_PATH, device="cpu")
        assert isinstance(onnx_det, ONNXBagDetector)
        assert onnx_det.backend_name == "onnxruntime"


def test_onnx_metadata_preserves_explicit_nms_iou_threshold() -> None:
    """Embedded ONNX metadata must not silently overwrite caller-specified nms_iou_threshold."""
    explicit = ONNXBagDetector(onnx_path="unused.onnx", nms_iou_threshold=0.25, device="cpu")
    explicit._apply_model_metadata({"nms_iou_threshold": "0.50"})
    assert explicit.nms_iou_threshold == pytest.approx(0.25)

    implicit = ONNXBagDetector(onnx_path="unused.onnx", device="cpu")
    implicit._apply_model_metadata({"nms_iou_threshold": "0.50"})
    assert implicit.nms_iou_threshold == pytest.approx(0.50)


@pytest.mark.skipif(not REAL_ONNX_PATH.exists(), reason="Exported ONNX model not present")
def test_real_onnx_model_runs_inference() -> None:
    """Verify the exported RTMDet-tiny ONNX graph loads and infers cleanly via ONNX Runtime."""
    detector = ONNXBagDetector(onnx_path=REAL_ONNX_PATH, confidence_threshold=0.40, device="cpu")
    detector.load_model()
    assert "CPUExecutionProvider" in detector.active_providers
    assert detector.input_size == (640, 640)

    sample_video = Path("input.mp4")
    if sample_video.exists():
        cap = cv2.VideoCapture(str(sample_video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
        ok, frame = cap.read()
        cap.release()
        assert ok
        batch = detector.detect(frame, frame_idx=100, timestamp=4.0)
        assert batch.frame_idx == 100
        assert all(0.0 <= d.confidence <= 1.0 for d in batch.detections)
    else:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        batch = detector.detect(blank, frame_idx=0, timestamp=0.0)
        assert batch.frame_idx == 0
