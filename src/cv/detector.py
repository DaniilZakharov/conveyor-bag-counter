"""Bag detectors: lightweight ONNX Runtime RTMDet, optional MMDetection PyTorch, and fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from src.cv.base import BaseDetector, Detection, DetectionBatch, Frame

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32]
UInt8Array = npt.NDArray[np.uint8]
NormLUTs = tuple[FloatArray, FloatArray, FloatArray]

_DEFAULT_MEAN_BGR: FloatArray = np.array([103.53, 116.28, 123.675], dtype=np.float32)
_DEFAULT_STD_BGR: FloatArray = np.array([57.375, 57.12, 58.395], dtype=np.float32)


def _build_norm_luts(mean_bgr: FloatArray, std_bgr: FloatArray) -> NormLUTs:
    """Precompute per-channel 256-entry float32 LUTs bit-exact with (uint8 - mean) / std."""
    vals = np.arange(256, dtype=np.float32)
    return (
        np.ascontiguousarray((vals - mean_bgr[0]) / std_bgr[0]).reshape(256, 1),
        np.ascontiguousarray((vals - mean_bgr[1]) / std_bgr[1]).reshape(256, 1),
        np.ascontiguousarray((vals - mean_bgr[2]) / std_bgr[2]).reshape(256, 1),
    )


_DEFAULT_NORM_LUTS: NormLUTs = _build_norm_luts(_DEFAULT_MEAN_BGR, _DEFAULT_STD_BGR)


def _compute_resize_dims(
    orig_h: int,
    orig_w: int,
    target_h: int,
    target_w: int,
) -> tuple[int, int, float, float]:
    """Compute aspect-ratio-preserving resize dimensions and scale factors."""
    scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    new_w = max(1, int(orig_w * scale + 0.5))
    new_h = max(1, int(orig_h * scale + 0.5))
    return new_h, new_w, new_w / float(orig_w), new_h / float(orig_h)


def suppress_nested_duplicates(
    detections: list[Detection],
    containment_threshold: float = 0.72,
) -> list[Detection]:
    """Remove lower-confidence boxes heavily contained inside another detection."""
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        cand_area = max(1.0, cand.area)
        is_duplicate = False
        for existing in kept:
            ix1 = max(cand.x1, existing.x1)
            iy1 = max(cand.y1, existing.y1)
            ix2 = min(cand.x2, existing.x2)
            iy2 = min(cand.y2, existing.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            min_area = min(cand_area, max(1.0, existing.area))
            if (inter / min_area) >= containment_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(cand)
    return kept


def nms_boxes(
    boxes: FloatArray,
    scores: FloatArray,
    iou_threshold: float = 0.35,
    max_detections: int = 100,
) -> list[int]:
    """Class-agnostic greedy Non-Maximum Suppression in pure NumPy."""
    if len(scores) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_detections:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return keep


def preprocess_rtmdet_frame(
    frame: Frame,
    input_size: tuple[int, int] = (640, 640),
    mean_bgr: FloatArray = _DEFAULT_MEAN_BGR,
    std_bgr: FloatArray = _DEFAULT_STD_BGR,
    pad_value: int = 114,
    *,
    out: FloatArray | None = None,
    luts: NormLUTs | None = None,
    fill_pad: bool = True,
    split_planes: list[UInt8Array] | None = None,
) -> tuple[FloatArray, float, float]:
    """Resize with aspect-ratio preservation + bottom-right pad + BGR normalization.

    Matches MMDetection 3.x ``Resize(keep_ratio=True)`` + ``Pad(pad_val=114)`` +
    ``DetDataPreprocessor(bgr_to_rgb=False)`` bit-for-bit using OpenCV channel split
    and float32 LUT lookup directly into an NCHW buffer.
    Returns ``(nchw_float32_tensor, scale_w, scale_h)``.
    """
    target_h, target_w = input_size
    orig_h, orig_w = frame.shape[:2]

    new_h, new_w, scale_w, scale_h = _compute_resize_dims(orig_h, orig_w, target_h, target_w)

    if new_w != orig_w or new_h != orig_h:
        resized: Any = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame

    if resized.dtype != np.uint8:
        resized = resized.astype(np.uint8, copy=False)

    if luts is not None:
        channel_luts = luts
    elif mean_bgr is _DEFAULT_MEAN_BGR and std_bgr is _DEFAULT_STD_BGR:
        channel_luts = _DEFAULT_NORM_LUTS
    else:
        channel_luts = _build_norm_luts(mean_bgr, std_bgr)

    if out is None:
        nchw: FloatArray = np.empty((1, 3, target_h, target_w), dtype=np.float32)
        need_pad = True
    else:
        if out.shape != (1, 3, target_h, target_w) or out.dtype != np.float32:
            raise ValueError(
                f"out buffer must have shape (1, 3, {target_h}, {target_w}) and dtype float32"
            )
        nchw = out
        need_pad = fill_pad

    if (
        split_planes is not None
        and len(split_planes) == 3
        and split_planes[0].shape == (new_h, new_w)
    ):
        cv2.split(resized, mv=split_planes)
        planes: Sequence[Any] = split_planes
    else:
        planes = cv2.split(resized)

    pad_idx = int(np.uint8(pad_value))
    for c in range(3):
        cv2.LUT(planes[c], channel_luts[c], dst=nchw[0, c, :new_h, :new_w])
        if need_pad:
            pad_norm = channel_luts[c][pad_idx, 0]
            if new_h < target_h:
                nchw[0, c, new_h:, :] = pad_norm
            if new_w < target_w:
                nchw[0, c, :new_h, new_w:] = pad_norm

    return nchw, scale_w, scale_h


class ONNXBagDetector(BaseDetector):
    """Lightweight production RTMDet-tiny detector backed by ONNX Runtime (no PyTorch/MMDet)."""

    def __init__(
        self,
        onnx_path: Path | str,
        confidence_threshold: float = 0.40,
        nms_iou_threshold: float | None = None,
        device: str = "auto",
        class_name: str = "bag",
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.confidence_threshold = confidence_threshold
        self._explicit_nms_iou = nms_iou_threshold is not None
        self.nms_iou_threshold = 0.35 if nms_iou_threshold is None else nms_iou_threshold
        self.device = device
        self.class_name = class_name
        self.input_size = input_size
        self.mean_bgr = _DEFAULT_MEAN_BGR.copy()
        self.std_bgr = _DEFAULT_STD_BGR.copy()
        self.pad_value = 114

        self.session: Any = None
        self._input_name: str = "input"
        self.active_providers: list[str] = []
        self._norm_luts: NormLUTs = _DEFAULT_NORM_LUTS
        self._input_buf: FloatArray | None = None
        self._split_planes: list[UInt8Array] | None = None
        self._last_padded_shape: tuple[int, int] | None = None

    @property
    def backend_name(self) -> str:
        return "onnxruntime"

    def _select_providers(self, available: list[str]) -> list[str]:
        if self.device != "cpu" and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _apply_model_metadata(self, meta: dict[str, str]) -> None:
        if "input_height" in meta and "input_width" in meta:
            self.input_size = (int(meta["input_height"]), int(meta["input_width"]))
        if "mean_bgr" in meta:
            self.mean_bgr = np.array(json.loads(meta["mean_bgr"]), dtype=np.float32)
        if "std_bgr" in meta:
            self.std_bgr = np.array(json.loads(meta["std_bgr"]), dtype=np.float32)
        if "pad_value" in meta:
            self.pad_value = int(meta["pad_value"])
        if "nms_iou_threshold" in meta and not self._explicit_nms_iou:
            self.nms_iou_threshold = float(meta["nms_iou_threshold"])
        self._norm_luts = _build_norm_luts(self.mean_bgr, self.std_bgr)
        self._input_buf = None
        self._split_planes = None
        self._last_padded_shape = None

    def load_model(self) -> None:
        """Load the exported RTMDet ONNX graph into an ONNX Runtime session and warm up."""
        if self.session is not None:
            return
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model file not found: {self.onnx_path}")

        import onnxruntime as ort

        providers = self._select_providers(ort.get_available_providers())
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        logger.info("Loading ONNX RTMDet model from %s (providers=%s)", self.onnx_path, providers)
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_providers = list(self.session.get_providers())
        input_info = self.session.get_inputs()[0]
        self._input_name = str(input_info.name)

        model_meta = self.session.get_modelmeta()
        custom_meta = getattr(model_meta, "custom_metadata_map", None) or {}
        if custom_meta:
            self._apply_model_metadata(custom_meta)
        elif (
            len(input_info.shape) == 4
            and isinstance(input_info.shape[2], int)
            and isinstance(input_info.shape[3], int)
        ):
            self.input_size = (input_info.shape[2], input_info.shape[3])

        # Warm-up pass
        dummy = np.zeros((1, 3, self.input_size[0], self.input_size[1]), dtype=np.float32)
        self.session.run(None, {self._input_name: dummy})
        logger.info(
            "ONNX RTMDet model ready (input=%dx%d, providers=%s)",
            self.input_size[1],
            self.input_size[0],
            self.active_providers,
        )

    def postprocess(
        self,
        boxes: FloatArray,
        scores: FloatArray,
        orig_shape: tuple[int, int],
        scale_w: float,
        scale_h: float,
    ) -> list[Detection]:
        """Filter, apply NMS, rescale to original frame coordinates, and suppress duplicates."""
        orig_h, orig_w = orig_shape
        boxes_2d = boxes[0] if boxes.ndim == 3 else boxes  # (N, 4)
        scores_2d = scores[0] if scores.ndim == 3 else scores  # (N, C)

        if scores_2d.ndim == 2:
            class_ids = np.argmax(scores_2d, axis=1)
            confidences = scores_2d[np.arange(scores_2d.shape[0]), class_ids]
        else:
            class_ids = np.zeros(scores_2d.shape[0], dtype=np.int64)
            confidences = scores_2d

        mask = confidences >= self.confidence_threshold
        if not np.any(mask):
            return []

        filt_boxes = boxes_2d[mask].copy()
        filt_scores = confidences[mask]
        filt_labels = class_ids[mask]

        # Keep top-1000 before NMS (matching RTMDet test_cfg.nms_pre)
        if len(filt_scores) > 1000:
            top_idx = np.argsort(filt_scores)[::-1][:1000]
            filt_boxes = filt_boxes[top_idx]
            filt_scores = filt_scores[top_idx]
            filt_labels = filt_labels[top_idx]

        keep = nms_boxes(filt_boxes, filt_scores, iou_threshold=self.nms_iou_threshold)
        detections: list[Detection] = []
        for idx in keep:
            x1 = float(np.clip(filt_boxes[idx, 0] / scale_w, 0.0, orig_w))
            y1 = float(np.clip(filt_boxes[idx, 1] / scale_h, 0.0, orig_h))
            x2 = float(np.clip(filt_boxes[idx, 2] / scale_w, 0.0, orig_w))
            y2 = float(np.clip(filt_boxes[idx, 3] / scale_h, 0.0, orig_h))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=float(filt_scores[idx]),
                    class_id=int(filt_labels[idx]),
                    class_name=self.class_name,
                )
            )
        return suppress_nested_duplicates(detections)

    def detect(self, frame: Frame, frame_idx: int, timestamp: float) -> DetectionBatch:
        """Run ONNX Runtime inference on a single BGR video frame."""
        if self.session is None:
            self.load_model()

        orig_h, orig_w = frame.shape[:2]
        orig_shape = (orig_h, orig_w)
        target_h, target_w = self.input_size

        if self._input_buf is None or self._input_buf.shape != (1, 3, target_h, target_w):
            self._input_buf = np.empty((1, 3, target_h, target_w), dtype=np.float32)
            self._last_padded_shape = None

        fill_pad = self._last_padded_shape != orig_shape
        if fill_pad or self._split_planes is None:
            new_h, new_w, _, _ = _compute_resize_dims(orig_h, orig_w, target_h, target_w)
            if self._split_planes is None or self._split_planes[0].shape != (new_h, new_w):
                self._split_planes = [np.empty((new_h, new_w), dtype=np.uint8) for _ in range(3)]

        tensor, scale_w, scale_h = preprocess_rtmdet_frame(
            frame=frame,
            input_size=self.input_size,
            mean_bgr=self.mean_bgr,
            std_bgr=self.std_bgr,
            pad_value=self.pad_value,
            out=self._input_buf,
            luts=self._norm_luts,
            fill_pad=fill_pad,
            split_planes=self._split_planes,
        )
        self._last_padded_shape = orig_shape
        outputs = self.session.run(None, {self._input_name: tensor})
        boxes, scores = outputs[0], outputs[1]
        detections = self.postprocess(
            boxes=boxes,
            scores=scores,
            orig_shape=orig_shape,
            scale_w=scale_w,
            scale_h=scale_h,
        )
        return DetectionBatch(frame_idx=frame_idx, timestamp_sec=timestamp, detections=detections)


class MMDetectionDetector(BaseDetector):
    """MMDetection PyTorch wrapper with CUDA acceleration and OpenCV heuristic fallback."""

    def __init__(
        self,
        config_path: Path | str | None = None,
        weights_path: Path | str | None = None,
        confidence_threshold: float = 0.40,
        device: str = "cuda",
        class_name: str = "bag",
        force_heuristic: bool = False,
    ) -> None:
        self.config_path = Path(config_path) if config_path else None
        self.weights_path = Path(weights_path) if weights_path else None
        self.confidence_threshold = confidence_threshold
        self.device = self._resolve_torch_device(device)
        self.class_name = class_name
        self.force_heuristic = force_heuristic

        self.model: Any = None
        self._is_mmdet_available: bool = False
        if not self.force_heuristic:
            self._check_mmdet_availability()

    @property
    def backend_name(self) -> str:
        return "mmdet" if self.model is not None and self._is_mmdet_available else "heuristic"

    @staticmethod
    def _resolve_torch_device(requested: str) -> str:
        if requested == "cpu":
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _check_mmdet_availability(self) -> None:
        """Check if openmmlab / mmdet is installed in current Python environment."""
        try:
            import mmdet  # noqa: F401
            from mmdet.apis import inference_detector, init_detector  # noqa: F401

            self._is_mmdet_available = True
        except (ImportError, ModuleNotFoundError):
            self._is_mmdet_available = False

    def load_model(self) -> None:
        """Load detector model weights to target device (CUDA/CPU) and perform warm-up."""
        if (
            not self.force_heuristic
            and self._is_mmdet_available
            and self.config_path
            and self.config_path.exists()
            and self.weights_path
            and self.weights_path.exists()
        ):
            from mmdet.apis import inference_detector, init_detector

            logger.info("Loading MMDetection model from %s on %s", self.weights_path, self.device)
            self.model = init_detector(
                str(self.config_path),
                str(self.weights_path),
                device=self.device,
            )
            dummy_img = np.zeros((360, 640, 3), dtype=np.uint8)
            inference_detector(self.model, dummy_img)
            logger.info("MMDetection model warmed up successfully on %s", self.device)
        else:
            logger.warning(
                "Running in OpenCV heuristic fallback mode on %s "
                "(MMDetection available=%s, force_heuristic=%s)",
                self.device,
                self._is_mmdet_available,
                self.force_heuristic,
            )

    def detect(self, frame: Frame, frame_idx: int, timestamp: float) -> DetectionBatch:
        """Execute object detection on a single video frame."""
        detections: list[Detection] = []

        if self.model is not None and self._is_mmdet_available:
            from mmdet.apis import inference_detector

            pred = inference_detector(self.model, frame).pred_instances
            bboxes, scores, labels = (
                t.cpu().numpy().tolist() for t in (pred.bboxes, pred.scores, pred.labels)
            )
            detections = [
                Detection(x1, y1, x2, y2, score, int(label), self.class_name)
                for (x1, y1, x2, y2), score, label in zip(bboxes, scores, labels, strict=False)
                if score >= self.confidence_threshold
            ]
            detections = self._suppress_nested_duplicates(detections)
        else:
            detections = self._detect_conveyor_bags_fast(frame)

        return DetectionBatch(frame_idx=frame_idx, timestamp_sec=timestamp, detections=detections)

    @staticmethod
    def _suppress_nested_duplicates(
        detections: list[Detection],
        containment_threshold: float = 0.72,
    ) -> list[Detection]:
        """Remove lower-confidence boxes heavily contained inside another detection."""
        return suppress_nested_duplicates(detections, containment_threshold=containment_threshold)

    def _detect_conveyor_bags_fast(self, frame: Frame) -> list[Detection]:
        """Adaptive conveyor belt bag detector with morphological segmentation and noise filtering."""
        h, w, _ = frame.shape

        belt_poly = np.array(
            [
                [260, 60],
                [380, 60],
                [290, 160],
                [250, 220],
                [175, 360],
                [30, 360],
            ],
            np.int32,
        )

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [belt_poly], (255,))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        s = hsv[:, :, 1]

        bag_mask = np.where((v > 120) & (s < 135) & (mask > 0), np.uint8(255), np.uint8(0))

        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        bag_clean = cv2.morphologyEx(bag_mask, cv2.MORPH_OPEN, kernel_open)
        bag_clean = cv2.morphologyEx(bag_clean, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(bag_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []

        def add(x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> None:
            detections.append(Detection(x1, y1, x2, y2, conf, 0, self.class_name))

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 300.0:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))

            if area > 45000.0 or bw > 250:
                continue

            if (bh >= 125 and y < 140 and y + bh > 200) or (
                area >= 13000.0 and bh >= 110 and aspect < 1.3
            ):
                h_half = bh // 2
                dets_to_add = [
                    (float(x + bw // 6), float(y), float(x + bw), float(y + h_half)),
                    (float(x), float(y + h_half), float(x + 5 * bw // 6), float(y + bh)),
                ]
                for x1, y1_d, x2, y2_d in dets_to_add:
                    if x2 - x1 >= 30 and y2_d - y1_d >= 25:
                        add(x1, y1_d, x2, y2_d)
            elif (
                5500.0 <= area <= 14000.0 and 75 <= bh <= 125 and 55 <= bw <= 140 and aspect < 1.05
            ):
                h_half = bh // 2
                dets_to_add = [
                    (float(x + bw // 4), float(y), float(x + bw), float(y + h_half)),
                    (float(x), float(y + h_half), float(x + bw), float(y + bh)),
                ]
                for box in dets_to_add:
                    add(*box)
            else:
                hull = cv2.convexHull(cnt)
                hull_area = max(1.0, float(cv2.contourArea(hull)))
                solidity = area / hull_area

                if aspect >= 0.40 and (solidity >= 0.35 or area > 1200.0) and area <= 14000.0:
                    conf = min(0.98, max(0.60, 0.60 + (area / 12000.0) * 0.35))
                    if conf >= self.confidence_threshold:
                        add(float(x), float(y), float(x + bw), float(y + bh), round(conf, 2))

        detections.sort(key=lambda d: d.y1)
        return detections


def _is_onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


def _is_mmdet_available() -> bool:
    try:
        import mmdet  # noqa: F401

        return True
    except ImportError:
        return False


def create_detector(
    backend: str = "auto",
    onnx_path: Path | str | None = None,
    config_path: Path | str | None = None,
    weights_path: Path | str | None = None,
    confidence_threshold: float = 0.40,
    nms_iou_threshold: float | None = None,
    device: str = "auto",
) -> BaseDetector:
    """Instantiate the best available bag detector according to ``backend`` policy.

    Priority in ``auto`` mode:
      1. ``ONNXBagDetector`` when ONNX Runtime is installed and ``onnx_path`` exists.
      2. ``MMDetectionDetector`` when MMDetection + weights exist.
      3. OpenCV heuristic fallback (with explicit warning).
    """
    onnx_file = Path(onnx_path) if onnx_path else None
    cfg_file = Path(config_path) if config_path else None
    ckpt_file = Path(weights_path) if weights_path else None

    if backend == "heuristic":
        return MMDetectionDetector(
            confidence_threshold=confidence_threshold,
            device="cpu",
            force_heuristic=True,
        )

    if backend == "onnx":
        if onnx_file is None or not onnx_file.exists():
            raise FileNotFoundError(f"Requested ONNX backend, but model not found: {onnx_file}")
        if not _is_onnxruntime_available():
            raise RuntimeError("Requested ONNX backend, but 'onnxruntime' is not installed.")
        return ONNXBagDetector(
            onnx_path=onnx_file,
            confidence_threshold=confidence_threshold,
            nms_iou_threshold=nms_iou_threshold,
            device=device,
        )

    if backend == "mmdet":
        return MMDetectionDetector(
            config_path=cfg_file,
            weights_path=ckpt_file,
            confidence_threshold=confidence_threshold,
            device=device,
        )

    # auto mode: prefer lightweight ONNX Runtime over heavy MMDetection PyTorch
    if onnx_file is not None and onnx_file.exists() and _is_onnxruntime_available():
        logger.info("Selected ONNXBagDetector (%s)", onnx_file)
        return ONNXBagDetector(
            onnx_path=onnx_file,
            confidence_threshold=confidence_threshold,
            nms_iou_threshold=nms_iou_threshold,
            device=device,
        )

    if (
        _is_mmdet_available()
        and cfg_file is not None
        and cfg_file.exists()
        and ckpt_file is not None
        and ckpt_file.exists()
    ):
        logger.info("Selected MMDetectionDetector (%s)", ckpt_file)
        return MMDetectionDetector(
            config_path=cfg_file,
            weights_path=ckpt_file,
            confidence_threshold=confidence_threshold,
            device=device,
        )

    logger.warning(
        "Neither ONNX model (%s) nor MMDetection runtime is available; falling back to heuristic detector.",
        onnx_file,
    )
    return MMDetectionDetector(
        confidence_threshold=confidence_threshold,
        device="cpu",
        force_heuristic=True,
    )
