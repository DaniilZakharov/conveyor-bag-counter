"""MMDetection RTMDet-tiny ONNX exporter, parity verifier, and inference benchmark."""

from __future__ import annotations

import json
import logging
import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_gpu_name() -> str | None:
    """Detect NVIDIA GPU name via PyTorch (if installed) or nvidia-smi CLI."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except ImportError:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                first_line = proc.stdout.strip().splitlines()
                if first_line and first_line[0].strip():
                    return first_line[0].strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


DEFAULT_CONFIG_PATH = Path("config/rtmdet_tiny_bag_config.py")
DEFAULT_WEIGHTS_PATH = Path("data/models/rtmdet_tiny_bag.pth")
DEFAULT_ONNX_PATH = Path("data/models/rtmdet_tiny_bag.onnx")
DEFAULT_INPUT_SHAPE: tuple[int, int, int, int] = (1, 3, 640, 640)
DEFAULT_MEAN: tuple[float, float, float] = (103.53, 116.28, 123.675)
DEFAULT_STD: tuple[float, float, float] = (57.375, 57.12, 58.395)


def _measure_latency(
    step: Callable[[], object],
    iterations: int,
    warmup: int,
    sync_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    for _ in range(warmup):
        step()
        if sync_fn is not None:
            sync_fn()

    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        step()
        if sync_fn is not None:
            sync_fn()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "fps": round(1000.0 / max(1e-4, mean_ms), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _build_rtmdet_onnx_wrapper(
    mmdet_model: Any,
    input_height: int,
    input_width: int,
) -> Any:
    """Wrap an MMDetection 3.x RTMDet model for clean ONNX export without mmdeploy.

    The wrapper runs ``extract_feat -> bbox_head`` and decodes multi-scale
    distance predictions using precomputed anchor grid points into two dense
    tensors:
      - ``boxes``: ``(B, N, 4)`` in ``(x1, y1, x2, y2)`` pixel coords of the input tensor
      - ``scores``: ``(B, N, num_classes)`` sigmoid probabilities
    """
    import torch
    import torch.nn as nn

    featmap_sizes: list[tuple[int, int]] = []
    for stride in mmdet_model.bbox_head.prior_generator.strides:
        stride_w = int(stride[0]) if isinstance(stride, (tuple, list)) else int(stride)
        stride_h = int(stride[1]) if isinstance(stride, (tuple, list)) else int(stride)
        featmap_sizes.append((input_height // stride_h, input_width // stride_w))

    mlvl_priors = mmdet_model.bbox_head.prior_generator.grid_priors(
        featmap_sizes,
        dtype=torch.float32,
        device=next(mmdet_model.parameters()).device,
        with_stride=False,
    )
    priors_xy = torch.cat(mlvl_priors, dim=0)  # (N, 2) as (x, y)

    class RTMDetONNXWrapper(nn.Module):  # type: ignore[misc]
        def __init__(self, detector: Any, priors: torch.Tensor) -> None:
            super().__init__()
            self.detector = detector
            self.input_h = float(input_height)
            self.input_w = float(input_width)
            self.num_classes = int(detector.bbox_head.cls_out_channels)
            self.register_buffer("priors_xy", priors.unsqueeze(0))  # (1, N, 2)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            feats = self.detector.extract_feat(x)
            cls_scores, bbox_preds = self.detector.bbox_head(feats)

            batch_size = x.shape[0]
            flat_scores = [
                s.sigmoid().permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes)
                for s in cls_scores
            ]
            flat_dists = [b.permute(0, 2, 3, 1).reshape(batch_size, -1, 4) for b in bbox_preds]

            scores = torch.cat(flat_scores, dim=1)  # (B, N, C)
            dists = torch.cat(flat_dists, dim=1)  # (B, N, 4) -> (l, t, r, b)

            px = self.priors_xy[..., 0]
            py = self.priors_xy[..., 1]
            x1 = torch.clamp(px - dists[..., 0], min=0.0, max=self.input_w)
            y1 = torch.clamp(py - dists[..., 1], min=0.0, max=self.input_h)
            x2 = torch.clamp(px + dists[..., 2], min=0.0, max=self.input_w)
            y2 = torch.clamp(py + dists[..., 3], min=0.0, max=self.input_h)
            boxes = torch.stack((x1, y1, x2, y2), dim=-1)  # (B, N, 4)
            return boxes, scores

    wrapper = RTMDetONNXWrapper(mmdet_model, priors_xy)
    wrapper.eval()
    return wrapper


def export_to_onnx(
    output_path: Path | str = DEFAULT_ONNX_PATH,
    input_shape: tuple[int, int, int, int] = DEFAULT_INPUT_SHAPE,
    device: str = "cpu",
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    opset_version: int = 17,
) -> Path:
    """Export the trained MMDetection RTMDet-tiny model to a validated ONNX graph."""
    try:
        import onnx
        import torch
        from mmdet.apis import init_detector
    except ImportError as exc:
        raise RuntimeError(
            "ONNX export requires 'torch', 'mmdet', and 'onnx' installed "
            "(run via the training environment, e.g. .venv-mmdet)."
        ) from exc

    cfg_file = Path(config_path)
    ckpt_file = Path(weights_path)
    out_file = Path(output_path)

    if not cfg_file.exists():
        raise FileNotFoundError(f"MMDetection config not found: {cfg_file}")
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {ckpt_file}")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    target_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    logger.info(
        "Loading trained RTMDet model (%s, %s) on %s",
        cfg_file,
        ckpt_file,
        target_device,
    )
    mmdet_model = init_detector(str(cfg_file), str(ckpt_file), device=target_device)
    mmdet_model.eval()

    _, _, input_h, input_w = input_shape
    wrapper = _build_rtmdet_onnx_wrapper(mmdet_model, input_h, input_w).to(target_device)
    dummy_input = torch.randn(*input_shape, dtype=torch.float32, device=target_device)

    logger.info("Exporting RTMDet-tiny to ONNX: %s (opset=%d)", out_file, opset_version)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input,),
            str(out_file),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["boxes", "scores"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "boxes": {0: "batch_size"},
                "scores": {0: "batch_size"},
            },
        )

    # Validate ONNX graph and embed preprocessing/postprocessing metadata
    onnx_model = onnx.load(str(out_file))
    onnx.checker.check_model(onnx_model)

    dp = mmdet_model.data_preprocessor
    mean = (
        [float(v) for v in dp.mean.reshape(-1).tolist()]
        if hasattr(dp, "mean")
        else list(DEFAULT_MEAN)
    )
    std = (
        [float(v) for v in dp.std.reshape(-1).tolist()] if hasattr(dp, "std") else list(DEFAULT_STD)
    )
    test_cfg = getattr(mmdet_model.bbox_head, "test_cfg", {}) or {}
    nms_cfg = test_cfg.get("nms", {}) if isinstance(test_cfg, dict) else {}
    nms_iou = float(nms_cfg.get("iou_threshold", 0.35))
    classes = list(mmdet_model.dataset_meta.get("classes", ("bag",)))

    metadata = {
        "model_name": "rtmdet_tiny_bag",
        "source_checkpoint": ckpt_file.name,
        "input_height": str(input_h),
        "input_width": str(input_w),
        "mean_bgr": json.dumps(mean),
        "std_bgr": json.dumps(std),
        "pad_value": "114",
        "nms_iou_threshold": str(nms_iou),
        "classes": json.dumps(classes),
    }
    for key, val in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = val

    onnx.save(onnx_model, str(out_file))
    size_mb = out_file.stat().st_size / (1024 * 1024)
    logger.info("Validated ONNX model saved to %s (%.2f MB)", out_file, size_mb)
    return out_file


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def verify_onnx_parity(
    onnx_path: Path | str = DEFAULT_ONNX_PATH,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    video_path: Path | str | None = Path("input.mp4"),
    sample_frames: int = 8,
    confidence_threshold: float = 0.40,
    input_shape: tuple[int, int, int, int] = DEFAULT_INPUT_SHAPE,
) -> dict[str, Any]:
    """Verify numerical and detection parity between PyTorch MMDetection and ONNX Runtime."""
    import onnxruntime as ort
    import torch
    from mmdet.apis import inference_detector, init_detector

    from src.cv.detector import ONNXBagDetector

    mmdet_model = init_detector(str(config_path), str(weights_path), device="cpu")
    mmdet_model.eval()
    _, _, input_h, input_w = input_shape
    wrapper = _build_rtmdet_onnx_wrapper(mmdet_model, input_h, input_w)

    rng = np.random.default_rng(42)
    dummy_np = rng.standard_normal(input_shape).astype(np.float32)
    with torch.no_grad():
        pt_boxes, pt_scores = wrapper(torch.from_numpy(dummy_np))
    pt_boxes_np = pt_boxes.cpu().numpy()
    pt_scores_np = pt_scores.cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_boxes_np, ort_scores_np = session.run(None, {"input": dummy_np})

    boxes_max_diff = float(np.max(np.abs(pt_boxes_np - ort_boxes_np)))
    scores_max_diff = float(np.max(np.abs(pt_scores_np - ort_scores_np)))

    report: dict[str, Any] = {
        "tensor_boxes_max_abs_diff": round(boxes_max_diff, 6),
        "tensor_scores_max_abs_diff": round(scores_max_diff, 6),
        "tensor_parity_ok": boxes_max_diff < 1e-2 and scores_max_diff < 1e-4,
        "frames_checked": 0,
        "mmdet_total_detections": 0,
        "onnx_total_detections": 0,
        "mean_matched_iou": 1.0,
        "max_score_diff": 0.0,
        "detection_parity_ok": True,
    }

    if video_path is not None and Path(video_path).exists():
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = (
            np.linspace(0, max(0, total_frames - 1), num=min(sample_frames, max(1, total_frames)))
            .astype(int)
            .tolist()
        )
        onnx_det = ONNXBagDetector(
            onnx_path=onnx_path,
            confidence_threshold=confidence_threshold,
            nms_iou_threshold=0.35,
            device="cpu",
        )
        onnx_det.load_model()

        matched_ious: list[float] = []
        score_diffs: list[float] = []
        mmdet_count = 0
        onnx_count = 0
        checked = 0

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            checked += 1

            pred = inference_detector(mmdet_model, frame).pred_instances
            pt_dets: list[tuple[tuple[float, float, float, float], float]] = [
                ((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(s))
                for b, s in zip(
                    pred.bboxes.cpu().numpy().tolist(),
                    pred.scores.cpu().numpy().tolist(),
                    strict=False,
                )
                if float(s) >= confidence_threshold
            ]
            ort_batch = onnx_det.detect(frame, idx, 0.0)
            ort_dets = [(d.bbox, d.confidence) for d in ort_batch.detections]

            mmdet_count += len(pt_dets)
            onnx_count += len(ort_dets)

            for pt_box, pt_score in pt_dets:
                if not ort_dets:
                    matched_ious.append(0.0)
                    continue
                best_iou, best_score = max(
                    ((_bbox_iou(pt_box, ob), os) for ob, os in ort_dets),
                    key=lambda item: item[0],
                )
                matched_ious.append(best_iou)
                score_diffs.append(abs(pt_score - best_score))

        cap.release()
        mean_iou = float(np.mean(matched_ious)) if matched_ious else 1.0
        max_sdiff = float(np.max(score_diffs)) if score_diffs else 0.0
        report.update(
            {
                "frames_checked": checked,
                "mmdet_total_detections": mmdet_count,
                "onnx_total_detections": onnx_count,
                "mean_matched_iou": round(mean_iou, 5),
                "max_score_diff": round(max_sdiff, 5),
                "detection_parity_ok": (
                    mmdet_count == onnx_count and mean_iou >= 0.99 and max_sdiff < 1e-3
                ),
            }
        )

    return report


def run_benchmark(
    iterations: int = 100,
    warmup_iterations: int = 20,
    input_shape: tuple[int, int, int, int] = DEFAULT_INPUT_SHAPE,
    onnx_model_path: Path | str | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
) -> dict[str, Any]:
    """Benchmark ONNX Runtime (and optionally PyTorch MMDetection) on RTMDet-tiny."""
    onnx_path = Path(onnx_model_path) if onnx_model_path else DEFAULT_ONNX_PATH

    # 1. ONNX Runtime Benchmark (primary production runtime)
    onnx_results: dict[str, Any] = {
        "available": False,
        "providers": [],
        "mean_ms": 0.0,
        "fps": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
    }
    ort_device = "cpu"
    ort_version = "not installed"
    try:
        if onnx_path.suffix != ".onnx" or not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not available at {onnx_path}")
        import onnxruntime as ort

        ort_version = ort.__version__
        avail_providers = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in avail_providers
            else ["CPUExecutionProvider"]
        )
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        active_providers = session.get_providers()
        if "CUDAExecutionProvider" in active_providers:
            ort_device = "cuda"

        input_meta = session.get_inputs()[0]
        # Respect static spatial dims baked into the ONNX graph if specified
        h = input_meta.shape[2] if isinstance(input_meta.shape[2], int) else input_shape[2]
        w = input_meta.shape[3] if isinstance(input_meta.shape[3], int) else input_shape[3]
        bench_shape = (input_shape[0], 3, h, w)
        dummy_numpy = np.random.randn(*bench_shape).astype(np.float32)

        ort_stats = _measure_latency(
            lambda: session.run(None, {input_meta.name: dummy_numpy}),
            iterations,
            warmup_iterations,
        )
        onnx_results = {
            "available": True,
            "providers": active_providers,
            "model_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            **ort_stats,
        }
    except Exception as e:
        logger.warning("ONNX Runtime benchmark unavailable: %s", e)
        onnx_results["error"] = str(e)

    # 2. Optional PyTorch MMDetection Benchmark (only when torch + mmdet + checkpoint exist)
    pytorch_results: dict[str, Any] = {
        "available": False,
        "device": "N/A",
        "mean_ms": 0.0,
        "fps": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
    }
    torch_version = "not installed"
    gpu_name = detect_gpu_name() or "N/A"
    device_name = ort_device

    try:
        import torch

        torch_version = torch.__version__
        use_cuda = torch.cuda.is_available()
        device_name = "cuda" if use_cuda else ort_device
        if use_cuda:
            gpu_name = torch.cuda.get_device_name(0)

        cfg_file = Path(config_path)
        ckpt_file = Path(weights_path)
        if not cfg_file.exists() or not ckpt_file.exists():
            pytorch_results["reason"] = "MMDetection config or checkpoint not found"
        else:
            from mmdet.apis import init_detector

            # Keep PyTorch on the same device class as ONNX Runtime for apples-to-apples comparison
            pt_use_cuda = use_cuda and (ort_device == "cuda" or not onnx_results["available"])
            pt_device = "cuda" if pt_use_cuda else "cpu"
            mmdet_model = init_detector(str(cfg_file), str(ckpt_file), device=pt_device)
            mmdet_model.eval()
            wrapper = _build_rtmdet_onnx_wrapper(mmdet_model, input_shape[2], input_shape[3]).to(
                pt_device
            )
            dummy_torch = torch.randn(*input_shape, dtype=torch.float32, device=pt_device)
            sync_fn = torch.cuda.synchronize if pt_use_cuda else None
            with torch.no_grad():
                py_stats = _measure_latency(
                    lambda: wrapper(dummy_torch),
                    iterations,
                    warmup_iterations,
                    sync_fn=sync_fn,
                )
            pytorch_results = {"available": True, "device": pt_device, **py_stats}
    except ImportError:
        pytorch_results["reason"] = "PyTorch/MMDetection not installed (ONNX-only runtime)"
    except Exception as e:
        logger.warning("PyTorch benchmark unavailable: %s", e)
        pytorch_results["reason"] = str(e)

    speedup = (
        f"{onnx_results['fps'] / max(1.0, pytorch_results['fps']):.2f}x"
        if onnx_results["available"] and pytorch_results["available"]
        else "N/A"
    )
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "rtmdet_tiny_bag",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "device": device_name,
            "gpu_name": gpu_name,
            "torch_version": torch_version,
            "onnxruntime_version": ort_version,
        },
        "input_resolution": f"{input_shape[3]}x{input_shape[2]} (Batch: {input_shape[0]})",
        "iterations": iterations,
        "pytorch": pytorch_results,
        "onnxruntime": onnx_results,
        "speedup_factor": speedup,
    }
