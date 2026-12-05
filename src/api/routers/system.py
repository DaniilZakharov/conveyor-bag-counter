"""FastAPI router for system health, hardware diagnostics, and ONNX performance benchmarks."""

import asyncio
import logging
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from config.settings import get_settings
from src.cv.export_onnx import detect_gpu_name, run_benchmark

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/system", tags=["System & Performance"])


def _probe_hardware() -> dict[str, Any]:
    """Collect optional PyTorch GPU and ONNX Runtime provider info without requiring torch."""
    cuda_available = False
    gpu_name: str | None = None
    gpu_count = 0
    onnx_providers: list[str] = []

    try:
        import onnxruntime as ort

        onnx_providers = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in onnx_providers:
            cuda_available = True
    except ImportError:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
    except ImportError:
        pass

    if gpu_name is None and cuda_available:
        gpu_name = detect_gpu_name()
        if gpu_name is not None:
            gpu_count = max(1, gpu_count)

    return {
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "onnx_providers": onnx_providers,
    }


@router.get(
    "/benchmark",
    summary="Run live inference speed benchmark (ONNX Runtime vs optional PyTorch)",
)
async def get_system_benchmark(iterations: int = 50) -> JSONResponse:
    """Execute on-demand model inference latency and throughput benchmark off the event loop."""
    settings = get_settings()
    clamped_iters = min(300, max(5, iterations))
    warmup_iters = min(15, max(2, clamped_iters // 5))
    try:
        report = await asyncio.to_thread(
            run_benchmark,
            iterations=clamped_iters,
            warmup_iterations=warmup_iters,
            onnx_model_path=settings.MODEL_ONNX_PATH,
            config_path=settings.MODEL_CONFIG_PATH,
            weights_path=settings.MODEL_WEIGHTS_PATH,
        )
        return JSONResponse(content=report)
    except Exception as e:
        logger.exception("Error running system benchmark: %s", e)
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "message": "Failed to execute benchmark"},
        )


@router.get(
    "/info",
    summary="Get system hardware, detector backend, and environment specs",
)
async def get_system_info() -> dict[str, Any]:
    """Retrieve compute backend, ONNX Runtime status, device type, and application metadata."""
    settings = get_settings()
    hw = _probe_hardware()
    onnx_exists = settings.MODEL_ONNX_PATH.exists()

    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.resolved_device,
        "detector_backend": settings.resolved_detector_backend,
        "onnx_model_ready": onnx_exists,
        "onnx_model_size_mb": (
            round(settings.MODEL_ONNX_PATH.stat().st_size / (1024 * 1024), 2)
            if onnx_exists
            else 0.0
        ),
        "onnx_providers": hw["onnx_providers"],
        "cuda_available": hw["cuda_available"],
        "gpu_name": hw["gpu_name"],
        "gpu_count": hw["gpu_count"],
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "default_line": {
            "start": [settings.LINE_START_X, settings.LINE_START_Y],
            "end": [settings.LINE_END_X, settings.LINE_END_Y],
        },
    }
