"""FastAPI router for system health, hardware diagnostics, and ONNX performance benchmarks."""

import logging
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from config.settings import get_settings
from src.cv.export_onnx import run_benchmark

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/system", tags=["System & Performance"])


@router.get(
    "/benchmark",
    summary="Run live inference speed benchmark (PyTorch vs ONNX)",
)
async def get_system_benchmark(iterations: int = 100) -> JSONResponse:
    """Execute on-demand model inference latency and throughput benchmark."""
    try:
        report = run_benchmark(iterations=min(500, max(20, iterations)))
        return JSONResponse(content=report)
    except Exception as e:
        logger.exception("Error running system benchmark: %s", e)
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "message": "Failed to execute benchmark"},
        )


@router.get(
    "/info",
    summary="Get system hardware and environment specs",
)
async def get_system_info() -> dict[str, Any]:
    """Retrieve compute backend, device type, and application metadata."""
    settings = get_settings()
    import torch

    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "device": settings.resolved_device,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "default_line": {
            "start": [settings.LINE_START_X, settings.LINE_START_Y],
            "end": [settings.LINE_END_X, settings.LINE_END_Y],
        },
    }
