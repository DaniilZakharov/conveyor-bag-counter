# Architecture Decision Records (ADR)

This document records the key technical and architectural decisions made in the development of the **Conveyor Bag Counter** system.

---

## ADR-001: Model Selection & Bootstrap Strategy (RTMDet vs Zero-Shot / Faster R-CNN)

### Status: Accepted

### Context
The task requires counting bags on an industrial conveyor belt. Standard object detection datasets (e.g. COCO) do not contain a dedicated `bag` class (only `backpack` and `suitcase`, which perform poorly on bulk industrial sacks).

### Decision
1. Used a **bootstrap pseudo-labeling pipeline**: Keyframes were extracted and labeled using zero-shot open-vocabulary prompts (`"white bag on conveyor belt"`), followed by boundary verification.
2. Selected **RTMDet-tiny/s** (MMDetection 3.x architecture) over standard Faster R-CNN and heavy transformer models.
3. RTMDet provides real-time inference speed (>60 FPS on RTX 4070 Ti, >25 FPS on CPU) with an anchor-free design that excels at overlapping rectangular industrial objects.

### Consequences
- High precision and recall on the target conveyor video.
- Fast inference with minimal VRAM and CPU footprint.
- Transparent bootstrap process documented in README.

---

## ADR-002: Object Tracking & Line-Crossing Count Algorithm

### Status: Accepted

### Context
Conveyor bag counting requires maintaining persistent object IDs between frames to prevent duplicate counts when bags pause, deform, or slightly oscillate across the virtual line.

### Decision
1. Implemented **ByteTrack** association: Detections are split into high-confidence ($>0.45$) and low-confidence ($0.15\dots 0.45$) tiers. Low-confidence detections are associated with existing tracks rather than discarded, maintaining track continuity during partial occlusion.
2. Implemented **LineZoneCounter with 3-Layer Anti-Jitter Protection**:
   - **Track Age Filter**: Minimum observation period ($N \ge 3$ frames) before a track is eligible for counting.
   - **Normal Vector Cross Product**: Requires a directed sign change across the line segment.
   - **Count Cooldown Lock**: Strict single-count registration per unique track ID.

### Consequences
- Zero duplicate counts on stationary/vibrating objects.
- Resilient to temporary detection drops.

---

## ADR-003: Video Encoding Pipeline (FFmpeg Subprocess Pipe vs OpenCV VideoWriter)

### Status: Accepted

### Context
`cv2.VideoWriter` with default fourcc codecs (`mp4v`, `avc1`) often fails or produces MPEG-4 Part 2 containers that are unsupported by modern web browsers (Chrome, Firefox, Safari), resulting in black screens in the Web UI player.

### Decision
1. Stream raw annotated BGR frames directly to an **FFmpeg subprocess pipe**:
   ```bash
   ffmpeg -y -f rawvideo -vcodec rawvideo -s WxH -pix_fmt bgr24 -r FPS -i - -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p -movflags +faststart output.mp4
   ```
2. The `-pix_fmt yuv420p` parameter ensures 100% universal browser playback.
3. The `-movflags +faststart` flag places the moov atom at the front of the file for instant streaming before complete download.
4. Maintained graceful fallback to OpenCV `VideoWriter` if FFmpeg binary is absent.

### Consequences
- Instant video playback in the Web UI player without transcoding delays.

---

## ADR-004: Background Worker & Storage (Multiprocessing + SQLite vs Redis + Celery)

### Status: Accepted

### Context
Video processing must not block HTTP request cycles. Requirements mandate state persistence across container restarts while keeping the deployment simple (`docker compose up --build`).

### Decision
1. Adopted a dedicated **`multiprocessing.Process` worker** with an IPC task queue inside the service container, rather than introducing external Redis and Celery brokers.
2. State is persisted in **SQLite (`aiosqlite`)**, recording full task progress, frame metrics, and anomaly events.
3. Integrated a **Startup Watchdog** that recovers orphaned `PROCESSING` tasks upon service restart.

### Consequences
- Single-command deployment (`docker compose up`) without multi-container orchestration overhead.
- Total state persistence surviving container restarts.
- Note: Production horizontal scaling across multiple GPU servers would migrate to Redis + Celery/ARQ as outlined in the Production Roadmap.

---

## ADR-005: Strategy Pattern & Warm-up Baseline for Anomaly Monitoring

### Status: Accepted

### Context
Conveyor monitoring requires detecting multiple anomaly types (jams, overlap/double bags, reverse motion, size defect, camera freeze, confidence dips). Hardcoding thresholds leads to false positives on initial frames before statistics stabilize.

### Decision
1. Implemented the **Strategy Pattern**: `BaseAnomalyDetector` with pluggable implementations (`ConveyorJamAnomalyDetector`, `BagOverlapAnomalyDetector`, `ReverseMotionAnomalyDetector`, `AbnormalSizeAnomalyDetector`, `ConfidenceDipAnomalyDetector`, `VideoSourceAnomalyDetector`).
2. Implemented `AnomalyBaselineCalibrator`: Collects the first $M=10$ mature bags (or 15 seconds) to establish an adaptive median bounding box area $S_{median}$ and aspect ratio $AR_{median}$ before triggering statistical size anomalies.

### Consequences
- Clean, extensible codebase where new anomaly types can be added without touching the core pipeline.
- Elimination of false alarms during initial startup.

---

## ADR-006: Temporal Train/Validation Split for Video Data

### Status: Accepted

### Context
Splitting video frames randomly for model validation leads to severe data leakage due to high correlation between adjacent frames ($t$ and $t+1$).

### Decision
Enforced strict **temporal splitting**:
- Train set: First 70% of video duration ($0\dots 420$ seconds).
- Validation set: Last 30% of video duration ($420\dots 600$ seconds).

### Consequences
- Honest, un-inflated validation metrics reflecting real-world generalization over time.

---

## ADR-007: Production Inference via ONNX Runtime & Minimal Docker Image

### Status: Accepted

### Context
Training `RTMDet-tiny` requires the full OpenMMLab stack (`torch`, `mmcv`, `mmdet`, `mmengine`), which produces 5–8+ GB Docker images and brittle C++/CUDA extension builds across host machines.

### Decision
1. Decouple **training/export** (`.venv-mmdet`) from **production inference** (Docker runtime).
2. Export the trained MMDetection `RTMDet-tiny` checkpoint (`data/models/rtmdet_tiny_bag.pth`) to a validated standard ONNX graph (`data/models/rtmdet_tiny_bag.onnx`) by wrapping `extract_feat -> bbox_head` and `DistancePointBBoxCoder` decoding without `mmdeploy`.
3. Run inference in FastAPI/worker via `ONNXBagDetector` (`onnxruntime` + `opencv-python-headless` + `numpy`) with identical letterbox preprocessing and NMS postprocessing, verified against `mmdet.apis.inference_detector` (mean IoU > 0.99).
4. Ship a CPU-ready minimal `python:3.11-slim` Docker image (~500 MB) without `torch`/`mmdet` by default, with an optional `docker-compose.gpu.yml` override for `onnxruntime-gpu`.

### Consequences
- Fast, deterministic `docker compose up --build` on any CPU or GPU host.
- Real trained MMDetection `RTMDet-tiny` weights run in production instead of falling back to OpenCV heuristics.
