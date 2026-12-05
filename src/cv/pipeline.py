"""Video processing pipeline: Detector -> Tracker -> Counter -> Anomalies -> Visualizer -> Encoder."""

import contextlib
import json
import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2

from config.settings import Settings, get_settings
from src.cv.anomalies import (
    AbnormalSizeAnomalyDetector,
    AnomalyBaselineCalibrator,
    BagOverlapAnomalyDetector,
    ConfidenceDipAnomalyDetector,
    ConveyorJamAnomalyDetector,
    ReverseMotionAnomalyDetector,
    VideoSourceAnomalyDetector,
)
from src.cv.base import BaseAnomalyDetector, BaseDetector
from src.cv.conveyor_state import ConveyorStateDetector
from src.cv.counter import LineZoneCounter
from src.cv.debug_logger import DebugLogger
from src.cv.detector import create_detector
from src.cv.encoder import FFmpegVideoEncoder
from src.cv.session_manager import TruckSessionManager
from src.cv.tracker import ByteTrackTracker
from src.cv.visualizer import VideoVisualizer

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, float, int, list[dict[str, Any]]], None]
CROSSINGS_DIR = Path("data/outputs/crossings")
TRUCK_PAUSE_SEC = 35.0
REFERENCE_LINE_SIZE: tuple[int, int] = (640, 360)


def scale_line_coordinates(
    start: tuple[float, float],
    end: tuple[float, float],
    ref_size: tuple[float, float],
    target_size: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Scale ROI line endpoints from reference/normalized space to target video (width, height)."""
    ref_w, ref_h = max(1e-6, float(ref_size[0])), max(1e-6, float(ref_size[1]))
    target_w, target_h = max(1, int(target_size[0])), max(1, int(target_size[1]))

    def _scale_pt(pt: tuple[float, float]) -> tuple[int, int]:
        sx = int(round(pt[0] * target_w / ref_w))
        sy = int(round(pt[1] * target_h / ref_h))
        return (max(0, min(target_w - 1, sx)), max(0, min(target_h - 1, sy)))

    return _scale_pt(start), _scale_pt(end)


def crossing_image_name(total_count: int, track_id: int, frame_idx: int, ts: float) -> str:
    """Keyframe filename shared by the pipeline (writer) and the analytics API (reader)."""
    return f"crossing_{total_count:03d}_track_{track_id}_frame_{frame_idx:05d}_t{ts:05.1f}s.jpg"


class VideoPipeline:
    """End-to-end conveyor bag counting pipeline with truck session management."""

    def __init__(self, settings: Settings | None = None) -> None:
        s = self.settings = settings or get_settings()
        # Emit detections down to TRACK_LOW_THRESH so ByteTrack Stage 2 and
        # ConfidenceDipAnomalyDetector can observe low-confidence recoveries;
        # new track initiation remains gated by TRACK_HIGH_THRESH.
        detector_conf_thresh = min(s.CONFIDENCE_THRESHOLD, s.TRACK_LOW_THRESH)
        self.detector: BaseDetector = create_detector(
            backend=s.DETECTOR_BACKEND,
            onnx_path=s.MODEL_ONNX_PATH,
            config_path=s.MODEL_CONFIG_PATH,
            weights_path=s.MODEL_WEIGHTS_PATH,
            confidence_threshold=detector_conf_thresh,
            nms_iou_threshold=s.NMS_IOU_THRESHOLD,
            device=s.resolved_device,
        )
        self.tracker = ByteTrackTracker(
            high_thresh=s.TRACK_HIGH_THRESH,
            low_thresh=s.TRACK_LOW_THRESH,
            match_thresh=s.MATCH_THRESH,
            max_time_lost=s.TRACK_BUFFER_FRAMES,
        )
        self.session_manager = TruckSessionManager(pause_threshold_sec=TRUCK_PAUSE_SEC)
        self.conveyor_state_detector = ConveyorStateDetector()
        self.calibrator = AnomalyBaselineCalibrator(warmup_count=s.WARMUP_BAG_COUNT)
        self._jam_detector = ConveyorJamAnomalyDetector(
            jam_duration_sec=s.JAM_DURATION_SEC,
            speed_threshold_px_per_sec=s.JAM_SPEED_THRESHOLD_PX,
        )
        self._reverse_detector = ReverseMotionAnomalyDetector(
            angle_threshold_deg=s.REVERSE_MOTION_ANGLE_DEG
        )
        self._video_source_detector = VideoSourceAnomalyDetector(
            freeze_diff_threshold=s.SOURCE_FREEZE_DIFF_THRESHOLD
        )
        self.anomaly_detectors: list[BaseAnomalyDetector] = [
            self._jam_detector,
            BagOverlapAnomalyDetector(
                calibrator=self.calibrator, area_ratio_threshold=s.OVERLAP_AREA_RATIO
            ),
            self._reverse_detector,
            AbnormalSizeAnomalyDetector(calibrator=self.calibrator),
            ConfidenceDipAnomalyDetector(confidence_dip_threshold=s.CONFIDENCE_DIP_THRESHOLD),
            self._video_source_detector,
        ]
        self._set_line(*s.line_coordinates)

    def _set_line(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        self.counter = LineZoneCounter(
            start_point=start, end_point=end, min_track_age=self.settings.MIN_TRACK_AGE
        )
        self.visualizer = VideoVisualizer(line_start=start, line_end=end)
        fwd_dx, fwd_dy = self.counter.forward_normal
        self.conveyor_state_detector.set_line_normal(fwd_dx, fwd_dy)
        self._reverse_detector.set_expected_direction(fwd_dx, fwd_dy)

    def _reset(self) -> None:
        self.tracker.reset()
        self.counter.reset()
        self.calibrator.reset()
        self.conveyor_state_detector.reset()
        self.session_manager = TruckSessionManager(pause_threshold_sec=TRUCK_PAUSE_SEC)
        for ad in self.anomaly_detectors:
            ad.reset()

    def process_video(
        self,
        input_path: Path | str,
        output_path: Path | str,
        progress_callback: ProgressCallback | None = None,
        max_frames: int | None = None,
        line_start: tuple[int, int] | None = None,
        line_end: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Process a video file through the full CV pipeline and write annotated output."""
        input_file, output_file = Path(input_path), Path(output_path)
        if not input_file.exists():
            raise FileNotFoundError(f"Input video not found: {input_file}")
        cap = cv2.VideoCapture(str(input_file))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {input_file}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames is not None:
            total_frames = min(total_frames, max_frames)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Starting pipeline on %s (%dx%d, %.1f fps, %d frames)",
            input_file.name, width, height, fps, total_frames,
        )  # fmt: skip

        if line_start is not None and line_end is not None:
            self._set_line(line_start, line_end)
        else:
            default_start, default_end = self.settings.line_coordinates
            if (width, height) != REFERENCE_LINE_SIZE:
                default_start, default_end = scale_line_coordinates(
                    default_start, default_end, REFERENCE_LINE_SIZE, (width, height)
                )
            self._set_line(default_start, default_end)
        self.counter.configure_frame_size(height, width)
        self.conveyor_state_detector.configure_frame_size(height, width)
        self.calibrator.configure_frame_size(height, width)
        self._jam_detector.configure(fps=fps, frame_shape=(height, width))
        self._reverse_detector.configure(frame_shape=(height, width))
        self._video_source_detector.configure(fps=fps)
        self.detector.load_model()
        self._reset()

        task_id = output_file.stem.replace("_annotated", "")
        crossings_dir = self.settings.OUTPUTS_DIR / "crossings" / task_id
        debug_logger: DebugLogger | None = None
        if os.environ.get("DEBUG_CV"):
            debug_out_dir = Path("debug_out") / input_file.stem
            debug_logger = DebugLogger(debug_out_dir, seq_id_map=self.tracker.track_to_seq_id)
            self.counter.set_debug_logger(debug_logger)
            logger.info("DEBUG_CV mode: writing CSV logs to %s", debug_out_dir)

        all_anomalies: list[dict[str, Any]] = []
        start_time = time.perf_counter()
        frame_idx = 0
        current_fps = 0.0

        read_q: queue.Queue[Any] = queue.Queue(maxsize=32)
        write_q: queue.Queue[Any] = queue.Queue(maxsize=32)
        stop_reading = threading.Event()
        write_error: list[BaseException] = []

        def _reader_loop() -> None:
            read_count = 0
            try:
                while not stop_reading.is_set() and not (max_frames and read_count >= max_frames):
                    ret, raw_frame = cap.read()
                    if not ret:
                        break
                    read_count += 1
                    while not stop_reading.is_set():
                        try:
                            read_q.put(raw_frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            finally:
                with contextlib.suppress(queue.Full):
                    read_q.put(None, timeout=1.0)

        reader_thread = threading.Thread(target=_reader_loop, name="video-reader", daemon=True)
        reader_thread.start()

        try:
            with FFmpegVideoEncoder(output_file, width=width, height=height, fps=fps) as encoder:

                def _writer_loop() -> None:
                    try:
                        while True:
                            item = write_q.get()
                            if item is None:
                                break
                            encoder.write_frame(item)
                    except BaseException as exc:  # noqa: BLE001
                        write_error.append(exc)

                writer_thread = threading.Thread(
                    target=_writer_loop, name="video-writer", daemon=True
                )
                writer_thread.start()

                try:
                    while True:
                        frame = read_q.get()
                        if frame is None:
                            break
                        if write_error:
                            raise write_error[0]

                        t_frame_start = time.perf_counter()
                        ts = frame_idx / fps

                        det_batch = self.detector.detect(frame, frame_idx, ts)
                        tracks = self.tracker.update(det_batch.detections, (height, width))
                        self.calibrator.update(tracks)
                        state = self.conveyor_state_detector.update(tracks)
                        self._reverse_detector.set_expected_direction(
                            *self.conveyor_state_detector.forward_direction
                        )
                        total_count, newly_counted = self.counter.update(
                            tracks, frame_idx, ts, state
                        )
                        if debug_logger is not None:
                            debug_logger.log_frame(frame_idx, ts, tracks, state)
                        truck = self.session_manager.update(
                            ts,
                            self.counter.last_forward_ids,
                            len(tracks),
                            newly_reversed_ids=self.counter.last_reverse_ids,
                        )

                        axis_ready = self.conveyor_state_detector.is_axis_calibrated
                        alive_track_ids = {t.track_id for t in self.tracker.tracks}
                        frame_anomalies = [
                            event
                            for ad in self.anomaly_detectors
                            for event in ad.check(
                                frame_idx=frame_idx,
                                timestamp=ts,
                                detections=det_batch.detections,
                                tracks=tracks,
                                frame=frame,
                                conveyor_state=state,
                                axis_calibrated=axis_ready,
                                alive_track_ids=alive_track_ids,
                            )
                        ]
                        all_anomalies.extend(frame_anomalies)

                        instant_fps = 1.0 / max(1e-4, time.perf_counter() - t_frame_start)
                        current_fps = (
                            0.9 * current_fps + 0.1 * instant_fps if current_fps else instant_fps
                        )

                        annotated = self.visualizer.draw_frame(
                            frame=frame,
                            tracks=tracks,
                            total_count=total_count,
                            active_anomalies=frame_anomalies,
                            frame_idx=frame_idx,
                            fps=current_fps,
                            timestamp_sec=ts,
                            recently_counted_ids=newly_counted,
                            seq_id_map=self.tracker.track_to_seq_id,
                            current_truck_id=truck.truck_id,
                            conveyor_state=state,
                        )
                        if newly_counted:  # keyframe gallery for visual validation of count changes
                            crossings_dir.mkdir(parents=True, exist_ok=True)
                            for ev in self.counter.crossing_events[-len(newly_counted) :]:
                                name = crossing_image_name(
                                    ev["total_count"],
                                    ev["track_id"],
                                    ev["frame_idx"],
                                    ev["timestamp_sec"],
                                )
                                ev["image_name"] = name
                                cv2.imwrite(str(crossings_dir / name), annotated)

                        while not write_error:
                            try:
                                write_q.put(annotated, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                        if write_error:
                            raise write_error[0]

                        frame_idx += 1
                        if progress_callback and (
                            frame_idx % 25 == 0 or newly_counted or frame_anomalies
                        ):
                            progress_callback(
                                frame_idx, total_frames, current_fps, total_count, frame_anomalies
                            )
                finally:
                    if not write_error:
                        with contextlib.suppress(queue.Full):
                            write_q.put(None, timeout=2.0)
                    writer_thread.join(timeout=10.0)
                    if write_error:
                        raise write_error[0]
        finally:
            stop_reading.set()
            while not read_q.empty():
                with contextlib.suppress(queue.Empty):
                    read_q.get_nowait()
            reader_thread.join(timeout=5.0)
            cap.release()
            if debug_logger is not None:
                debug_logger.close()
        total_duration = time.perf_counter() - start_time
        avg_fps = frame_idx / max(1e-3, total_duration)
        truck_batches = self.session_manager.finalize(frame_idx / fps)

        try:
            (output_file.parent / f"{task_id}_crossings.json").write_text(
                json.dumps(self.counter.crossing_events, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as e:
            logger.warning("Could not write crossings.json: %s", e)

        logger.info(
            "Pipeline completed: %d frames in %.2fs (Avg FPS: %.1f). "
            "Total Bags: %d, Trucks: %d, Anomalies: %d",
            frame_idx, total_duration, avg_fps, self.counter.total_count,
            len(truck_batches), len(all_anomalies),
        )  # fmt: skip

        return {
            "input_file": str(input_file),
            "output_file": str(output_file),
            "total_frames": frame_idx,
            "duration_sec": frame_idx / fps,
            "processing_time_sec": round(total_duration, 2),
            "average_fps": round(avg_fps, 2),
            "total_bag_count": self.counter.total_count,
            "forward_count": self.counter.forward_count,
            "reverse_count": self.counter.reverse_count,
            "anomalies": all_anomalies,
            "total_anomalies_count": len(all_anomalies),
            "truck_batches": truck_batches,
            "crossing_events": self.counter.crossing_events,
        }
