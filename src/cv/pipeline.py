"""Video processing pipeline orchestrating Detector, Tracker, Counter, Anomalies, and Encoder."""

import logging
import os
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
from src.cv.base import BaseAnomalyDetector
from src.cv.conveyor_state import ConveyorStateDetector
from src.cv.counter import LineZoneCounter
from src.cv.debug_logger import DebugLogger
from src.cv.detector import MMDetectionDetector
from src.cv.encoder import FFmpegVideoEncoder
from src.cv.session_manager import TruckSessionManager
from src.cv.tracker import ByteTrackTracker
from src.cv.visualizer import VideoVisualizer

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, float, int, list[dict[str, Any]]], None]


class VideoPipeline:
    """End-to-end stream-processing conveyor bag counting pipeline with truck session management."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

        # Instantiate modules
        self.detector = MMDetectionDetector(
            config_path=self.settings.MODEL_CONFIG_PATH,
            weights_path=self.settings.MODEL_WEIGHTS_PATH,
            confidence_threshold=self.settings.CONFIDENCE_THRESHOLD,
            device=self.settings.resolved_device,
        )

        self.tracker = ByteTrackTracker(
            high_thresh=self.settings.TRACK_HIGH_THRESH,
            low_thresh=self.settings.TRACK_LOW_THRESH,
            match_thresh=self.settings.MATCH_THRESH,
            max_time_lost=self.settings.TRACK_BUFFER_FRAMES,
            constrain_entry_zone=True,
            line_zone_y_min=self.settings.LINE_START_Y - 20,
            line_zone_y_max=self.settings.LINE_END_Y + 20,
        )

        line_start, line_end = self.settings.line_coordinates
        self.counter = LineZoneCounter(
            start_point=line_start,
            end_point=line_end,
            min_track_age=self.settings.MIN_TRACK_AGE,
        )

        self.session_manager = TruckSessionManager(pause_threshold_sec=35.0)

        # Conveyor direction state machine
        self.conveyor_state_detector = ConveyorStateDetector()

        # Baseline calibrator for anomaly monitoring
        self.calibrator = AnomalyBaselineCalibrator(warmup_count=self.settings.WARMUP_BAG_COUNT)

        # Anomaly detector strategies
        self.anomaly_detectors: list[BaseAnomalyDetector] = [
            ConveyorJamAnomalyDetector(
                jam_duration_sec=self.settings.JAM_DURATION_SEC,
                speed_threshold_px_per_sec=self.settings.JAM_SPEED_THRESHOLD_PX,
            ),
            BagOverlapAnomalyDetector(
                calibrator=self.calibrator,
                area_ratio_threshold=self.settings.OVERLAP_AREA_RATIO,
            ),
            ReverseMotionAnomalyDetector(
                angle_threshold_deg=self.settings.REVERSE_MOTION_ANGLE_DEG
            ),
            AbnormalSizeAnomalyDetector(calibrator=self.calibrator),
            ConfidenceDipAnomalyDetector(
                confidence_dip_threshold=self.settings.CONFIDENCE_DIP_THRESHOLD
            ),
            VideoSourceAnomalyDetector(),
        ]

        self.visualizer = VideoVisualizer(
            line_start=line_start,
            line_end=line_end,
        )

    def process_video(
        self,
        input_path: Path | str,
        output_path: Path | str,
        progress_callback: ProgressCallback | None = None,
        max_frames: int | None = None,
        line_start: tuple[int, int] | None = None,
        line_end: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Process video file through full CV pipeline and write annotated output."""
        input_file = Path(input_path)
        output_file = Path(output_path)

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
            input_file.name,
            width,
            height,
            fps,
            total_frames,
        )

        # Apply custom line coordinates if supplied
        if line_start is not None and line_end is not None:
            self.counter = LineZoneCounter(
                start_point=line_start,
                end_point=line_end,
                min_track_age=self.settings.MIN_TRACK_AGE,
            )
            self.visualizer = VideoVisualizer(
                line_start=line_start,
                line_end=line_end,
            )

        # Warm up detector
        self.detector.load_model()
        self.tracker.reset()
        self.counter.reset()
        self.calibrator.reset()
        self.conveyor_state_detector.reset()
        self.session_manager = TruckSessionManager(pause_threshold_sec=35.0)
        for ad in self.anomaly_detectors:
            ad.reset()

        # Optional debug logger — activated by DEBUG_CV=1 environment variable
        debug_out_dir = Path("debug_out") / input_file.stem
        _debug_logger: DebugLogger | None = None
        if os.environ.get("DEBUG_CV"):
            _debug_logger = DebugLogger(output_dir=debug_out_dir)
            self.counter.set_debug_logger(_debug_logger)
            logger.info("DEBUG_CV mode: writing CSV logs to %s", debug_out_dir)

        all_anomalies: list[dict[str, Any]] = []
        start_time = time.perf_counter()
        frame_idx = 0
        current_fps = 0.0

        with FFmpegVideoEncoder(
            output_path=output_file,
            width=width,
            height=height,
            fps=fps,
        ) as encoder:
            while cap.isOpened():
                if max_frames and frame_idx >= max_frames:
                    break

                t_frame_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp_sec = frame_idx / fps

                # 1. Detection
                det_batch = self.detector.detect(frame, frame_idx, timestamp_sec)

                # 2. Tracking with Sequential ID Mapping
                active_tracks = self.tracker.update(det_batch.detections, (height, width))

                # 3. Update Anomaly Baseline
                self.calibrator.update(active_tracks)

                # 3b. Update conveyor direction state
                conveyor_state = self.conveyor_state_detector.update(active_tracks)

                # 4. Counting Line & Exit Transfer
                total_count, newly_counted_ids = self.counter.update(
                    active_tracks, frame_idx, timestamp_sec, conveyor_state
                )

                # Debug logging (only when DEBUG_CV=1)
                if _debug_logger is not None:
                    _debug_logger.log_frame(
                        frame_idx=frame_idx,
                        timestamp_sec=timestamp_sec,
                        tracks=active_tracks,
                        conveyor_state=conveyor_state,
                        seq_id_map=self.tracker.track_to_seq_id,
                    )

                # 5. Truck Batch Session Update
                current_truck = self.session_manager.update(
                    timestamp_sec=timestamp_sec,
                    newly_counted_ids=newly_counted_ids,
                    active_tracks_count=len(active_tracks),
                )

                # 6. Anomaly Strategy Checks
                frame_anomalies: list[dict[str, Any]] = []
                for ad in self.anomaly_detectors:
                    events = ad.check(
                        frame_idx=frame_idx,
                        timestamp=timestamp_sec,
                        detections=det_batch.detections,
                        tracks=active_tracks,
                        frame=frame,
                        conveyor_state=conveyor_state,
                    )
                    frame_anomalies.extend(events)

                all_anomalies.extend(frame_anomalies)

                # 7. FPS Calculation
                t_frame_end = time.perf_counter()
                frame_duration = max(1e-4, t_frame_end - t_frame_start)
                instant_fps = 1.0 / frame_duration
                current_fps = (
                    0.9 * current_fps + 0.1 * instant_fps if current_fps > 0 else instant_fps
                )

                # 8. Visualization / HUD Annotation
                annotated_frame = self.visualizer.draw_frame(
                    frame=frame,
                    tracks=active_tracks,
                    total_count=total_count,
                    active_anomalies=frame_anomalies,
                    frame_idx=frame_idx,
                    fps=current_fps,
                    timestamp_sec=timestamp_sec,
                    recently_counted_ids=newly_counted_ids,
                    seq_id_map=self.tracker.track_to_seq_id,
                    current_truck_id=current_truck.truck_id,
                    conveyor_state=conveyor_state,
                )

                # 9. Keyframe Capture for Bag Count Changes (Debug & Validation Gallery)
                if newly_counted_ids:
                    task_id_key = output_file.stem.replace("_annotated", "")
                    crossings_dir = Path("data/outputs/crossings") / task_id_key
                    crossings_dir.mkdir(parents=True, exist_ok=True)
                    for n_tid in newly_counted_ids:
                        img_name = f"crossing_{total_count:03d}_track_{n_tid}_frame_{frame_idx:05d}_t{timestamp_sec:05.1f}s.jpg"
                        img_dest = crossings_dir / img_name
                        cv2.imwrite(str(img_dest), annotated_frame)

                # 10. Encode Frame
                encoder.write_frame(annotated_frame)

                # 11. Real-time Progress Notification
                frame_idx += 1
                if progress_callback and (
                    frame_idx % 5 == 0 or newly_counted_ids or frame_anomalies
                ):
                    progress_callback(
                        frame_idx,
                        total_frames,
                        current_fps,
                        total_count,
                        frame_anomalies,
                    )

        cap.release()
        if _debug_logger is not None:
            _debug_logger.close()
            logger.info("DEBUG_CV: CSV logs written to %s", debug_out_dir)
        total_duration = time.perf_counter() - start_time
        avg_fps = frame_idx / max(1e-3, total_duration)
        truck_batches = self.session_manager.finalize(frame_idx / fps)

        task_id_key = output_file.stem.replace("_annotated", "")
        crossings_json_file = Path("data/outputs") / f"{task_id_key}_crossings.json"
        try:
            import json

            crossings_json_file.write_text(
                json.dumps(self.counter.crossing_events, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("Could not write crossings.json: %s", e)

        logger.info(
            "Pipeline completed: %d frames in %.2fs (Avg FPS: %.1f). Total Bags: %d, Trucks: %d, Anomalies: %d",
            frame_idx,
            total_duration,
            avg_fps,
            self.counter.total_count,
            len(truck_batches),
            len(all_anomalies),
        )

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
