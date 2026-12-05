"""Video source health anomaly detector strategy (freeze, occlusion, black frame)."""

from typing import Any

import cv2
import numpy as np

from src.cv.anomalies.base import AnomalyEvent, AnomalySeverity, AnomalyType
from src.cv.base import BaseAnomalyDetector, Detection, Frame, Track


class VideoSourceAnomalyDetector(BaseAnomalyDetector):
    """Detects camera feed issues like frozen frames, blackouts, or severe occlusion."""

    def __init__(
        self,
        freeze_frames_threshold: int | None = None,
        freeze_duration_sec: float = 3.0,
        fps: float = 25.0,
        freeze_diff_threshold: float = 0.80,
        black_frame_threshold: float = 10.0,
    ) -> None:
        self._explicit_freeze_frames = freeze_frames_threshold
        self.freeze_duration_sec = freeze_duration_sec
        self.fps = fps
        self.freeze_threshold = (
            freeze_frames_threshold
            if freeze_frames_threshold is not None
            else max(1, int(round(freeze_duration_sec * fps)))
        )
        self.freeze_diff_threshold = freeze_diff_threshold
        self.black_threshold = black_frame_threshold
        self.prev_gray: Frame | None = None
        self.consecutive_identical_frames: int = 0
        self.reported_freeze: bool = False
        self.reported_black: bool = False

    def configure(self, fps: float | None = None) -> None:
        """Update freeze frame threshold according to the video's actual FPS."""
        if fps is not None and fps > 0.0:
            self.fps = fps
            if self._explicit_freeze_frames is None:
                self.freeze_threshold = max(1, int(round(self.freeze_duration_sec * fps)))

    def name(self) -> str:
        return "Video Source Health Detector"

    def check(
        self,
        frame_idx: int,
        timestamp: float,
        detections: list[Detection],
        tracks: list[Track],
        frame: Frame,
        **kwargs: object,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))

        # 1. Black frame detection
        if mean_brightness < self.black_threshold and not self.reported_black:
            self.reported_black = True
            event = AnomalyEvent(
                type=AnomalyType.VIDEO_SOURCE_ISSUE,
                severity=AnomalySeverity.CRITICAL,
                timestamp_sec=round(timestamp, 2),
                frame_idx=frame_idx,
                description=f"Video feed blackout: Mean frame brightness is {mean_brightness:.1f}",
                metrics={"mean_brightness": round(mean_brightness, 1)},
            )
            events.append(event.model_dump())
        elif mean_brightness >= self.black_threshold:
            self.reported_black = False

        # 2. Frame freeze detection
        if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            diff = float(np.mean(cv2.absdiff(gray, self.prev_gray)))
            if diff < self.freeze_diff_threshold:
                self.consecutive_identical_frames += 1
            else:
                self.consecutive_identical_frames = 0
                self.reported_freeze = False

            if (
                self.consecutive_identical_frames >= self.freeze_threshold
                and not self.reported_freeze
            ):
                self.reported_freeze = True
                event = AnomalyEvent(
                    type=AnomalyType.VIDEO_SOURCE_ISSUE,
                    severity=AnomalySeverity.WARNING,
                    timestamp_sec=round(timestamp, 2),
                    frame_idx=frame_idx,
                    description=f"Video source freeze: Identical frames detected for >= {self.consecutive_identical_frames} frames",
                    metrics={
                        "identical_frames": self.consecutive_identical_frames,
                        "diff": round(diff, 4),
                    },
                )
                events.append(event.model_dump())

        self.prev_gray = gray
        return events

    def reset(self) -> None:
        self.prev_gray = None
        self.consecutive_identical_frames = 0
        self.reported_freeze = False
        self.reported_black = False
