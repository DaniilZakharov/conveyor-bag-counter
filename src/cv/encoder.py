"""Robust Web-Ready Video Encoder using FFmpeg pipe with fallback."""

import contextlib
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


class FFmpegVideoEncoder:
    """Encodes raw RGB/BGR frame stream directly to H.264/AAC MP4 via FFmpeg pipe."""

    def __init__(
        self,
        output_path: Path | str,
        width: int,
        height: int,
        fps: float = 25.0,
        crf: int = 22,
        preset: str = "fast",
    ) -> None:
        self.output_path = Path(output_path)
        self.width = width
        self.height = height
        self.fps = fps
        self.crf = crf
        self.preset = preset

        self.ffmpeg_bin = shutil.which("ffmpeg")
        self.process: subprocess.Popen[bytes] | None = None
        self.opencv_writer: cv2.VideoWriter | None = None

        self._initialize_writer()

    def _initialize_writer(self) -> None:
        """Open FFmpeg subprocess pipe or fallback to OpenCV VideoWriter."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        if self.ffmpeg_bin:
            cmd = [
                self.ffmpeg_bin,
                "-y",  # Overwrite output
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-s",
                f"{self.width}x{self.height}",
                "-pix_fmt",
                "bgr24",
                "-r",
                f"{self.fps:.2f}",
                "-i",
                "-",  # Input from stdin pipe
                "-an",  # No audio
                "-c:v",
                "libx264",
                "-preset",
                self.preset,
                "-crf",
                str(self.crf),
                "-pix_fmt",
                "yuv420p",  # Essential for Web/Chrome playback
                "-movflags",
                "+faststart",  # Web streamable header
                str(self.output_path),
            ]
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            # Fallback to cv2.VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
            self.opencv_writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                (self.width, self.height),
            )

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        """Write a single BGR frame."""
        if self.process and self.process.stdin:
            with contextlib.suppress(BrokenPipeError, OSError):
                self.process.stdin.write(frame_bgr.tobytes())
        elif self.opencv_writer:
            self.opencv_writer.write(frame_bgr)

    def close(self) -> None:
        """Flush and close encoder process."""
        if self.process:
            if self.process.stdin:
                with contextlib.suppress(OSError):
                    self.process.stdin.close()
            self.process.wait()
            self.process = None

        if self.opencv_writer:
            self.opencv_writer.release()
            self.opencv_writer = None

    def __enter__(self) -> "FFmpegVideoEncoder":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
