"""Web-ready H.264 MP4 encoder using an FFmpeg pipe with OpenCV fallback (ADR-003)."""

import contextlib
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import IO

import cv2

from src.cv.base import Frame

logger = logging.getLogger(__name__)


class FFmpegVideoEncoder:
    """Streams BGR frames to FFmpeg (yuv420p, +faststart) or falls back to OpenCV VideoWriter."""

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
        self.width, self.height, self.fps = width, height, fps
        self.crf, self.preset = crf, preset
        self.ffmpeg_bin = shutil.which("ffmpeg")
        self.process: subprocess.Popen[bytes] | None = None
        self._stderr_file: IO[bytes] | None = None
        self.opencv_writer: cv2.VideoWriter | None = None
        self._initialize_writer()

    def _initialize_writer(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.ffmpeg_bin:
            cmd = [
                self.ffmpeg_bin, "-y",
                "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{self.width}x{self.height}", "-pix_fmt", "bgr24", "-r", f"{self.fps:.2f}",
                "-i", "-", "-an",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(self.output_path),
            ]  # fmt: skip
            self._stderr_file = tempfile.TemporaryFile()  # noqa: SIM115
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_file,
            )
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
            self.opencv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )

    def _read_stderr(self) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0)
            return self._stderr_file.read().decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _close_stderr(self) -> None:
        if self._stderr_file is not None:
            with contextlib.suppress(OSError):
                self._stderr_file.close()
            self._stderr_file = None

    def write_frame(self, frame_bgr: Frame) -> None:
        """Write a single BGR frame."""
        if self.process and self.process.stdin:
            rc = self.process.poll()
            if rc is not None:
                err = self._read_stderr()
                raise RuntimeError(
                    f"FFmpeg exited prematurely with code {rc}: {err or 'no stderr output'}"
                )
            try:
                self.process.stdin.write(frame_bgr.tobytes())
            except (BrokenPipeError, OSError) as exc:
                self.process.wait()
                err = self._read_stderr()
                raise RuntimeError(
                    f"FFmpeg pipe write failed (exit code {self.process.returncode}): {err or exc}"
                ) from exc
        elif self.opencv_writer:
            self.opencv_writer.write(frame_bgr)

    def close(self, raise_on_error: bool = True) -> None:
        """Flush and close encoder process, validating FFmpeg exit status."""
        if self.process:
            if self.process.stdin:
                with contextlib.suppress(OSError):
                    self.process.stdin.close()
            rc = self.process.wait()
            err = self._read_stderr()
            self._close_stderr()
            self.process = None
            if rc != 0:
                msg = f"FFmpeg encoding failed (exit code {rc}): {err or 'no stderr output'}"
                logger.error(msg)
                if raise_on_error:
                    raise RuntimeError(msg)
        else:
            self._close_stderr()
        if self.opencv_writer:
            self.opencv_writer.release()
            self.opencv_writer = None

    def __enter__(self) -> "FFmpegVideoEncoder":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close(raise_on_error=exc_type is None)
