from __future__ import annotations

import math
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FramePacket:
    """One BGR frame from a local device or file replay."""

    ts_ms: int
    camera_id: str
    frame_id: int
    raw_frame_index: int
    frame_bgr: np.ndarray
    width: int
    height: int
    source_fps: float
    video_path: str
    replay_id: int = 0

    def to_meta_dict(self) -> dict:
        return {
            "ts_ms": self.ts_ms,
            "replay_id": self.replay_id,
            "camera_id": self.camera_id,
            "frame_id": self.frame_id,
            "raw_frame_index": self.raw_frame_index,
            "width": self.width,
            "height": self.height,
            "source_fps": self.source_fps,
            "video_path": self.video_path,
        }


def put_latest(q: queue.Queue, item: object) -> int:
    """Return actual eviction count, even if a consumer races the producer."""
    dropped = 0
    while True:
        try:
            q.put_nowait(item)
            return dropped
        except queue.Full:
            try:
                q.get_nowait()
                q.task_done()
                dropped += 1
            except queue.Empty:
                continue


class _CameraSource(ABC):
    """Shared worker lifecycle and status for both capture modes."""

    def __init__(
        self,
        video_path: str,
        output_queue: queue.Queue,
        *,
        target_fps: float,
        camera_id: str,
        preserve_frames: bool = False,
        resize_to: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.video_path = str(video_path)
        self.output_queue = output_queue
        self.target_fps = float(target_fps)
        if not math.isfinite(self.target_fps) or self.target_fps <= 0:
            raise ValueError("target_fps must be finite and positive")
        self.camera_id = camera_id
        self.preserve_frames = preserve_frames
        self.resize_to = resize_to

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None
        self._connected = False
        self._stats = {
            "frames_emitted": 0,
            "frames_read": 0,
            "frames_skipped": 0,
            "queue_drops": 0,
            "started_at_ms": None,
            "last_emit_ts_ms": None,
            "video_opened": False,
            "native_fps": None,
            "frame_step": 1,
            "effective_fps": None,
            "replay_id": 0,
            "last_pass_emitted": None,
        }

    @abstractmethod
    def _run(self) -> None:
        """Produce frame packets until shutdown or end of stream."""

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"{type(self).__name__}[{self.camera_id}]",
            daemon=True,
        )
        self._thread.start()

    def stop(self, join_timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)

    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def get_status(self) -> dict:
        with self._lock:
            return {
                "camera_id": self.camera_id,
                "video_path": self.video_path,
                "connected": self._connected,
                "alive": self.is_alive(),
                "target_fps": self.target_fps,
                "preserve_frames": self.preserve_frames,
                "resize_to": self.resize_to,
                "last_error": self._last_error,
                **self._stats,
            }

    def _set_error(self, message: Optional[str]) -> None:
        with self._lock:
            self._last_error = message

    def _set_connected(self, value: bool) -> None:
        with self._lock:
            self._connected = value


class MP4CameraSource(_CameraSource):
    """Read an MP4 file and emit frames at a fixed target FPS."""

    def __init__(
        self,
        video_path: str,
        output_queue: queue.Queue,
        *,
        target_fps: float = 12.0,
        camera_id: str = "living_room_cam_1",
        loop: bool = True,
        preserve_frames: bool = False,
        queue_size_hint: Optional[int] = None,
        resize_to: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__(
            video_path, output_queue, target_fps=target_fps, camera_id=camera_id,
            preserve_frames=preserve_frames, resize_to=resize_to,
        )
        self.loop = loop
        self.queue_size_hint = queue_size_hint

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {self.video_path}")
        return cap

    def _run(self) -> None:
        video_file = Path(self.video_path)
        if not video_file.exists():
            self._set_error(f"Video file not found: {video_file}")
            self._set_connected(False)
            return

        self._stats["started_at_ms"] = int(time.time() * 1000)
        emitted_frame_id = 0
        raw_frame_index = 0

        try:
            cap = self._open_capture()
        except Exception as exc:  # pragma: no cover - simple startup failure path
            self._set_error(str(exc))
            self._set_connected(False)
            return

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not math.isfinite(native_fps) or native_fps <= 0:
            native_fps = self.target_fps
        # Use native-frame positions rather than a rounded integer step.
        # 30 -> 12 Hz alternates 3 and 2 input frames between samples.
        effective_fps = min(self.target_fps, native_fps)
        frame_step = native_fps / effective_fps
        pass_start = time.monotonic()
        sampled = 0
        replay_id = 0

        with self._lock:
            self._stats["video_opened"] = True
            self._stats["native_fps"] = native_fps
            self._stats["frame_step"] = frame_step
            self._stats["effective_fps"] = effective_fps

        self._set_connected(True)
        self._set_error(None)

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    if not raw_frame_index:
                        raise RuntimeError("Video yielded no decodable frames")
                    self._stats["last_pass_emitted"] = sampled
                    if not self.loop:
                        break
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        raise RuntimeError("Cannot rewind video")
                    pass_start += raw_frame_index / native_fps
                    raw_frame_index = sampled = 0
                    replay_id += 1
                    self._stats["replay_id"] = replay_id
                    continue

                raw_frame_index += 1
                self._stats["frames_read"] += 1

                if raw_frame_index - 1 + 1e-9 < sampled * frame_step:
                    self._stats["frames_skipped"] += 1
                    continue

                if self.resize_to is not None:
                    frame = cv2.resize(frame, self.resize_to, interpolation=cv2.INTER_AREA)

                deadline = pass_start + (raw_frame_index - 1) / native_fps
                if self._stop_event.wait(max(0.0, deadline - time.monotonic())):
                    break
                sampled += 1

                height, width = frame.shape[:2]
                packet = FramePacket(
                    ts_ms=int(time.time() * 1000),
                    camera_id=self.camera_id,
                    frame_id=emitted_frame_id,
                    raw_frame_index=raw_frame_index,
                    frame_bgr=frame,
                    width=width,
                    height=height,
                    source_fps=effective_fps,
                    replay_id=replay_id,
                    video_path=str(video_file),
                )

                if self.preserve_frames:
                    # Offline replay may run slower than real time. Never block shutdown.
                    while not self._stop_event.is_set():
                        try:
                            self.output_queue.put(packet, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    else:
                        break
                else:
                    self._stats["queue_drops"] += put_latest(self.output_queue, packet)
                self._stats["frames_emitted"] += 1
                self._stats["last_emit_ts_ms"] = packet.ts_ms
                emitted_frame_id += 1
        except Exception as exc:  # pragma: no cover - runtime failure path
            self._set_error(str(exc))
        finally:
            cap.release()
            self._set_connected(False)


class DeviceCameraSource(_CameraSource):
    """Sample a local camera and start a fresh segment after a disconnect."""

    _MIN_RETRY = 0.25
    _MAX_RETRY = 4.0

    def __init__(
        self,
        device_index: int,
        output_queue: queue.Queue,
        *,
        target_fps: float,
        camera_id: str = "local_camera",
    ) -> None:
        if type(device_index) is not int or not 0 <= device_index <= 2**31 - 1:
            raise ValueError("device_index must be a nonnegative OpenCV device index")
        if not isinstance(output_queue, queue.Queue) or output_queue.maxsize <= 0:
            raise ValueError("output_queue must be a bounded queue.Queue")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise ValueError("camera_id must be a nonempty string")
        if (
            isinstance(target_fps, bool)
            or not isinstance(target_fps, (int, float))
            or target_fps < 1 / threading.TIMEOUT_MAX
        ):
            raise ValueError(
                "target_fps must be finite and positive with a supported frame interval"
            )
        super().__init__(
            f"device://{device_index}",
            output_queue,
            target_fps=target_fps,
            camera_id=camera_id,
        )
        self.device_index = device_index
        self._stats.update(device_index=device_index, failures=0, retry_delay_s=0.0)

    def _run(self) -> None:
        self._stats["started_at_ms"] = int(time.time() * 1000)
        delay = self._MIN_RETRY
        while not self._stop_event.is_set():
            before = self._stats["frames_emitted"]
            try:
                self._stream()
            except (cv2.error, OSError, RuntimeError) as exc:
                if self._stop_event.is_set():
                    return
                # Reset backoff only after the device produced a usable frame.
                if self._stats["frames_emitted"] > before:
                    delay = self._MIN_RETRY
                with self._lock:
                    self._last_error = str(exc)
                    self._stats["failures"] += 1
                    self._stats["retry_delay_s"] = delay
                self._stop_event.wait(delay)
                with self._lock:
                    self._stats["retry_delay_s"] = 0.0
                delay = min(2 * delay, self._MAX_RETRY)

    def _stream(self) -> None:
        cap = cv2.VideoCapture(self.device_index)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {self.device_index}")
            native = cap.get(cv2.CAP_PROP_FPS) or 0.0
            if not math.isfinite(native) or native < 1 / threading.TIMEOUT_MAX:
                native = self.target_fps
            effective = min(native, self.target_fps)
            with self._lock:
                self._stats.update(
                    video_opened=True,
                    native_fps=native,
                    effective_fps=effective,
                    frame_step=native / effective,
                )

            # Drain at the device cadence even when emitting fewer frames.
            # Pace fast or buffered reads and never catch up after a long stall.
            raw_index = 0
            next_read = next_emit = time.monotonic()
            while not self._stop_event.is_set():
                remaining = next_read - time.monotonic()
                if remaining > 0 and self._stop_event.wait(remaining):
                    return
                ok, frame = cap.read()
                if self._stop_event.is_set():
                    return
                if (
                    not ok
                    or not isinstance(frame, np.ndarray)
                    or not frame.size
                    or frame.ndim != 3
                    or frame.shape[2] != 3
                    or frame.dtype != np.uint8
                ):
                    raise RuntimeError(
                        f"Cannot read BGR frame from camera {self.device_index}"
                    )

                now = time.monotonic()
                raw_index += 1
                if raw_index == 1:
                    next_read = next_emit = now
                elif now >= next_read + 1 / native:
                    next_read = now
                next_read += 1 / native
                with self._lock:
                    self._stats["frames_read"] += 1
                    if now + 1e-9 < next_emit:
                        self._stats["frames_skipped"] += 1
                        continue
                    if raw_index == 1:
                        if self._stats["frames_emitted"]:
                            self._stats["replay_id"] += 1
                        self._connected = True
                        self._last_error = None
                    frame_id = self._stats["frames_emitted"]
                    replay_id = self._stats["replay_id"]

                next_emit += 1 / effective
                if now >= next_emit:
                    next_emit = now + 1 / effective
                height, width = frame.shape[:2]
                packet = FramePacket(
                    ts_ms=int(time.time() * 1000),
                    camera_id=self.camera_id,
                    frame_id=frame_id,
                    raw_frame_index=raw_index,
                    frame_bgr=frame,
                    width=width,
                    height=height,
                    source_fps=effective,
                    video_path=self.video_path,
                    replay_id=replay_id,
                )
                dropped = put_latest(self.output_queue, packet)
                with self._lock:
                    self._stats["queue_drops"] += dropped
                    self._stats["frames_emitted"] += 1
                    self._stats["last_emit_ts_ms"] = packet.ts_ms
        finally:
            with self._lock:
                self._connected = False
                self._stats["video_opened"] = False
            cap.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simulate a live camera stream from an MP4 file.")
    parser.add_argument("video_path", type=str, help="Path to an MP4 file.")
    parser.add_argument("--target-fps", type=float, default=12.0, help="Frames per second to emit.")
    parser.add_argument("--queue-size", type=int, default=16, help="Max size of the output queue.")
    args = parser.parse_args()

    q: queue.Queue = queue.Queue(maxsize=args.queue_size)
    source = MP4CameraSource(args.video_path, q, target_fps=args.target_fps)
    source.start()

    try:
        while True:
            packet: FramePacket = q.get(timeout=1.0)
            print(packet.to_meta_dict())
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
