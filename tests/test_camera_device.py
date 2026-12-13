"""Exercise device capture without opening a hardware camera."""

import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "poseguard_backend"))
import camera_source
from camera_source import DeviceCameraSource, FramePacket

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "sample_data" / "Fall" / "Bed" / "B_D_0001.mp4"
FRAME = np.zeros((3, 4, 3), dtype=np.uint8)


class Capture:
    def __init__(self, *frames, opened=True, fps=30.0):
        self.frames = iter(frames)
        self.opened = opened
        self.fps = fps
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        assert prop == cv2.CAP_PROP_FPS
        return self.fps

    def read(self):
        frame = next(self.frames, None)
        if isinstance(frame, Exception):
            raise frame
        return frame is not None, frame

    def release(self):
        self.released = True


def simulate(monkeypatch, source, captures):
    """Advance only the source's clock, then stop on the final retry."""
    devices = iter(captures)
    delays = []
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.time = lambda: 1_700_000_000 + clock.now

    def open_device(index):
        assert index == source.device_index
        return next(devices)

    def wait(seconds):
        clock.now += seconds
        if source.get_status()["retry_delay_s"]:
            assert not source.connected and source.last_error
            delays.append(seconds)
            if len(delays) == len(captures):
                source._stop_event.set()
        return source._stop_event.is_set()

    monkeypatch.setattr(camera_source, "time", clock)
    monkeypatch.setattr(cv2, "VideoCapture", open_device)
    monkeypatch.setattr(source._stop_event, "wait", wait)
    source._run()
    return delays


def test_reconnect_starts_new_segment_and_releases_every_handle(monkeypatch):
    q = queue.Queue(3)
    source = DeviceCameraSource(2, q, target_fps=30, camera_id="desk")
    devices = [
        Capture(FRAME, cv2.error("read failed")),
        Capture(opened=False),
        Capture(FRAME, np.empty((0, 0, 3)), fps=float("nan")),
    ]
    assert simulate(monkeypatch, source, devices) == [0.25, 0.5, 0.25]
    assert all(c.released for c in devices)
    first, second = q.get_nowait(), q.get_nowait()
    assert isinstance(first, FramePacket)
    assert (first.frame_id, second.frame_id) == (0, 1)
    assert (first.replay_id, second.replay_id) == (0, 1)
    assert first.raw_frame_index == second.raw_frame_index == 1
    assert second.video_path == "device://2" and second.camera_id == "desk"
    assert (second.width, second.height, second.source_fps) == (4, 3, 30)
    status = source.get_status()
    assert status["failures"] == 3 and status["replay_id"] == 1
    assert not status["connected"] and not status["video_opened"]


def test_repeated_empty_reads_have_a_bounded_backoff(monkeypatch):
    source = DeviceCameraSource(0, queue.Queue(1), target_fps=12)
    devices = [Capture() for _ in range(7)]
    assert simulate(monkeypatch, source, devices) == [0.25, 0.5, 1, 2, 4, 4, 4]
    assert all(c.released for c in devices)
    assert source.get_status()["frames_emitted"] == 0


def test_real_decoder_as_device_throttles_and_evicts_old_frames(monkeypatch):
    q = queue.Queue(2)
    source = DeviceCameraSource(0, q, target_fps=12)
    clip = cv2.VideoCapture(str(CLIP))
    assert clip.isOpened()
    simulate(monkeypatch, source, [clip])
    assert not clip.isOpened()
    stats = source.get_status()
    assert (stats["frames_read"], stats["frames_emitted"]) == (90, 36)
    assert stats["frames_skipped"] == 54 and stats["queue_drops"] == 34
    for index in (86, 89):
        packet = q.get_nowait()
        assert packet.raw_frame_index == index
        assert packet.source_fps == 12
        assert packet.ts_ms - stats["started_at_ms"] == pytest.approx(
            (index - 1) * 1000 / 30, abs=1
        )
        q.task_done()
    assert q.unfinished_tasks == 0


def test_start_twice_and_interrupt_a_long_frame_wait(monkeypatch):
    cap = Capture(FRAME, fps=0.1)
    opens = []

    def open_device(index):
        opens.append(index)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", open_device)
    q = queue.Queue(1)
    source = DeviceCameraSource(0, q, target_fps=60)
    try:
        source.start()
        source.start()
        assert q.get(timeout=2).source_fps == 0.1
        assert source.is_alive() and source.connected and source.last_error is None
        assert opens == [0]
    finally:
        source.stop()
    assert cap.released and not source.connected and not source.is_alive()


def test_stop_during_open_failure_interrupts_retry(monkeypatch):
    retry_started = threading.Event()
    source = DeviceCameraSource(0, queue.Queue(1), target_fps=12)
    cap = Capture(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda index: cap)
    wait = source._stop_event.wait

    def on_retry(delay):
        retry_started.set()
        return wait(delay)

    monkeypatch.setattr(source._stop_event, "wait", on_retry)
    try:
        source.start()
        assert retry_started.wait(2)
        assert cap.released and source.is_alive() and not source.connected
        assert "Cannot open camera" in source.last_error
    finally:
        source.stop()
    assert not source.is_alive() and source.get_status()["retry_delay_s"] == 0


@pytest.mark.parametrize("index", [-1, 1.0, True, "0", 2**31])
def test_invalid_device_index(index):
    with pytest.raises(ValueError):
        DeviceCameraSource(index, queue.Queue(1), target_fps=12)


@pytest.mark.parametrize("fps", [0, -1, 1e-300, float("inf"), float("nan"), None, True])
def test_invalid_device_rate(fps):
    with pytest.raises(ValueError):
        DeviceCameraSource(0, queue.Queue(1), target_fps=fps)


def test_device_requires_bounded_queue_and_camera_id():
    with pytest.raises(ValueError, match="bounded"):
        DeviceCameraSource(0, queue.Queue(), target_fps=30)
    with pytest.raises(ValueError, match="camera_id"):
        DeviceCameraSource(0, queue.Queue(2), target_fps=30, camera_id=" ")
