"""Replay, window and alert invariants, independent of the external checkpoint."""

import queue
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "poseguard_backend"))

from poseguard_product.poseguard_core import build_sequence_windows_from_csv

from alert_service import AlertService
from backend_api import BackendState, create_app
from camera_source import MP4CameraSource, put_latest
from event_manager import EventManager, SQLiteEventStore
from feature_service import (
    KEYPOINTS,
    SlidingWindowFeatureService,
    align_feature_columns,
)
from inference_worker import InferenceWorker

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "sample_data" / "Fall" / "Bed" / "B_D_0001.mp4"


@pytest.mark.parametrize("fps, count", [(12, 36), (60, 90)])
def test_real_mp4_sampling_keeps_native_duration(monkeypatch, fps, count):
    frames = queue.Queue()
    source = MP4CameraSource(
        CLIP, frames, target_fps=fps, loop=False, resize_to=(16, 16)
    )
    # Use the actual decoder but bypass the wall-clock pacing.
    monkeypatch.setattr(source._stop_event, "wait", lambda _: False)
    source._run()
    assert source.last_error is None
    assert source.get_status()["last_pass_emitted"] == count
    packets = [frames.get_nowait() for _ in range(count)]
    assert frames.empty()
    assert packets[0].source_fps == min(fps, 30)
    if fps == 12:
        assert [p.raw_frame_index for p in packets[:5]] == [1, 4, 6, 9, 11]


@pytest.mark.parametrize("fps", [float("nan"), 0, -0.1])
def test_invalid_rate(fps):
    with pytest.raises(ValueError):
        MP4CameraSource(CLIP, queue.Queue(), target_fps=fps)


def test_queue_eviction_accounts_for_the_actual_drop():
    q = queue.Queue(1)
    assert put_latest(q, "old") == 0
    assert put_latest(q, "new") == 1
    assert q.get_nowait() == "new"
    q.task_done()
    assert q.unfinished_tasks == 0


def pose(index, replay=0, detected=True):
    points = [
        {"name": name, "x": k, "y": k + index, "conf": 0.9}
        for k, name in enumerate(KEYPOINTS)
    ]
    return {
        "frame_id": index,
        "ts_ms": index * 33,
        "camera_id": "A",
        "replay_id": replay,
        "detected": detected,
        "keypoints": points if detected else [],
    }


def test_no_window_crosses_a_rewind_or_dropped_frame():
    service = SlidingWindowFeatureService(window=3, stride=1)
    for i in (0, 1):
        assert service.push(pose(i)) is None
    for i in (2, 3, 5, 6):
        assert service.push(pose(i, replay=1)) is None
    packet = service.push(pose(7, replay=1))
    assert (packet.start_frame_id, packet.end_frame_id, packet.segment_id) == (5, 7, 2)
    assert service.get_status()["discontinuities"] == 2


def test_empty_room_is_not_classified():
    service = SlidingWindowFeatureService(window=3, stride=1)
    for i in range(5):
        assert service.push(pose(i, detected=False)) is None
    assert service.get_status()["windows_without_pose"] == 3
    assert service.get_status()["rows_with_missing_points"] == 5


def test_window_features_match_training_on_real_skeletons():
    wide, _, offline, _ = build_sequence_windows_from_csv(
        CLIP.with_name("B_D_0001_keypoints.csv"),
        window=30,
        stride=10,
        window_local=True,
    )
    service = SlidingWindowFeatureService(window=30, stride=10)
    live = []
    for i, row in wide.iterrows():
        frame = pose(i)
        frame["keypoints"] = [
            {
                "name": name,
                "x": row[name + "_x"],
                "y": row[name + "_y"],
                "conf": row[name + "_conf"],
            }
            for name in KEYPOINTS
        ]
        packet = service.push(frame)
        if packet is not None:
            live.append(packet.feature_vector)
    assert len(live) == len(offline) == 5
    pd.testing.assert_frame_equal(pd.DataFrame(live), offline)


def test_missing_features_and_single_class_models_are_rejected():
    with pytest.raises(ValueError, match="schema"):
        align_feature_columns(pd.DataFrame([{"a": 1}]), ["b"])
    model = SimpleNamespace(classes_=[0], predict_proba=lambda _: [[1.0]])
    worker = SimpleNamespace(artifacts=SimpleNamespace(model=model))
    with pytest.raises(ValueError, match="classes"):
        InferenceWorker._predict_probability(worker, pd.DataFrame())


@pytest.fixture
def manager(tmp_path):
    store = SQLiteEventStore(tmp_path / "events.db")
    try:
        yield EventManager(store=store)
    finally:
        store.close()


def prediction(i, probability=0.8, segment=0):
    return {
        "window_index": i,
        "end_ts_ms": i * 100 + 1000,
        "segment_id": segment,
        "camera_id": "camera",
        "fall_probability": probability,
    }


def test_rewind_and_duplicate_predictions_cannot_confirm(manager):
    first = manager.process_inference(prediction(0))[0].event
    assert manager.acknowledge_event(first["event_id"]) is None
    assert manager.dismiss_event(first["event_id"]) is None
    assert manager.process_inference(prediction(0)) == []
    manager.process_inference(prediction(1))
    transitions = manager.process_inference(prediction(2, segment=1))
    assert [t.transition for t in transitions] == ["reset", "entered_suspected"]
    assert manager.get_status()["stale_windows"] == 1
    assert manager.list_events() == []


def test_interrupted_positive_run_does_not_confirm(manager):
    for i, p in enumerate([0.9, 0.8, 0.1, 0.8, 0.7]):
        manager.process_inference(prediction(i, p))
    assert manager.list_events() == []
    assert manager.process_inference(prediction(5))[0].should_notify


def test_gap_closes_persisted_event_and_keeps_cooldown(manager):
    for i in range(3):
        manager.process_inference(prediction(i))
    event = manager.list_events()[0]
    assert not event["notified"]
    (transition,) = manager.process_inference(prediction(50))
    assert transition.transition == "closed" and transition.persisted
    manager.acknowledge_event(event["event_id"])
    manager.mark_notified(event["event_id"])
    stored = manager.list_events()[0]
    assert stored["notified"] and stored["closed_at_ts_ms"] == 6000
    assert stored["ack_status"] == "ACKNOWLEDGED"
    assert manager.get_status()["last_confirmed_event"] == stored
    assert manager.process_inference(prediction(51)) == []


def test_failed_notification_does_not_mark_event_sent(tmp_path, manager):
    for i in range(3):
        (transition,) = manager.process_inference(prediction(i))
    alerts = AlertService(log_path=tmp_path, on_sent=manager.mark_notified)
    alerts.enqueue_event(transition.event, transition.to_dict())
    alerts.start()
    alerts.stop()
    assert alerts.get_status()["alerts_failed"] == 1
    assert not manager.list_events()[0]["notified"]


def test_fastapi_bridge_persists_only_one_notification(tmp_path, manager):
    alerts = AlertService(
        log_path=tmp_path / "alerts.jsonl", on_sent=manager.mark_notified
    )
    state = BackendState(event_manager=manager, alert_service=alerts)
    results = queue.Queue()
    app = create_app(
        state,
        queue.Queue(),
        inference_output_queue=results,
        event_manager=manager,
        alert_service=alerts,
    )
    alerts.start()
    try:
        with TestClient(app) as client:
            for i in range(5):
                results.put(prediction(i))
            deadline = time.monotonic() + 3
            while (
                alerts.get_status()["alerts_sent"] == 0 and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            events = client.get("/api/v1/events").json()
            assert events["count"] == 1 and events["items"][0]["notified"]
            event_id = events["items"][0]["event_id"]
            assert client.get("/api/v1/status").json()["latest_event"]["notified"]
            ack = client.post(f"/api/v1/events/{event_id}/ack").json()
            assert ack["ack_status"] == "ACKNOWLEDGED"
    finally:
        alerts.stop()
    assert len((tmp_path / "alerts.jsonl").read_text().splitlines()) == 1


def test_replay_backpressure_preserves_oldest_frame_and_can_stop(monkeypatch):
    frames = queue.Queue(1)
    frames.put("busy")
    source = MP4CameraSource(CLIP, frames, target_fps=30, preserve_frames=True)
    monkeypatch.setattr(source._stop_event, "wait", lambda _: False)
    source.start()
    try:
        deadline = time.monotonic() + 3
        while source.get_status()["frames_read"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert source.get_status()["frames_read"] >= 1
        assert frames.get_nowait() == "busy"
        assert frames.get(timeout=2).frame_id == 0
    finally:
        source.stop()
    assert not source.is_alive()
    assert source.get_status()["queue_drops"] == 0
