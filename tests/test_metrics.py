"""Scrape the ASGI app without a camera, model weights or Prometheus server."""

import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "poseguard_backend"))

from backend_api import BackendState, create_app
from telemetry import model_summary


class Worker:
    connected = True
    observe_inference = None
    last_error = None

    def __init__(self, **status):
        self.status = {"alive": True, **status}

    def is_alive(self):
        return self.status["alive"]

    def get_status(self):
        return {**self.status, "last_error": self.last_error}


def pipeline():
    inference = Worker(
        model_name="rf",
        model_version="2026.1",
        model_sha256="a" * 64,
        runtime="onnxruntime",
        threshold=0.5,
        feature_count=153,
        feature_service={
            "window": 30,
            "stride": 10,
            "conf_threshold": 0.2,
            "discontinuities": 6,
        },
        bundle_path="/private-assets/model.joblib",
        errors_total=3,
        predictions_emitted=8,
        queue_drops=1,
    )
    frames = queue.Queue(maxsize=4)
    frames.put(object())
    state = BackendState(
        camera_source=Worker(
            queue_drops=23,
            failures=3,
            connected=True,
            frames_emitted=52,
            video_path="/private-assets/clip.mp4",
        ),
        pose_worker=Worker(queue_drops=7),
        inference_worker=inference,
        alert_service=Worker(queue_drops=2, alerts_failed=1),
        input_frame_queue=frames,
    )
    state.inference_input_drops = 4
    state.update_pose({"person_id": 1789, "camera_id": "private-camera"})
    app = create_app(
        state,
        queue.Queue(3),
        inference_input_queue=queue.Queue(5),
        inference_output_queue=queue.Queue(6),
    )
    return app, state


def scrape(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "private" not in response.text and "person_id" not in response.text
    samples = [
        sample
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    ]
    assert all(sample.name.startswith("poseguard_") for sample in samples)

    def value(name, **labels):
        found = [
            s.value
            for s in samples
            if s.name == f"poseguard_{name}" and s.labels == labels
        ]
        assert len(found) == 1, (name, labels)
        return found[0]

    return value


def test_model_summary_and_metrics_never_copy_source_or_event_fields():
    app, _ = pipeline()
    with TestClient(app) as client:
        info = client.get("/api/v1/model").json()
        assert info == {
            "enabled": True,
            "model_name": "rf",
            "model_version": "2026.1",
            "runtime": "onnxruntime",
            "model_sha256": "a" * 64,
            "feature_count": 153,
            "threshold": 0.5,
            "feature_service": {"window": 30, "stride": 10, "conf_threshold": 0.2},
        }
        assert (
            scrape(client)(
                "model_info",
                model_name="rf",
                model_version="2026.1",
                runtime="onnxruntime",
                model_sha256="a" * 64,
            )
            == 1
        )

    unsafe = model_summary(
        {
            "model_name": "/private-assets/weights",
            "model_version": "bad\nlabel",
            "model_sha256": "private",
        }
    )
    assert unsafe["model_name"] == unsafe["model_version"] == "unknown"
    assert unsafe["model_sha256"] is None


def test_worker_observations_are_thread_safe_and_app_scoped():
    app, state = pipeline()
    other, _ = pipeline()
    with TestClient(app) as first, TestClient(other) as second:
        observe = state.inference_worker.observe_inference
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: observe(0.002, 0.2, 0.01), range(20)))
        observe(float("nan"), 0.2, 0.1)
        first_metrics = scrape(first)
        assert first_metrics("model_seconds_count") == 20
        assert first_metrics("model_seconds_sum") == pytest.approx(0.04)
        assert first_metrics("frame_age_seconds_bucket", le="0.25") == 20
        assert first_metrics("feature_seconds_sum") == pytest.approx(0.2)
        assert first_metrics("errors_total", stage="telemetry") == 1
        assert scrape(second)("model_seconds_count") == 0
    assert state.inference_worker.observe_inference is None
    assert app.state.pose_bridge_task.done()
    assert app.state.inference_bridge_task.done()
    assert not state.ready()


def test_queue_drops_and_errors_are_absolute_totals_across_scrapes():
    app, state = pipeline()
    with TestClient(app) as client:
        for _ in range(2):
            metrics = scrape(client)
            assert metrics("camera_connected") == 1
            assert metrics("frames_total", outcome="emitted") == 52
            assert metrics("errors_total", stage="camera") == 3
            assert metrics("queue_depth", queue="frames") == 1
            assert metrics("queue_capacity", queue="frames") == 4
            for name, count in {
                "frames": 23,
                "poses": 7,
                "inference_input": 4,
                "inference_output": 1,
                "alerts": 2,
            }.items():
                assert metrics("queue_drops_total", queue=name) == count
            assert metrics("errors_total", stage="inference") == 3
            assert metrics("errors_total", stage="alerts") == 1
            assert metrics("predictions_total") == 8
            assert metrics("discontinuities_total") == 6
        state.camera_source.status["queue_drops"] += 5
        assert scrape(client)("queue_drops_total", queue="frames") == 28


def test_readiness_tracks_startup_failures_staleness_and_pose_only_mode():
    app, state = pipeline()
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 503
        assert scrape(client)("ready") == 0
        state.update_inference({"window_index": 0})
        assert client.get("/health/ready").status_code == 200
        assert scrape(client)("ready") == 1
        state.inference_worker.last_error = "private-error-details"
        assert scrape(client)("inference_ready") == 0
        state.inference_worker.last_error = None
        state.last_inference_received_at_ms -= 11000
        assert client.get("/health/ready").status_code == 503

    state = BackendState(camera_source=Worker(), pose_worker=Worker())
    state.update_pose({})
    with TestClient(create_app(state, queue.Queue())) as client:
        assert client.get("/api/v1/model").json() == {"enabled": False}
        assert client.get("/health/ready").status_code == 200
        assert scrape(client)("inference_ready") == 0
        assert "poseguard_model_info" not in client.get("/metrics").text


def test_invalid_bridge_payload_is_counted_without_exporting_the_exception():
    app, state = pipeline()
    with TestClient(app) as client:
        state.output_pose_queue.put(object())
        deadline = time.monotonic() + 3
        while state.last_error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state.last_error
        assert scrape(client)("errors_total", stage="pose_bridge") == 1
        assert state.last_error not in client.get("/metrics").text


def test_shutdown_releases_queue_consumers_and_requires_fresh_output():
    app, state = pipeline()
    original = object()
    state.inference_worker.observe_inference = original
    with TestClient(app):
        state.output_pose_queue.put({"frame_id": 42})
        state.inference_output_queue.put({"window_index": 1})
        deadline = time.monotonic() + 3
        while not state.ready() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert state.ready()
    assert state.output_pose_queue.unfinished_tasks == 0
    assert state.inference_output_queue.unfinished_tasks == 0
    assert state.inference_worker.observe_inference is original
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 503
        assert not state.inference_ready()


def test_operational_pages_discourage_indexing_and_caching():
    dashboard = Path(__file__).resolve().parents[1] / "poseguard_backend" / "reviewer_dashboard"
    app = create_app(BackendState(), queue.Queue(), reviewer_dashboard_dir=str(dashboard))
    with TestClient(app) as client:
        for route in ("/reviewer/", "/api/v1/status", "/api/v1/model", "/health/ready", "/metrics"):
            response = client.get(route)
            assert response.headers["X-Robots-Tag"] == "noindex, nofollow"
            assert response.headers["Referrer-Policy"] == "no-referrer"
            if route != "/reviewer/":
                assert response.headers["Cache-Control"] == "no-store"
