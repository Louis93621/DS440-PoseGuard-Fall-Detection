"""Per-application inference timings and scrape-time pipeline counters."""

from __future__ import annotations

import math
import re
from collections import Counter
from threading import Lock
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Histogram
from prometheus_client.core import (
    CounterMetricFamily,
    GaugeMetricFamily,
    InfoMetricFamily,
)

if TYPE_CHECKING:
    from backend_api import BackendState

# Include sub-millisecond CPU inference and the long tail of a backed-up replay.
_COMPUTE_BUCKETS = (
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2,
)
_AGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)


def model_summary(status: dict | None) -> dict:
    """Allowlist stable model metadata. Never copy arbitrary worker status fields."""
    if status is None:
        return {"enabled": False}
    metadata = {}
    for field in ("model_name", "model_version", "runtime"):
        value = str(status.get(field) or "")
        metadata[field] = (
            value
            if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,95}", value)
            else "unknown"
        )
    digest = str(status.get("model_sha256") or "")
    metadata["model_sha256"] = (
        digest.lower() if re.fullmatch(r"[a-fA-F0-9]{64}", digest) else None
    )
    feature_service = status.get("feature_service") or {}

    def numeric(value):
        return (
            value if isinstance(value, (int, float)) and math.isfinite(value) else None
        )

    return {
        "enabled": True,
        **metadata,
        "threshold": numeric(status.get("threshold")),
        "feature_count": numeric(status.get("feature_count")),
        "feature_service": {
            field: numeric(feature_service.get(field))
            for field in ("window", "stride", "conf_threshold")
        },
    }


class PipelineTelemetry:
    """Keep timing observations in the worker thread, read existing totals at scrape time."""

    def __init__(self, state: BackendState) -> None:
        self.state = state
        self.registry = CollectorRegistry()
        self.model = Histogram(
            "poseguard_model_seconds",
            "Model execution per successful prediction.",
            buckets=_COMPUTE_BUCKETS,
            registry=self.registry,
        )
        self.feature = Histogram(
            "poseguard_feature_seconds",
            "Feature preparation per successful prediction.",
            buckets=_COMPUTE_BUCKETS,
            registry=self.registry,
        )
        self.frame_age = Histogram(
            "poseguard_frame_age_seconds",
            "Age of newest source frame at inference completion.",
            buckets=_AGE_BUCKETS,
            registry=self.registry,
        )
        self._errors = Counter(pose_bridge=0, inference_bridge=0, telemetry=0)
        self._lock = Lock()
        self.registry.register(self)

    def record_error(self, stage: str) -> None:
        with self._lock:
            self._errors[stage] += 1

    def observe_inference(
        self, model_seconds: float, frame_age_seconds: float, feature_seconds: float
    ) -> None:
        if not all(
            math.isfinite(t) and t >= 0
            for t in (model_seconds, frame_age_seconds, feature_seconds)
        ):
            self.record_error("telemetry")
            return
        self.model.observe(model_seconds)
        self.frame_age.observe(frame_age_seconds)
        self.feature.observe(feature_seconds)

    def collect(self):
        # CounterMetricFamily exposes absolute worker totals. Scraping twice cannot
        # double count drops, including those that occurred before the first scrape.
        state = self.state
        camera = state.camera_source.get_status() if state.camera_source else {}
        poses = state.pose_worker.get_status() if state.pose_worker else {}
        inference = (
            state.inference_worker.get_status() if state.inference_worker else {}
        )
        alerts = state.alert_service.get_status() if state.alert_service else {}
        feature = inference.get("feature_service", {})

        yield GaugeMetricFamily(
            "poseguard_ready",
            "Pipeline satisfies /health/ready.",
            value=int(state.ready()),
        )
        yield GaugeMetricFamily(
            "poseguard_inference_ready",
            "Inference worker is healthy with recent predictions.",
            value=int(state.inference_ready()),
        )
        workers = GaugeMetricFamily(
            "poseguard_worker_up", "Worker thread is alive.", labels=["stage"]
        )
        for name, worker in (
            ("camera", camera),
            ("pose", poses),
            ("inference", inference),
            ("alerts", alerts),
        ):
            if worker:
                workers.add_metric([name], int(bool(worker.get("alive"))))
        yield workers

        if camera:
            yield GaugeMetricFamily(
                "poseguard_camera_connected",
                "Camera or replay source reports a working connection.",
                value=int(bool(camera.get("connected"))),
            )
            frames = CounterMetricFamily(
                "poseguard_frames",
                "Frames emitted or intentionally skipped by the sampler.",
                labels=["outcome"],
            )
            for outcome in ("emitted", "skipped"):
                frames.add_metric([outcome], camera.get(f"frames_{outcome}", 0))
            yield frames

        depth = GaugeMetricFamily(
            "poseguard_queue_depth", "Items waiting for processing.", labels=["queue"]
        )
        capacity = GaugeMetricFamily(
            "poseguard_queue_capacity",
            "Maximum items in a bounded queue.",
            labels=["queue"],
        )
        drops = CounterMetricFamily(
            "poseguard_queue_drops",
            "Evicted frames, poses or results, or rejected alerts.",
            labels=["queue"],
        )
        for name, channel, total in (
            ("frames", state.input_frame_queue, camera.get("queue_drops", 0)),
            ("poses", state.output_pose_queue, poses.get("queue_drops", 0)),
            (
                "inference_input",
                state.inference_input_queue,
                state.inference_input_drops,
            ),
            (
                "inference_output",
                state.inference_output_queue,
                inference.get("queue_drops", 0),
            ),
        ):
            if channel is None:
                continue
            depth.add_metric([name], channel.qsize())
            if channel.maxsize > 0:
                capacity.add_metric([name], channel.maxsize)
            drops.add_metric([name], total)
        if alerts:
            drops.add_metric(["alerts"], alerts.get("queue_drops", 0))
        yield depth
        yield capacity
        yield drops

        errors = CounterMetricFamily(
            "poseguard_errors", "Processing and delivery errors.", labels=["stage"]
        )
        with self._lock:
            for stage, count in self._errors.items():
                errors.add_metric([stage], count)
        if "failures" in camera:
            errors.add_metric(["camera"], camera["failures"])
        if alerts:
            errors.add_metric(["alerts"], alerts.get("alerts_failed", 0))
        if inference:
            errors.add_metric(["inference"], inference.get("errors_total", 0))
        yield errors

        if inference:
            yield CounterMetricFamily(
                "poseguard_predictions",
                "Completed inference windows.",
                value=inference.get("predictions_emitted", 0),
            )
            yield CounterMetricFamily(
                "poseguard_discontinuities",
                "Window resets at gaps or replay boundaries.",
                value=feature.get("discontinuities", 0),
            )
            info = model_summary(inference)
            yield InfoMetricFamily(
                "poseguard_model",
                "Loaded model identity.",
                value={
                    key: info[key] or "unknown"
                    for key in (
                        "model_name",
                        "model_version",
                        "model_sha256",
                        "runtime",
                    )
                },
            )
