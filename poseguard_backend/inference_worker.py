from __future__ import annotations

import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from camera_source import put_latest
from feature_service import (
    SlidingWindowFeatureService,
    WindowPacket,
    align_feature_columns,
)
from poseguard_product.infer import load_baseline_artifacts, predict_positive_class_probabilities


@dataclass
class BaselineBundleArtifacts:
    bundle_path: str
    model_name: str
    model: Any
    feature_columns: List[str]
    config: Dict[str, Any]
    label_map: Dict[int, str]
    metrics_summary: Dict[str, Any]


@dataclass
class InferenceResult:
    ts_ms: int
    camera_id: str
    person_id: int
    window_index: int
    start_ts_ms: int
    end_ts_ms: int
    start_frame_id: int
    end_frame_id: int
    n_frames: int
    source_fps: float
    detected_ratio: float
    mean_pose_conf: float
    model_name: str
    feature_count: int
    fall_probability: float
    predicted_label: int
    predicted_label_name: str
    threshold: float
    segment_id: int = 0
    replay_id: int = 0
    runtime: str = "sklearn"
    model_version: str = "unversioned"
    model_sha256: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InferenceWorkerStats:
    pose_frames_consumed: int = 0
    windows_built: int = 0
    predictions_emitted: int = 0
    queue_drops: int = 0
    errors_total: int = 0
    last_feature_ms: Optional[float] = None
    last_probability: Optional[float] = None
    last_model_ms: Optional[float] = None
    last_frame_age_ms: Optional[int] = None
    last_predicted_label: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


def load_baseline_bundle(bundle_path: str | Path) -> BaselineBundleArtifacts:
    bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"baseline bundle not found: {bundle_path}")

    artifacts = load_baseline_artifacts(bundle_path)
    return BaselineBundleArtifacts(bundle_path=str(bundle_path), **vars(artifacts))


class InferenceWorker:
    """Consume PoseFrames, build sliding windows, and emit fall probabilities."""

    def __init__(
        self,
        input_queue: queue.Queue,
        output_queue: queue.Queue,
        *,
        baseline_bundle_path: str | Path | None = None,
        registry_path: str | Path | None = None,
        threshold: float = 0.50,
        window: Optional[int] = None,
        stride: Optional[int] = None,
        conf_threshold: Optional[float] = None,
        poll_timeout: float = 0.2,
    ) -> None:
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.threshold = float(threshold)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.poll_timeout = float(poll_timeout)
        self.observe_inference: Callable[[float, float, float], None] | None = None
        if (registry_path is None) == (baseline_bundle_path is None):
            raise ValueError("Choose exactly one registry or baseline bundle")
        if registry_path is not None:
            from poseguard_edge.registry import load_active

            self.artifacts = load_active(Path(registry_path))
            self.runtime = "onnxruntime"
            self.model_version = self.artifacts.version
            self.model_sha256 = self.artifacts.sha256
            for key, value in (("window", window), ("stride", stride), ("conf_threshold", conf_threshold)):
                if value is not None and value != self.artifacts.config[key]:
                    raise ValueError(f"Cannot override release setting {key}")
        else:
            self.artifacts = load_baseline_bundle(baseline_bundle_path)
            self.runtime = "sklearn"
            self.model_version = "unversioned"
            self.model_sha256 = ""

        bundle_cfg = self.artifacts.config
        self.feature_service = SlidingWindowFeatureService(
            window=int(window if window is not None else bundle_cfg.get("window", 30)),
            stride=int(stride if stride is not None else bundle_cfg.get("stride", 10)),
            conf_threshold=float(conf_threshold if conf_threshold is not None else bundle_cfg.get("conf_threshold", 0.20)),
        )

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None
        self._stats = InferenceWorkerStats()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="InferenceWorker",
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
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def _set_error(self, message: Optional[str]) -> None:
        with self._lock:
            self._last_error = message

    def get_status(self) -> dict:
        with self._lock:
            return {
                "alive": self.is_alive(),
                "model_name": self.artifacts.model_name,
                "runtime": self.runtime,
                "model_version": self.model_version,
                "model_sha256": self.model_sha256,
                "feature_count": len(self.artifacts.feature_columns),
                "bundle_path": getattr(self.artifacts, "bundle_path", None),
                "threshold": self.threshold,
                "last_error": self._last_error,
                "feature_service": self.feature_service.get_status(),
                **self._stats.to_dict(),
            }

    def _predict_probability(self, aligned_features: pd.DataFrame) -> float:
        return float(predict_positive_class_probabilities(self.artifacts.model, aligned_features)[0])

    def _build_result(self, window_packet: WindowPacket, fall_probability: float) -> InferenceResult:
        if not 0.0 <= fall_probability <= 1.0:
            raise ValueError("Invalid fall probability")
        predicted_label = 1 if fall_probability >= self.threshold else 0
        predicted_label_name = self.artifacts.label_map.get(predicted_label, str(predicted_label))

        return InferenceResult(
            ts_ms=int(window_packet.ts_ms),
            camera_id=window_packet.camera_id,
            person_id=window_packet.person_id,
            window_index=window_packet.window_index,
            start_ts_ms=window_packet.start_ts_ms,
            end_ts_ms=window_packet.end_ts_ms,
            start_frame_id=window_packet.start_frame_id,
            end_frame_id=window_packet.end_frame_id,
            n_frames=window_packet.n_frames,
            source_fps=window_packet.source_fps,
            detected_ratio=window_packet.detected_ratio,
            mean_pose_conf=window_packet.mean_pose_conf,
            model_name=self.artifacts.model_name,
            feature_count=len(self.artifacts.feature_columns),
            fall_probability=float(fall_probability),
            predicted_label=int(predicted_label),
            predicted_label_name=predicted_label_name,
            threshold=self.threshold,
            segment_id=window_packet.segment_id,
            replay_id=window_packet.replay_id,
            runtime=self.runtime,
            model_version=self.model_version,
            model_sha256=self.model_sha256,
        )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                pose_frame = self.input_queue.get(timeout=self.poll_timeout)
            except queue.Empty:
                continue

            try:
                self._stats.pose_frames_consumed += 1
                feature_start = time.perf_counter()
                window_packet = self.feature_service.push(pose_frame)
                if window_packet is None:
                    continue

                self._stats.windows_built += 1
                feature_df = pd.DataFrame([window_packet.feature_vector])
                aligned = align_feature_columns(feature_df, self.artifacts.feature_columns)
                started = time.perf_counter()
                fall_probability = self._predict_probability(aligned)
                model_seconds = time.perf_counter() - started
                feature_seconds = started - feature_start
                self._stats.last_feature_ms = round(feature_seconds * 1000, 3)
                self._stats.last_model_ms = round(model_seconds * 1000, 3)
                self._stats.last_frame_age_ms = max(0, int(time.time() * 1000) - window_packet.ts_ms)
                result = self._build_result(window_packet, fall_probability)

                self._stats.queue_drops += put_latest(self.output_queue, result)
                self._stats.predictions_emitted += 1
                self._stats.last_probability = float(result.fall_probability)
                self._stats.last_predicted_label = int(result.predicted_label)
                self._set_error(None)
                observer = self.observe_inference
                if observer is not None:
                    observer(model_seconds, self._stats.last_frame_age_ms / 1000, feature_seconds)
            except Exception as exc:
                self._stats.errors_total += 1
                self._set_error(str(exc))
            finally:
                self.input_queue.task_done()
