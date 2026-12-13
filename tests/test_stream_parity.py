"""Compare six raw CSV replays through one live ONNX worker with offline RF scores."""

import hashlib
import queue
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from poseguard_product.infer import load_baseline_artifacts
from poseguard_product.poseguard_core import (
    KEYPOINT_SLUG,
    long_pose_csv_to_wide_sequence,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "sample_data"


def _enqueue_clip(frames, path, replay, first_id):
    # The worker must perform its own interpolation inside each window.
    wide, _ = long_pose_csv_to_wide_sequence(pd.read_csv(path), interpolate=False)
    for frame_id, row in enumerate(wide.to_dict("records"), start=first_id):
        points = [
            {"name": k, "x": row[f"{k}_x"], "y": row[f"{k}_y"], "conf": row[f"{k}_conf"]}
            for k in KEYPOINT_SLUG.values()
        ]
        frames.put(
            {
                "camera_id": "csv",
                "frame_id": frame_id,
                "ts_ms": frame_id * 33,
                "replay_id": replay,
                "detected": True,
                "keypoints": points,
            }
        )
    return len(wide)


def test_registered_worker_matches_offline_forest_on_six_raw_clips(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    pytest.importorskip("cv2")
    monkeypatch.syspath_prepend(str(ROOT / "poseguard_backend"))
    from inference_worker import InferenceWorker

    from poseguard_edge.export import export_release
    from poseguard_edge.registry import select
    from train_fallvision_baseline_tqdm import main as train

    source, registry = tmp_path / "training", tmp_path / "models"
    train(
        ["--data_root", str(SAMPLES), "--output_dir", str(source), "--model", "rf", "--no_frame_diagnostics"]
    )
    release = export_release(source, registry, "rf-stream")
    select(registry, release.name)
    digest = hashlib.sha256((release / "model.onnx").read_bytes()).hexdigest()

    reference = load_baseline_artifacts(source / "baseline_bundle.joblib")
    features = pd.read_csv(source / "features.csv", float_precision="round_trip")
    meta = pd.read_csv(source / "window_metadata.csv")
    expected = reference.model.predict_proba(features)[:, 1]
    assert len(expected) == len(meta) == 61

    frames, predictions = queue.Queue(), queue.Queue()
    worker = InferenceWorker(frames, predictions, registry_path=registry, poll_timeout=0.01)
    offsets = []
    frame_count = 0
    clips = meta.groupby("source_file", sort=False)
    assert clips.size().tolist() == [5, 4, 7, 10, 13, 22]
    for replay, (filename, rows) in enumerate(clips):
        # Consecutive sample IDs across clips make replay_id the only boundary.
        offsets.extend((replay, frame_count + i) for i in rows.start_row_index)
        frame_count += _enqueue_clip(frames, SAMPLES / filename, replay, frame_count)

    worker.start()
    try:
        deadline = time.monotonic() + 30
        while frames.unfinished_tasks and worker.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        status = worker.get_status()
        assert not frames.unfinished_tasks, status
    finally:
        worker.stop()

    assert status["last_error"] is None
    assert status["errors_total"] == status["queue_drops"] == 0
    assert status["pose_frames_consumed"] == frame_count
    assert status["feature_service"]["discontinuities"] == 5
    assert status["windows_built"] == status["predictions_emitted"] == predictions.qsize() == 61
    assert status["runtime"] == "onnxruntime"
    assert status["model_version"] == "rf-stream"
    assert status["model_sha256"] == digest

    results = [predictions.get_nowait() for _ in offsets]
    for index, (result, (segment, start)) in enumerate(zip(results, offsets)):
        assert result.replay_id == segment
        assert (result.window_index, result.segment_id) == (index, segment)
        assert (result.start_frame_id, result.end_frame_id, result.n_frames) == (start, start + 29, 30)
        assert (result.model_name, result.feature_count) == ("rf", 153)
        assert (result.runtime, result.model_version, result.model_sha256) == (
            "onnxruntime",
            "rf-stream",
            digest,
        )
        assert result.predicted_label_name == reference.label_map[result.predicted_label]

    live = np.array([r.fall_probability for r in results])
    assert np.max(np.abs(live - expected)) <= 1e-5
    np.testing.assert_array_equal([r.predicted_label for r in results], expected >= 0.50)
    for threshold in (0.50, 0.65):
        np.testing.assert_array_equal(live >= threshold, expected >= threshold)
