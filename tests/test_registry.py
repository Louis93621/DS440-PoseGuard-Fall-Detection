"""Selection, recovery, CLI validation and event provenance across releases."""

import json
import os
from pathlib import Path
import queue
import shutil
import sys

import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poseguard_backend"))
from event_manager import EventManager, SQLiteEventStore
from inference_worker import InferenceWorker
from main import build_app, parse_args
from poseguard_edge import registry
from poseguard_edge.export import export_release
from train_fallvision_baseline_tqdm import main as train

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Registry writers use POSIX directory locks")


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    root = tmp_path_factory.mktemp("releases")
    artifacts = root / "artifacts"
    train(["--data_root", str(ROOT / "sample_data"), "--output_dir", str(artifacts),
           "--model", "logreg", "--no_frame_diagnostics"])
    for version in ("v1", "v2"):
        export_release(artifacts, root / "registry", version)
    return root / "registry"


@pytest.fixture
def models(tmp_path, releases):
    root = shutil.copytree(releases, tmp_path / "models")
    registry.select(root, "v1")
    return root


def worker(root, **kwargs):
    return InferenceWorker(queue.Queue(), queue.Queue(), registry_path=root, **kwargs)


def test_rollback_preserves_live_snapshot_and_is_reversible(models):
    running = worker(models)
    with pytest.raises(ValueError, match="No previous"):
        registry.select(models)
    state = registry.select(models, "v2")
    assert registry.select(models, "v2") == state
    assert state["previous"]["version"] == running.model_version == "v1"
    assert worker(models).model_version == "v2"
    assert registry.select(models)["active"]["sha256"] == running.model_sha256
    assert registry.load_active(models).version == "v1"
    assert registry.select(models) == state


def test_failed_write_preserves_last_good_state(models, monkeypatch):
    before = registry.selection(models)

    def fail(*args):
        raise OSError("write interrupted")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        registry.select(models, "v2")
    assert registry.selection(models) == before
    assert not list(models.glob(".selection-*"))


def test_invalid_candidate_cannot_replace_working_model(models):
    (models / "v2" / "model.onnx").write_bytes(b"corrupted")
    for name in ("v2", "../v2", "absent"):
        with pytest.raises(ValueError):
            registry.select(models, name)
        assert registry.load_active(models).version == "v1"
    with pytest.raises(ValueError, match="override"):
        worker(models, window=1)


def test_corrupt_previous_cannot_replace_newer_model(models):
    registry.select(models, "v2")
    (models / "v1" / "manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        registry.select(models)
    assert registry.load_active(models).version == "v2"


def test_wrong_pin_blocks_start_before_accessing_camera(models):
    state = registry.selection(models)
    state["active"]["sha256"] = "0" * 64
    (models / registry.STATE).write_text(json.dumps(state))
    with pytest.raises(ValueError, match="digest"):
        build_app(camera_index=0, registry_path=str(models))


def test_symlink_and_bad_selection_rejected(models):
    (models / "alias").symlink_to(models / "v2")
    with pytest.raises(ValueError):
        registry.select(models, "alias")
    state = models / registry.STATE
    state.write_text('{"active": null, "previous": null}')
    with pytest.raises(ValueError):
        registry.load_active(models)


def test_event_cannot_combine_different_releases(models, tmp_path):
    store = SQLiteEventStore(tmp_path / "events.db")
    try:
        manager = EventManager(store=store)
        for index, version in enumerate(["v1", "v1", "v2", "v2", "v2"]):
            pin = registry.select(models, version)["active"]
            manager.process_inference({
                "fall_probability": 0.94, "end_ts_ms": 100000 + index * 330,
                "window_index": index, "runtime": "onnxruntime",
                "model_version": version, "model_sha256": pin["sha256"],
            })
            if index < 4:
                assert manager.get_status()["confirmed_events"] == 0
        event, = store.list_events()
        assert event["first_window_index"] == 2
        assert event["metadata"]["runtime"] == "onnxruntime"
        assert event["metadata"]["model_version"] == "v2"
        assert event["metadata"]["model_sha256"] == pin["sha256"]
    finally:
        store.close()


@pytest.mark.parametrize("argv", [
    [], ["--camera-index", "-1"], ["--camera-index", "0", "video.mp4"],
    ["--camera-index", "0", "--preserve-frames"],
    ["video.mp4", "--registry", "models", "--baseline-bundle", "model.joblib"],
])
def test_bad_cli(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_compatible_sources():
    assert parse_args(["--camera-index", "0", "--registry", "models"]).camera_index == 0
    assert parse_args(["video.mp4", "--preserve-frames"]).video_path == "video.mp4"
    with pytest.raises(ValueError, match="exactly one"):
        worker("models", baseline_bundle_path="legacy")
