"""Checks for source pairing, CPU conversion, numeric parity and publication."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from poseguard_edge import export, runtime
from train_fallvision_baseline_tqdm import main as train


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("onnx")
    result = {}
    for name in ("rf", "logreg"):
        source = root / f"source-{name}"
        train(["--data_root", str(ROOT / "sample_data"), "--output_dir", str(source),
               "--model", name, "--no_frame_diagnostics"])
        result[name] = source, export.export_release(source, root / "registry", f"{name}-v1")
    return result


@pytest.fixture
def copy_release(built, tmp_path):
    _, release = built["rf"]
    return shutil.copytree(release, tmp_path / release.name)


@pytest.mark.parametrize("name", ["rf", "logreg"])
def test_export_matches_selected_pipeline_on_every_window(built, name):
    source, folder = built[name]
    assert {p.name for p in folder.iterdir()} == {"manifest.json", "model.onnx"}
    release = runtime.load_release(folder)
    bundle = source / "baseline_bundle.joblib"
    assert release.source_sha256 == hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert release.sha256 == hashlib.sha256((folder / "model.onnx").read_bytes()).hexdigest()
    assert release.parity["features_sha256"] == hashlib.sha256((source / "features.csv").read_bytes()).hexdigest()
    assert release.parity["decision_mismatches"] == 0
    assert release.parity["n_rows"] == 61
    assert release.model_name == name
    assert release.label_map == {0: "no_fall", 1: "fall"}
    assert release.config["window_local"] is True
    rows = pd.read_csv(source / "features.csv")
    expected = joblib.load(bundle)["model"].predict_proba(rows)
    actual = release.model.predict_proba(rows)
    assert actual.dtype == np.float32 and actual.shape == (61, 2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(actual[:, 1] >= 0.5, expected[:, 1] >= 0.5)
    np.testing.assert_allclose(release.model.predict_proba(rows.head(1)), expected[:1], rtol=0, atol=1e-5)


def test_inference_without_training_stack(built):
    _, release = built["rf"]
    subprocess.run([
        sys.executable, "-c",
        "import sys; from poseguard_edge.runtime import load_release; "
        "load_release(sys.argv[1]); "
        "assert not set(sys.modules).intersection({'joblib','sklearn','skl2onnx'})",
        str(release),
    ], cwd=ROOT, check=True)


@pytest.mark.parametrize("version", ["", "../x", "a..b", "v/2", ".stage", "x.", "x" * 65])
def test_bad_version_never_creates_a_registry(tmp_path, version):
    with pytest.raises(ValueError, match="version"):
        export.export_release(tmp_path, tmp_path / "registry", version)
    assert not (tmp_path / "registry").exists()


def test_release_is_immutable_and_stage_cleanup_survives_failure(built, monkeypatch, tmp_path):
    source, folder = built["rf"]
    before = (folder / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        export.export_release(source, folder.parent, folder.name)
    assert before == (folder / "manifest.json").read_bytes()

    def reject(path):
        assert (path / "model.onnx").is_file() and (path / "manifest.json").is_file()
        assert not (tmp_path / "new").exists()
        raise ValueError("staging check")

    monkeypatch.setattr(export, "load_release", reject)
    with pytest.raises(ValueError, match="staging check"):
        export.export_release(source, tmp_path, "new")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("probability", [0.4999999, 0.9])
def test_parity_rejects_threshold_flips_and_large_errors(tmp_path, probability):
    class Fixed:
        def __init__(self, prob):
            self.prob = prob

        def predict_proba(self, X):
            return np.array([[1 - self.prob, self.prob]] * len(X))

    csv = tmp_path / "features.csv"
    csv.write_text("x\n1\n")
    with pytest.raises(ValueError, match="Parity gate"):
        export._parity_gate(csv, 1, Fixed(0.5), Fixed(probability))


@pytest.mark.parametrize("field,value", [
    ("schema_version", True), ("version", "other"), ("model_name", "logreg"),
    ("label_map", {"0": "fall", "1": "no_fall"}), ("prediction_threshold", 0.9),
    ("feature_columns", list(reversed(runtime.FEATURE_COLUMNS))),
    ("config.window_local", False), ("config.stride", 0), ("config.window", True),
    ("config.conf_threshold", 1.1), ("config.window", 31), ("config.extra", "ignored"),
    ("parity.decision_mismatches", 1),
])
def test_manifest_tampering_fails_closed(copy_release, field, value):
    path = copy_release / "manifest.json"
    data = json.loads(path.read_text())
    node = data
    for key in field.split(".")[:-1]:
        node = node[key]
    node[field.split(".")[-1]] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        runtime.load_release(copy_release)


def test_swapped_model_rejected_even_if_digest_replaced(copy_release, built):
    graph = copy_release / "model.onnx"
    graph.write_bytes((built["logreg"][1] / "model.onnx").read_bytes())
    with pytest.raises(ValueError, match="SHA-256"):
        runtime.load_release(copy_release)
    path = copy_release / "manifest.json"
    data = json.loads(path.read_text())
    data["sha256"] = hashlib.sha256(graph.read_bytes()).hexdigest()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="contract mismatch"):
        runtime.load_release(copy_release)


@pytest.mark.parametrize("mutation", ["shape", "labels", "type"])
def test_unsupported_graph_rejected_before_inference(copy_release, mutation):
    path = copy_release / "manifest.json"
    meta = json.loads(path.read_text())
    graph_path = copy_release / "model.onnx"
    model = onnx.load(graph_path)
    if mutation == "shape":
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 154
    elif mutation == "labels":
        labels = next(a for a in model.graph.node[-1].attribute if a.name == "classlabels_int64s")
        labels.ints[:] = [1, 0]
    else:
        model.graph.output[1].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    graph_path.write_bytes(model.SerializeToString())
    meta["sha256"] = hashlib.sha256(graph_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ONNX"):
        runtime.load_release(copy_release)


def test_input_validation_and_size_limits(copy_release, built, monkeypatch):
    model = runtime.load_release(copy_release).model
    rows = pd.read_csv(built["rf"][0] / "features.csv")
    for bad in (rows.iloc[:, ::-1], rows.iloc[:0], rows.iloc[:, 1:], rows * np.inf):
        with pytest.raises(ValueError):
            model.predict_proba(bad)
    monkeypatch.setattr(runtime, "MAX_MODEL_BYTES", 3)
    with pytest.raises(ValueError, match="size"):
        runtime.load_release(copy_release)


def test_export_rejects_incomplete_features_and_inconsistent_metadata(built, tmp_path):
    source = shutil.copytree(built["rf"][0], tmp_path / "source")
    registry = tmp_path / "registry"
    features = source / "features.csv"
    pd.read_csv(features).head(1).to_csv(features, index=False)
    with pytest.raises(ValueError, match="Parity gate"):
        export.export_release(source, registry, "first")
    metrics = source / "metrics.json"
    metrics.write_text(json.dumps({**json.loads(metrics.read_text()), "best_model": "logreg"}))
    with pytest.raises(ValueError, match="metrics"):
        export.export_release(source, registry, "second")
    assert not registry.exists()


def test_feature_digest_detects_same_size_table_from_another_run(built, tmp_path):
    source = shutil.copytree(built["rf"][0], tmp_path / "source")
    bundle = source / "baseline_bundle.joblib"
    content = joblib.load(bundle)
    content["features_sha256"] = "0" * 64
    joblib.dump(content, bundle)
    with pytest.raises(ValueError, match="digest mismatch"):
        export.export_release(source, tmp_path / "registry", "wrong-table")
    assert not (tmp_path / "registry").exists()


def test_reject_duplicate_keys_and_symlinks(copy_release):
    path = copy_release / "manifest.json"
    original = path.read_text()
    path.write_text('{"schema_version": 1,' + original[1:])
    with pytest.raises(ValueError, match="Duplicate JSON"):
        runtime.load_release(copy_release)
    target = copy_release.parent / "another.json"
    target.write_text(original)
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(ValueError, match="regular file"):
        runtime.load_release(copy_release)
