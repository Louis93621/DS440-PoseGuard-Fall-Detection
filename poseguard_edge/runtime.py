"""Load a versioned, self-contained PoseGuard classifier for CPU inference."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd


SCHEMA_VERSION = 1
MAX_MODEL_BYTES = 64 * 1024**2
MAX_MANIFEST_BYTES = 256 * 1024
MAX_BATCH = 65536
TOLERANCE = 1e-5
LABEL_MAP = {"0": "no_fall", "1": "fall"}
METADATA_KEY = "poseguard.contract.sha256"

# Version 1 is pinned independently of the installed feature extractor. A
# feature rename or reorder requires an explicit contract change and re-export.
_SERIES = (
    "centroid_y_n", "hip_y_n", "shoulder_y_n", "width_n", "height_n",
    "aspect", "mean_conf", "confident_ratio", "torso_horizontalness",
    "torso_len_n", "hip_to_ankle_n", "shoulder_to_hip_n", "collapse",
    "centroid_y_n_diff", "hip_y_n_diff", "height_n_diff",
    "torso_horizontalness_diff", "collapse_diff", "centroid_speed",
)
_STATS = ("mean", "std", "min", "max", "range", "first", "last", "delta")
FEATURE_COLUMNS = tuple(f"{series}_{stat}" for series in _SERIES for stat in _STATS) + ("n_frames",)


def validate_version(version: str) -> str:
    if (not isinstance(version, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version)
            or ".." in version or version.endswith(".")):
        raise ValueError("Invalid release version")
    return version


def read_bytes(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    size = path.stat().st_size
    if not 0 < size <= limit:
        raise ValueError(f"Invalid file size for {path.name}")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size:
        raise ValueError(f"File changed while reading {path.name}")
    return data


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def contract_digest(manifest: dict) -> str:
    """Bind the graph to every manifest field except the graph's own hash."""
    data = {k: v for k, v in manifest.items() if k != "sha256"}
    return sha256(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _keys(obj, expected: set[str], name: str):
    if not isinstance(obj, dict) or set(obj) != expected:
        raise ValueError(f"Missing or unexpected {name} fields")


def _number(value, minimum, maximum):
    return type(value) in (int, float) and minimum <= value <= maximum and math.isfinite(value)


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def validate_contract(data: dict):
    """Validate the prediction contract shared by the exporter and runtime."""
    if type(data["schema_version"]) is not int or data["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported release schema version")
    validate_version(data["version"])
    if data["model_name"] not in ("rf", "logreg") or data["label_map"] != LABEL_MAP:
        raise ValueError("Unsupported classifier or label map")
    if data["feature_columns"] != list(FEATURE_COLUMNS):
        raise ValueError("Expected the ordered 153-feature PoseGuard schema")
    if not _digest(data["source_sha256"]) or not isinstance(data["metrics_summary"], dict):
        raise ValueError("Invalid source digest or metrics")
    cfg = data["config"]
    _keys(cfg, {"window", "stride", "conf_threshold", "window_local"}, "config")
    if (cfg["window_local"] is not True
            or any(type(cfg[k]) is not int or not 1 <= cfg[k] <= 4096 for k in ("window", "stride"))
            or not _number(cfg["conf_threshold"], 0, 1)):
        raise ValueError("Invalid window-local feature configuration")


def _validate_manifest(data: dict):
    _keys(data, {
        "schema_version", "version", "model_name", "feature_columns", "config",
        "label_map", "metrics_summary", "source_sha256", "sha256", "parity",
    }, "manifest")
    validate_contract(data)
    parity = data["parity"]
    _keys(parity, {"n_rows", "max_abs_error", "tolerance", "decision_mismatches", "features_sha256"}, "parity")
    if (not _digest(data["sha256"]) or not _digest(parity["features_sha256"])
            or type(parity["n_rows"]) is not int or parity["n_rows"] < 1
            or type(parity["decision_mismatches"]) is not int or parity["decision_mismatches"] != 0
            or parity["tolerance"] != TOLERANCE
            or not _number(parity["max_abs_error"], 0, TOLERANCE)):
        raise ValueError("Invalid release digest or failed parity gate")


def _check_graph(blob: bytes, manifest: dict):
    import onnx
    from google.protobuf.message import DecodeError

    try:
        model = onnx.load_model_from_string(blob)
    except DecodeError as exc:
        raise ValueError("Invalid ONNX protobuf") from exc
    metadata = [(item.key, item.value) for item in model.metadata_props]
    if metadata != [(METADATA_KEY, contract_digest(manifest))]:
        raise ValueError("Graph and manifest contract mismatch")
    graph = model.graph
    if (model.ir_version != 8 or model.functions or model.training_info or graph.initializer or graph.sparse_initializer
            or {(item.domain, item.version) for item in model.opset_import} != {("", 17), ("ai.onnx.ml", 1)}):
        raise ValueError("Unsupported ONNX graph or opset")

    def tensor_spec(value):
        tensor = value.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim]
        return value.name, tensor.elem_type, shape

    if ([tensor_spec(v) for v in graph.input] != [("features", onnx.TensorProto.FLOAT, [None, 153])]
            or [tensor_spec(v) for v in graph.output] != [
                ("label", onnx.TensorProto.INT64, [None]),
                ("probabilities", onnx.TensorProto.FLOAT, [None, 2]),
            ]):
        raise ValueError("Unexpected ONNX input or output type or shape")

    is_rf = manifest["model_name"] == "rf"
    ops = ["Imputer", "TreeEnsembleClassifier"] if is_rf else ["Imputer", "Scaler", "LinearClassifier"]
    if [node.op_type for node in graph.node] != ops:
        raise ValueError("Unexpected ONNX pipeline")
    previous = "features"
    for node in graph.node:
        if node.domain != "ai.onnx.ml" or list(node.input) != [previous] or not node.output:
            raise ValueError("Invalid ONNX operator or connectivity")
        previous = node.output[0]
    classifier = graph.node[-1]
    attrs = {a.name: a for a in classifier.attribute}
    key = "classlabels_int64s" if is_rf else "classlabels_ints"
    transform = b"NONE" if is_rf else b"LOGISTIC"
    if (list(classifier.output) != ["label", "probabilities"]
            or key not in attrs or list(attrs[key].ints) != [0, 1]
            or "classlabels_strings" in attrs or "post_transform" not in attrs
            or attrs["post_transform"].s != transform):
        raise ValueError("Unexpected ONNX class order or probability transform")
    try:
        onnx.checker.check_model(model)
    except onnx.checker.ValidationError as exc:
        raise ValueError("Invalid ONNX graph") from exc


class OnnxClassifier:
    """Dense, two-column predict_proba adapter with deterministic CPU settings."""

    classes_ = (0, 1)

    def __init__(self, blob: bytes):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            self._session = ort.InferenceSession(blob, sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError("Cannot create the CPU ONNX session") from exc
        inputs = [(v.name, v.type, v.shape) for v in self._session.get_inputs()]
        outputs = [(v.name, v.type, v.shape) for v in self._session.get_outputs()]
        if (inputs != [("features", "tensor(float)", [None, len(FEATURE_COLUMNS)])]
                or outputs != [("label", "tensor(int64)", [None]), ("probabilities", "tensor(float)", [None, 2])]):
            raise ValueError("Invalid ONNX input or output contract")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame) or tuple(X.columns) != FEATURE_COLUMNS:
            raise ValueError("Expected a DataFrame with the exact ordered PoseGuard features")
        if not 1 <= len(X) <= MAX_BATCH:
            raise ValueError(f"Expected a batch of 1 to {MAX_BATCH} rows")
        if any(dtype.kind not in "iuf" for dtype in X.dtypes):
            raise ValueError("Expected numeric feature columns")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
        if not np.isfinite(values).all():
            raise ValueError("Features must be finite in float32")
        probs, = self._session.run(["probabilities"], {"features": values})
        if (probs.shape != (len(X), 2) or not np.isfinite(probs).all()
                or probs.min() < -TOLERANCE or probs.max() > 1 + TOLERANCE
                or not np.allclose(probs.sum(axis=1), 1.0, atol=TOLERANCE, rtol=0)):
            raise ValueError("Invalid ONNX probability output")
        # Float32 tree sums can overshoot 1.0 by a few ulps.
        return np.clip(probs, 0.0, 1.0)


@dataclass(frozen=True)
class Release:
    model: OnnxClassifier
    version: str
    sha256: str
    source_sha256: str
    model_name: str
    feature_columns: list[str]
    config: dict
    metrics_summary: dict
    label_map: dict[int, str]
    parity: dict


def load_release(release_dir: Path) -> Release:
    """Verify a release and load the same in-memory bytes that passed validation."""
    root = Path(release_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a release directory")
    data = json.loads(read_bytes(root / "manifest.json", MAX_MANIFEST_BYTES), object_pairs_hook=_unique_keys)
    _validate_manifest(data)
    if data["version"] != root.name:
        raise ValueError("Release version differs from directory name")
    blob = read_bytes(root / "model.onnx", MAX_MODEL_BYTES)
    if sha256(blob).hexdigest() != data["sha256"]:
        raise ValueError("ONNX SHA-256 mismatch")
    _check_graph(blob, data)
    data.pop("schema_version")
    data["label_map"] = {int(key): value for key, value in data["label_map"].items()}
    return Release(model=OnnxClassifier(blob), **data)
