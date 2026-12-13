"""Convert a trusted PoseGuard training directory into a verified ONNX release."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from .runtime import (
    FEATURE_COLUMNS, LABEL_MAP, MAX_MANIFEST_BYTES, MAX_MODEL_BYTES, METADATA_KEY,
    SCHEMA_VERSION, TOLERANCE, OnnxClassifier, contract_digest, load_release,
    read_bytes, validate_contract, validate_version,
)


def _source(artifacts: Path, version: str) -> tuple[Pipeline, dict, int, str | None]:
    """Only the offline exporter deserializes a pickle. The source must be trusted."""
    raw = read_bytes(artifacts / "baseline_bundle.joblib", 256 * 1024**2)
    bundle = joblib.load(BytesIO(raw))
    if (not isinstance(bundle, dict) or bundle.get("bundle_type") != "poseguard_baseline_bundle"
            or bundle.get("label_map") != {0: "no_fall", 1: "fall"}
            or any(type(key) is not int for key in bundle["label_map"])):
        raise ValueError("Expected a binary PoseGuard training bundle")
    contract = {
        "schema_version": SCHEMA_VERSION,
        "version": version,
        "source_sha256": sha256(raw).hexdigest(),
        "model_name": bundle.get("model_name"),
        "feature_columns": bundle.get("feature_columns"),
        "config": bundle.get("config"),
        "label_map": LABEL_MAP,
        "metrics_summary": bundle.get("metrics_summary"),
    }
    validate_contract(contract)
    pipeline = bundle.get("model")
    estimator = contract["model_name"]
    steps = [SimpleImputer, RandomForestClassifier] if estimator == "rf" else [
        SimpleImputer, StandardScaler, LogisticRegression,
    ]
    if (type(pipeline) is not Pipeline or [type(step) for _, step in pipeline.steps] != steps
            or pipeline[0].strategy != "median"
            or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURE_COLUMNS
            or list(getattr(pipeline, "classes_", ())) != [0, 1]
            or np.asarray(pipeline.classes_).dtype.kind not in "iu"):
        raise ValueError("Unexpected fitted pipeline, feature order or class semantics")
    metrics = json.loads(read_bytes(artifacts / "metrics.json", MAX_MANIFEST_BYTES))
    if not isinstance(metrics, dict) or not isinstance(metrics.get("results"), dict):
        raise ValueError("Expected a training metrics object with results")
    if "features_sha256" in bundle and not isinstance(bundle["features_sha256"], str):
        raise ValueError("Expected a digest for features.csv")
    count = metrics.get("n_windows")
    if (metrics.get("best_model") != estimator
            or metrics.get("feature_columns") != contract["feature_columns"]
            or metrics.get("results", {}).get(estimator) != contract["metrics_summary"]
            or any(metrics.get(k) != v for k, v in contract["config"].items())
            or type(count) is not int or count < 1):
        raise ValueError("Training metrics do not match the selected bundle")
    return pipeline, contract, count, bundle.get("features_sha256")


def _parity_gate(features: Path, expected_count: int, reference: Pipeline, candidate: OnnxClassifier) -> dict:
    """Compare both class probabilities and all default threshold decisions."""
    if features.is_symlink() or not features.is_file() or not 0 < features.stat().st_size <= 512 * 1024**2:
        raise ValueError("Missing or oversized parity features.csv")
    digest = sha256()
    count = flips = 0
    error = 0.0
    with features.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
        stream.seek(0)
        with pd.read_csv(stream, chunksize=4096, float_precision="round_trip") as chunks:
            for frame in chunks:
                actual = candidate.predict_proba(frame)
                expected = reference.predict_proba(frame)
                if expected.shape != actual.shape or not np.isfinite(expected).all():
                    raise ValueError("Invalid reference probabilities")
                count += len(frame)
                error = max(error, float(np.abs(actual - expected).max()))
                flips += int(np.count_nonzero((actual[:, 1] >= 0.5) != (expected[:, 1] >= 0.5)))
    if count != expected_count or error > TOLERANCE or flips:
        raise ValueError(f"Parity gate failed: {count}/{expected_count} rows, max error {error}, {flips} flips")
    return {
        "n_rows": count,
        "max_abs_error": error,
        "tolerance": TOLERANCE,
        "decision_mismatches": flips,
        "features_sha256": digest.hexdigest(),
    }


def export_release(artifacts: Path, registry: Path, version: str) -> Path:
    """Stage on the registry filesystem. Never overwrite an existing version."""
    validate_version(version)
    artifacts, registry = Path(artifacts), Path(registry)
    destination = registry / version
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Release {version} already exists")
    pipeline, manifest, count, features_sha256 = _source(artifacts, version)
    model = convert_sklearn(
        pipeline,
        name="poseguard",
        initial_types=[("features", FloatTensorType([None, len(FEATURE_COLUMNS)]))],
        options={id(pipeline[-1]): {"zipmap": False}},
        target_opset=17,
    )
    if model.ByteSize() > MAX_MODEL_BYTES:
        raise ValueError("ONNX model exceeds the release size limit")
    candidate = OnnxClassifier(model.SerializeToString())
    manifest["parity"] = _parity_gate(artifacts / "features.csv", count, pipeline, candidate)
    if features_sha256 is not None and features_sha256 != manifest["parity"]["features_sha256"]:
        raise ValueError("Training bundle and features.csv digest mismatch")
    # Only metadata changes after parity. It binds the graph to this exact
    # configuration, class order, training bundle, feature digest and report.
    model.metadata_props.add(key=METADATA_KEY, value=contract_digest(manifest))
    blob = model.SerializeToString()
    manifest["sha256"] = sha256(blob).hexdigest()

    try:
        registry.mkdir(parents=True)
    except FileExistsError:
        if not registry.is_dir():
            raise
    else:
        registry.chmod(0o755)
    with TemporaryDirectory(dir=registry, prefix=".staging-") as stage:
        release = Path(stage) / version
        release.mkdir()
        (release / "model.onnx").write_bytes(blob)
        (release / "manifest.json").write_text(
            json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        load_release(release)
        # A non-root container may read the published files via a read-only mount.
        release.chmod(0o755)
        for path in release.iterdir():
            path.chmod(0o644)
        # Concurrent publishers cannot replace a populated release directory.
        release.rename(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="Trusted training output directory")
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    try:
        release = export_release(args.artifacts, args.registry, args.version)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(release)


if __name__ == "__main__":
    main()
