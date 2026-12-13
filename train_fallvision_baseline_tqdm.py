#!/usr/bin/env python3
"""
Train a CPU-friendly baseline fall detector from FallVision-style long-format pose CSV files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from poseguard_product.poseguard_core import (
    REQUIRED_COLUMNS,
    build_window_tables,
    long_pose_csv_to_wide_sequence,
)
from poseguard_product.postprocess import AlertConfig, postprocess_window_probabilities

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


SCENARIOS = {"bed", "chair", "stand"}
LABELS = {"fall": 1, "no fall": 0, "no_fall": 0, "nofall": 0, "nonfall": 0, "no-fall": 0}


@dataclass
class SequenceResult:
    features: List[Dict[str, float]]
    labels: List[int]
    groups: List[str]
    metadata: List[Dict[str, object]]
    frame_diagnostics: List[Dict[str, object]]
    n_files_total: int = 0
    n_files_used: int = 0
    n_files_skipped: int = 0
    pose_hashes: Dict[str, str] = field(default_factory=dict)


def find_csv_files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*.csv") if p.is_file())


def infer_label(path: Path) -> Optional[int]:
    """Accept a path relative to the dataset root. Never infer from the filename."""
    parts = str(path).replace("\\", "/").casefold().split("/")[:-1]
    labels = {LABELS[part] for part in parts if part in LABELS}
    if len(labels) > 1:
        raise ValueError(f"Conflicting label directories for {path}")
    return next(iter(labels), None)


def infer_scenario(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for part in parts:
        if part in SCENARIOS:
            return part
    return "unknown"


def infer_group_id(path: Path, data_root: Optional[Path] = None) -> str:
    """Keep repeated stems from different directories distinct."""
    rel = path.relative_to(data_root) if data_root is not None else path
    return rel.with_suffix("").as_posix()


def labeled_files(root: Path, max_files: Optional[int]) -> List[Tuple[Path, int]]:
    files = []
    for path in find_csv_files(root):
        label = infer_label(path.relative_to(root))
        if label is not None:
            files.append((path, label))
    if max_files is None:
        return files
    if max_files < 1:
        raise ValueError("max_files must be positive")
    # Taking a sorted prefix would usually return only Fall examples.
    by_label = [[item for item in files if item[1] == label] for label in (0, 1)]
    return [item for pair in zip_longest(*by_label) for item in pair if item][:max_files]


def build_dataset(
    data_root: Path,
    window: int,
    stride: int,
    conf_threshold: float,
    max_files: Optional[int] = None,
    collect_frame_diagnostics: bool = True,
) -> SequenceResult:
    feature_rows: List[Dict[str, float]] = []
    labels: List[int] = []
    groups: List[str] = []
    metadata: List[Dict[str, object]] = []
    diagnostics_rows: List[Dict[str, object]] = []

    if window < 1 or stride < 1 or not 0 <= conf_threshold <= 1:
        raise ValueError("window and stride must be positive, conf_threshold must be in [0, 1]")
    csv_files = labeled_files(data_root, max_files)
    seen = {}
    n_skipped = 0
    for path, label in tqdm(csv_files, desc="Parsing pose CSVs", unit="file"):
        relative = path.relative_to(data_root)
        group_id = infer_group_id(relative)
        try:
            raw = pd.read_csv(path, usecols=REQUIRED_COLUMNS, low_memory=False)
            wide, diag = long_pose_csv_to_wide_sequence(
                raw, collect_diag=collect_frame_diagnostics, interpolate=False
            )
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            n_skipped += 1
            print(f"[WARN] Skipping {relative}: {exc}")
            continue

        # A renamed copy still has the same pose sequence. Refuse duplicates
        # before splitting, including identical poses under conflicting labels.
        digest = hashlib.sha256(wide.to_numpy(dtype="<f8").tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate pose sequence: {relative} and {seen[digest]}")
        if len(wide) < window:
            print(f"[WARN] Skipping {relative}: too short for a full window")
            n_skipped += 1
            continue
        seen[digest] = group_id
        features, meta = build_window_tables(wide, window, stride, conf_threshold, window_local=True)
        source = {
            "source_file": relative.as_posix(),
            "sequence_id": group_id,
            "scenario": infer_scenario(relative),
        }
        feature_rows.extend(features.to_dict("records"))
        labels.extend([label] * len(features))
        groups.extend([group_id] * len(features))
        metadata.extend(meta.assign(**source, label=label).to_dict("records"))
        if collect_frame_diagnostics:
            diagnostics_rows.extend(diag.assign(**source).to_dict("records"))

    return SequenceResult(
        features=feature_rows,
        labels=labels,
        groups=groups,
        metadata=metadata,
        frame_diagnostics=diagnostics_rows,
        n_files_total=len(csv_files),
        n_files_used=len(seen),
        n_files_skipped=n_skipped,
        pose_hashes={group: digest for digest, group in seen.items()},
    )


def make_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratify unique sequences, then expand back to positional window indices."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(X) != len(y) or len(X) != len(groups) or groups.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Expected aligned windows, binary labels and non-null sequence IDs")
    sequences = pd.DataFrame({"group": groups.to_numpy(), "label": y.to_numpy()}).drop_duplicates()
    if sequences["group"].duplicated().any():
        raise ValueError("Each sequence must have one label")
    rng = np.random.default_rng(random_state)
    held_out = []
    for label in (0, 1):
        ids = sorted(sequences.loc[sequences["label"] == label, "group"])
        if len(ids) < 2:
            raise ValueError("Need at least two distinct sequences per class for a held-out split")
        n_test = min(len(ids) - 1, math.ceil(len(ids) * test_size))
        held_out.extend(rng.permutation(ids)[:n_test])
    test_mask = groups.isin(held_out).to_numpy()
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def fit_models(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        solver="liblinear",
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "rf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=1,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    for pipe in tqdm(models.values(), desc="Fitting models", unit="model"):
        pipe.fit(X_train, y_train)
    return models


def binary_metrics(truth, predicted) -> Dict[str, object]:
    return {
        "n": len(truth),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            truth, predicted, labels=[0, 1], output_dict=True, zero_division=0
        ),
    }


def sequence_predictions(probabilities, labels, groups) -> pd.DataFrame:
    """Apply the offline product alert policy with a fresh state for each clip."""
    windows = pd.DataFrame({
        "probability": np.asarray(probabilities),
        "label": np.asarray(labels),
        "sequence_id": np.asarray(groups),
    })
    records = []
    for group_id, clip in windows.groupby("sequence_id"):
        summary = postprocess_window_probabilities(clip["probability"])["summary"]
        records.append({
            "sequence_id": group_id,
            "label": int(clip["label"].iloc[0]),
            "predicted_label": int(summary["alert"]) if len(clip) >= AlertConfig().min_positive_run else None,
            "decision": summary["decision"],
            "n_windows": len(clip),
            "n_events": summary["n_events"],
            "max_probability": summary["max_window_probability"],
        })
    return pd.DataFrame(records)


def evaluate_models(models, X_test, y_test, groups_test, output_dir: Path) -> Dict[str, dict]:
    results = {}
    predictions = []
    for name, model in models.items():
        prob = model.predict_proba(X_test)[:, 1]
        clips = sequence_predictions(prob, y_test, groups_test)
        predictions.append(clips.assign(model=name))
        # Legacy consumers expect raw window metrics at the top level.
        metrics = binary_metrics(y_test, prob >= AlertConfig().window_threshold)
        eligible = clips.dropna(subset=["predicted_label"])
        metrics["sequence"] = (
            binary_metrics(eligible["label"], eligible["predicted_label"].astype(int))
            if len(eligible) else {"n": 0, "confusion_matrix": None}
        )
        metrics["sequence"]["abstained"] = len(clips) - len(eligible)
        results[name] = metrics
    pd.concat(predictions, ignore_index=True).to_csv(output_dir / "sequence_predictions.csv", index=False)
    return results


def maybe_export_feature_importance(output_dir: Path, model_name: str, model: Pipeline, feature_names: Sequence[str]) -> None:
    estimator = model.named_steps.get("model")
    if estimator is None or not hasattr(estimator, "feature_importances_"):
        return
    imp = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    imp.to_csv(output_dir / f"{model_name}_feature_importance.csv", index=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True, help="Root folder containing FallVision CSV files")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where to save features, metrics, and model artifacts")
    parser.add_argument("--window", type=int, default=30, help="Window size in frames")
    parser.add_argument("--stride", type=int, default=10, help="Stride size in frames")
    parser.add_argument("--conf_threshold", type=float, default=0.20, help="Minimum keypoint confidence used for geometry")
    parser.add_argument("--max_files", type=int, default=None, help="Optional cap on number of CSV files for quick tests")
    parser.add_argument("--no_frame_diagnostics", action="store_true", help="Skip collecting/saving per-frame diagnostics to reduce runtime and output size")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sequence splitting and estimators")
    parser.add_argument("--test_size", type=float, default=0.2, help="Held-out fraction per class")
    parser.add_argument("--model", choices=["rf", "logreg"], default="rf", help="Model to export, chosen before evaluation")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be a non-negative 32-bit integer")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    seq = build_dataset(
        data_root=args.data_root,
        window=args.window,
        stride=args.stride,
        conf_threshold=args.conf_threshold,
        max_files=args.max_files,
        collect_frame_diagnostics=not args.no_frame_diagnostics,
    )

    X = pd.DataFrame(seq.features)
    y = pd.Series(seq.labels, name="label")
    g = pd.Series(seq.groups, name="sequence_id")

    if X.empty:
        raise SystemExit("No usable training windows found. Check your folder structure and CSV files.")

    train_idx, test_idx = make_split(X, y, g, args.test_size, args.seed)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train, g_test = g.iloc[train_idx], g.iloc[test_idx]

    selected = args.model
    models = fit_models(X_train, y_train, random_state=args.seed)
    results = evaluate_models(models, X_test, y_test, g_test, args.output_dir)

    X.to_csv(args.output_dir / "features.csv", index=False)
    metadata = pd.DataFrame(seq.metadata)
    metadata["split"] = "train"
    metadata.loc[test_idx, "split"] = "test"
    metadata.to_csv(args.output_dir / "window_metadata.csv", index=False)
    manifest = metadata.groupby(
        ["sequence_id", "source_file", "scenario", "label", "split"], as_index=False
    ).agg(n_windows=("window_index", "size"))
    manifest["pose_sha256"] = manifest["sequence_id"].map(seq.pose_hashes)
    manifest.to_csv(args.output_dir / "sequence_manifest.csv", index=False)
    if not args.no_frame_diagnostics:
        pd.DataFrame(seq.frame_diagnostics).to_csv(args.output_dir / "frame_diagnostics.csv", index=False)

    for name, model in models.items():
        joblib.dump(model, args.output_dir / f"{name}_model.joblib")
        maybe_export_feature_importance(args.output_dir, name, model, X.columns)

    summary = {
        "n_files_total": int(seq.n_files_total),
        "n_files_used": int(seq.n_files_used),
        "n_files_skipped": int(seq.n_files_skipped),
        "n_windows": int(len(X)),
        "n_train_windows": int(len(X_train)),
        "n_test_windows": int(len(X_test)),
        "n_sequences_total": int(g.nunique()),
        "n_sequences_train": int(g_train.nunique()),
        "n_sequences_test": int(g_test.nunique()),
        "window": int(args.window),
        "stride": int(args.stride),
        "conf_threshold": float(args.conf_threshold),
        "feature_columns": list(X.columns),
        "class_balance": {
            "n_no_fall": int((y == 0).sum()),
            "n_fall": int((y == 1).sum()),
        },
        "results": results,
        "best_model": selected,
        "model_selection": "fixed_before_evaluation",
        "window_local": True,
        "seed": args.seed,
        "test_size": args.test_size,
        "alert_config": AlertConfig().to_dict(),
        "max_files": args.max_files,
        "sequence_counts": pd.crosstab(manifest["label"], manifest["split"]).to_dict(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "limitations": [
            "Windows inherit clip labels. Only sequence metrics use the offline alert policy.",
            "The split separates clips. Subjects and recording environments may overlap.",
            "The six bundled clips exercise the pipeline only and cannot establish accuracy.",
        ],
    }

    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (args.output_dir / "features.csv").open("rb") as stream:
        features_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    bundle = {
        "features_sha256": features_sha256,
        "bundle_type": "poseguard_baseline_bundle",
        "model_name": selected,
        "model": models[selected],
        "config": {key: summary[key] for key in ("window", "stride", "conf_threshold", "window_local")},
        "feature_columns": list(X.columns),
        "label_map": {0: "no_fall", 1: "fall"},
        "metrics_summary": results[selected],
        "versions": summary["versions"],
        "limitations": summary["limitations"],
    }
    joblib.dump(bundle, args.output_dir / "baseline_bundle.joblib")
    print(f"Exported {selected} from {g_train.nunique()} training clips. Held out {g_test.nunique()} clips.")
    print("The six bundled clips are for smoke testing only.")
    print("Sequence confusion matrix, rows=true and columns=predicted [no_fall, fall]")
    print(results[selected]["sequence"]["confusion_matrix"])


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
