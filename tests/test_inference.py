from io import BytesIO
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from poseguard_product.infer import (
    align_feature_columns, load_baseline_artifacts, predict_positive_class_probabilities,
    predict_sequence, save_prediction_outputs,
)
from poseguard_product.postprocess import AlertConfig, postprocess_window_probabilities, smooth_probabilities
import train_fallvision_baseline_tqdm as training


def test_trailing_smoothing_preserves_short_inputs_and_never_peeks():
    actual = smooth_probabilities([0.8, 0.4], 7)
    np.testing.assert_allclose(actual, [0.8, 0.6])
    np.testing.assert_allclose(smooth_probabilities([0.8, 0.4, 0], 7)[:2], actual)
    post = postprocess_window_probabilities([1, 1])
    assert post["summary"]["decision"] == "Insufficient windows"
    assert post["events"] == []


@pytest.mark.parametrize("values", [[np.nan], [-0.01], [np.inf], [1.01], [[0.5]]])
def test_invalid_probability_cannot_be_treated_as_no_fall(values):
    with pytest.raises(ValueError):
        postprocess_window_probabilities(values)


def test_policy_boundaries_and_metadata():
    with pytest.raises(ValueError):
        AlertConfig(probability_smoothing=0)
    with pytest.raises(ValueError):
        postprocess_window_probabilities([0.7], [])
    cfg = AlertConfig(min_positive_run=2, probability_smoothing=1, cooldown_windows=0, merge_gap_windows=0)
    data = [{"frame_start": i * 10, "frame_end": i * 10 + 29} for i in range(5)]
    events = postprocess_window_probabilities([1, 1, 0, 0.5, 1], data, cfg)["events"]
    assert [(e["frame_start"], e["frame_end"]) for e in events] == [(0, 39), (30, 69)]


def test_schema_and_reversed_class_order():
    class Reversed:
        classes_ = [1, 0]

        def predict_proba(self, X):
            return [[0.8, 0.2]]

    frame = pd.DataFrame([{"x": 1, "y": 2}])
    with pytest.raises(ValueError, match="schema"):
        align_feature_columns(frame, ["z"])
    assert predict_positive_class_probabilities(Reversed(), frame)[0] == 0.8


def test_bundle_directory_and_in_memory_upload_produce_same_predictions(tmp_path):
    root = Path(__file__).resolve().parents[1] / "sample_data"
    training.main(["--data_root", str(root), "--output_dir", str(tmp_path), "--no_frame_diagnostics"])
    csv = root / "Fall/Bed/B_D_0001_keypoints.csv"
    upload = BytesIO(csv.read_bytes())
    upload.name = csv.name
    result = predict_sequence(upload, load_baseline_artifacts(tmp_path / "baseline_bundle.joblib"))
    other = predict_sequence(csv, load_baseline_artifacts(tmp_path))
    pd.testing.assert_frame_equal(result.window_results, other.window_results)
    assert result.summary == other.summary
    assert result.summary["baseline_config"]["window_local"]
    output = tmp_path / "demo.json"
    save_prediction_outputs(result, save_json=output)
    report = json.loads(output.read_text())
    assert report["csv_path"] == csv.name
    assert len(report["window_results"]) == result.summary["n_windows"]
