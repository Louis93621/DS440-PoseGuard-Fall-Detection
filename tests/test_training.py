"""Checks for grouped evaluation, the feature contract and the demo training run."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import train_fallvision_baseline_tqdm as training
from poseguard_product import poseguard_core as core


SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"
BED = Path("Fall/Bed/B_D_0001_keypoints.csv")


def test_labels_are_exact_directory_components_relative_to_root(tmp_path):
    # A checkout under a label-like parent must have no effect.
    root = tmp_path / "No Fall" / "dataset"
    (root / "Fall").mkdir(parents=True)
    (root / "Fall" / "a.csv").touch()
    (root / "fall.csv").touch()
    assert training.labeled_files(root, None) == [(root / "Fall" / "a.csv", 1)]
    assert training.infer_label(Path("NO_FALL/bed/example.csv")) == 0
    assert training.infer_label(Path("falling/a.csv")) is None
    with pytest.raises(ValueError, match="Conflicting"):
        training.infer_label(Path("Fall/No Fall/a.csv"))
    assert training.infer_group_id(Path("Fall/Bed/x.csv")) != training.infer_group_id(Path("Fall/Chair/x.csv"))


def test_file_limit_keeps_examples_from_both_classes():
    files = training.labeled_files(SAMPLES, 4)
    assert sorted(label for _, label in files) == [0, 0, 1, 1]


def test_duplicate_pose_rejected_even_under_another_name(tmp_path):
    for rel in [BED, Path("No Fall/Chair/other.csv")]:
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_bytes((SAMPLES / BED).read_bytes())
    with pytest.raises(ValueError, match="Duplicate pose"):
        training.build_dataset(tmp_path, 30, 10, 0.2)


def test_split_stratifies_whole_sequences_and_is_independent_of_row_order():
    groups = pd.Series(list("aaabcccdeeff"))
    labels = groups.isin(["a", "b", "c"]).astype(int)

    def partition(ids, y):
        train, test = training.make_split(pd.DataFrame({"x": ids}), y, ids)
        assert set(ids.iloc[train]).isdisjoint(ids.iloc[test])
        assert set(y.iloc[train]) == set(y.iloc[test]) == {0, 1}
        assert sorted([*train, *test]) == list(range(len(ids)))
        return set(ids.iloc[test])

    assert partition(groups, labels) == partition(groups[::-1], labels[::-1])


@pytest.mark.parametrize("groups,labels", [
    ("aaaa", [1, 1, 1, 1]),
    ("aabc", [1, 1, 0, 0]),
    ("aabc", [1, 0, 1, 0]),
])
def test_invalid_groups_never_fall_back_to_window_split(groups, labels):
    with pytest.raises(ValueError, match="two distinct sequences|one label"):
        training.make_split(pd.DataFrame({"x": labels}), pd.Series(labels), pd.Series(list(groups)))


def test_candidate_selection_preserves_row_order_and_joint_identity():
    rows = []
    for frame in [2, 1]:
        for person, confidence in [(0, 0.1), (1, 0.9)]:
            for index, joint in enumerate(core.KEYPOINTS):
                rows.append([frame, joint, person * 100 + index, index, confidence])
    wide, diag = core.long_pose_csv_to_wide_sequence(pd.DataFrame(rows, columns=core.REQUIRED_COLUMNS))
    assert wide["Frame"].tolist() == [1, 2]
    assert diag["n_candidates"].tolist() == [2, 2]
    for index, joint in enumerate(core.KEYPOINTS):
        assert wide[f"{core.KEYPOINT_SLUG[joint]}_x"].tolist() == [100 + index] * 2


def test_missing_landmarks_and_malformed_files_do_not_cross_contaminate(tmp_path):
    root = tmp_path / "Fall"
    root.mkdir()
    (root / "bad.csv").write_text("Frame,Keypoint\n1,Nose\n")
    (root / "valid.csv").write_text("Frame,Keypoint,X,Y,Confidence\n1,Nose,2,4,0.9\n")
    result = training.build_dataset(tmp_path, 1, 1, 0.2)
    assert (result.n_files_total, result.n_files_used, result.n_files_skipped) == (2, 1, 1)
    assert result.groups == ["Fall/valid"]
    assert np.isfinite(list(result.features[0].values())).all()


def test_future_poses_and_missing_joints_cannot_change_an_earlier_window(tmp_path):
    raw = pd.read_csv(SAMPLES / BED)
    prefix = raw[raw["Frame"] <= 30].copy()
    # With interpolation over the entire clip, the future pose can fill these gaps.
    missing = (prefix["Frame"] > 20) & prefix["Keypoint"].isin(["Left Hip", "Right Hip"])
    prefix.loc[missing, ["X", "Y"]] = np.nan
    suffix = raw[raw["Frame"] > 30].copy()
    suffix["Y"] *= 20
    first = tmp_path / "prefix.csv"
    both = tmp_path / "both.csv"
    prefix.to_csv(first, index=False)
    pd.concat([prefix, suffix]).to_csv(both, index=False)

    def features(path):
        return core.build_sequence_windows_from_csv(path, 30, 10, window_local=True)[2].iloc[0]

    pd.testing.assert_series_equal(features(first), features(both))
    # The default remains whole-clip normalization for unversioned bundles.
    _, frames, legacy, _ = core.build_sequence_windows_from_csv(both, 30, 10)
    assert legacy.iloc[0].to_dict() == core.extract_window_features(frames.iloc[:30])


def test_alert_policy_resets_between_sequences():
    # The short positive runs would form one event if the clips were concatenated.
    assert training.postprocess_window_probabilities([1] * 4)["summary"]["alert"]
    predictions = training.sequence_predictions(
        [1, 1, 1, 1], [0, 0, 1, 1], ["a", "a", "b", "b"]
    )
    assert predictions["predicted_label"].isna().all()
    assert predictions["decision"].tolist() == ["Insufficient windows"] * 2
    assert training.binary_metrics([0, 1], [0, 0])["confusion_matrix"] == [[1, 0], [1, 0]]


def test_sample_training_exports_reloadable_bundle_and_auditable_split(tmp_path):
    training.main(["--data_root", str(SAMPLES), "--output_dir", str(tmp_path), "--no_frame_diagnostics"])
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["n_files_used"] == 6
    assert metrics["n_files_skipped"] == 0
    assert metrics["sequence_counts"] == {"train": {"0": 2, "1": 2}, "test": {"0": 1, "1": 1}}
    assert metrics["model_selection"] == "fixed_before_evaluation"
    assert not (tmp_path / "frame_diagnostics.csv").exists()

    bundle = joblib.load(tmp_path / "baseline_bundle.joblib")
    assert bundle["bundle_type"] == "poseguard_baseline_bundle"
    assert bundle["model_name"] == metrics["best_model"] == "rf"
    assert bundle["config"]["window_local"]
    assert bundle["metrics_summary"]["sequence"]["n"] == 2
    assert bundle["label_map"] == {0: "no_fall", 1: "fall"}

    manifest = pd.read_csv(tmp_path / "sequence_manifest.csv")
    assert manifest["pose_sha256"].nunique() == 6
    assert manifest["n_windows"].sum() == metrics["n_windows"]
    meta = pd.read_csv(tmp_path / "window_metadata.csv")
    features = pd.read_csv(tmp_path / "features.csv")
    assert meta.groupby("sequence_id")["split"].nunique().eq(1).all()
    assert len(meta) == len(features) == metrics["n_windows"]
    assert features.columns.tolist() == bundle["feature_columns"]
    assert "label" not in features and "sequence_id" not in features

    # Rebuild a clip with the inference entry point, then verify exported predictions.
    held_out = pd.read_csv(tmp_path / "sequence_predictions.csv")
    for row in held_out[held_out["model"] == "rf"].itertuples():
        mask = meta["sequence_id"] == row.sequence_id
        assert meta.loc[mask, "split"].eq("test").all()
        path = SAMPLES / meta.loc[mask, "source_file"].iloc[0]
        _, _, rebuilt, _ = core.build_sequence_windows_from_csv(path, **bundle["config"])
        np.testing.assert_allclose(features.loc[mask], rebuilt, atol=1e-12)
        probs = bundle["model"].predict_proba(rebuilt)[:, 1]
        assert max(probs) == pytest.approx(row.max_probability)
        assert int(training.postprocess_window_probabilities(probs)["summary"]["alert"]) == row.predicted_label
