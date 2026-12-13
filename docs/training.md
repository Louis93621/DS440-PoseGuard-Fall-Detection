# Training and evaluating the PoseGuard baseline

Run these commands from the repository root in the Python environment described in the README. Training only needs NumPy, pandas, scikit-learn and joblib. Installing tqdm adds progress bars.

```bash
python train_fallvision_baseline_tqdm.py \
  --data_root sample_data --output_dir Output/smoke \
  --window 30 --stride 10 --conf_threshold 0.20 \
  --seed 42 --test_size 0.2 --model rf
python poseguard_product/infer.py \
  --artifacts Output/smoke/baseline_bundle.joblib \
  --csv_path "sample_data/Fall/Bed/B_D_0001_keypoints.csv"
python -m pytest -q tests/test_training.py
```

Use a fresh output directory for each run. Load only trusted joblib artifacts because deserialization can execute code. Keep the same scikit-learn version for training and inference. The trainer exports a complete bundle directly, so no separate freezing script is required.

## What the six sample clips show

The sample tests the path from CSV to a reloadable model. With the settings above, the six clips produce 61 overlapping windows. Four clips supply 34 training windows and two clips supply 27 test windows. Each class has one held-out clip.

In the checked run with scikit-learn 1.6.1, the random forest raised an alert on both held-out clips. It detected the fall in `Fall/Bed/B_D_0001_keypoints.csv` and falsely flagged `No Fall/Stand/B_D_0077_keypoints.csv`. One of each outcome is far too little evidence to estimate reliability. Treat this bundle as a demo fixture. Keep it separate from any previously trained weights.

## Data and split

- Place one pose CSV per clip below a `Fall/` or `No Fall/` directory within the data root. Each row needs `Frame,Keypoint,X,Y,Confidence`. Frame IDs are integers. Confidence ranges from 0 to 1. Keypoint names follow the 17-joint list in [poseguard_core.py](../poseguard_product/poseguard_core.py).
- The parser preserves joint order within each frame. A repeated joint starts another candidate. The highest scoring skeleton is selected using joint confidence, torso confidence and joint count. This heuristic can switch people across frames.
- The trainer ignores files outside recognized class directories. Conflicting label directories and duplicate parsed pose sequences stop the run. Unreadable or malformed labeled files generate warnings and increment `n_files_skipped`. Investigate all skips before interpreting results.
- The relative file path identifies a clip. Within each class, the seeded split reserves the requested fraction of clips rounded up, keeping at least one clip per class in training. Fewer than two distinct clips in either class stops training. Every window of a clip stays together.
- Optional `--max_files N` alternates classes in sorted file order for quick checks. Allow at least four files. `--no_frame_diagnostics` saves memory by omitting the per-frame CSV.

## Feature and model contract

Each window covers consecutive **observed pose rows**. A gap in frame IDs can stretch the elapsed video time. The trainer skips clips shorter than one full window. The inference CLI rejects them. Longer clips use full windows on the stride grid.

New bundles set `config.window_local` to true. Interpolation, median centering, scale and maximum height are computed within the current window, matching the scope of the streaming feature extractor. A later frame cannot change an earlier feature vector. Whole-clip frame tables remain available for plotting. Old bundles without the flag retain whole-clip normalization for CSV inference.

Median imputation, scaling for logistic regression and fitting use only training clips. The export choice is fixed before evaluation. The default is a 400-tree random forest. Use `--model logreg` to preselect logistic regression. The legacy `best_model` field records that choice. Both estimators are evaluated on the same split. If you use these results to tune the model or thresholds, reserve a new independent test set for final reporting.

## Audit the run

| Artifact | How to read it |
| --- | --- |
| `sequence_manifest.csv` | One row per clip with class, split, window count and SHA-256 of the selected pose table before interpolation. |
| `features.csv`, `window_metadata.csv` | Rows correspond by position. Labels, paths, split and frame bounds stay out of model inputs. |
| `frame_diagnostics.csv` | Candidate counts and chosen skeleton scores, unless disabled. |
| `metrics.json` | Split counts, software versions, seed, feature order, alert settings and results by estimator. |
| `sequence_predictions.csv` | One row per held-out clip and model with predicted alert, event count and peak probability. |
| `baseline_bundle.joblib` | Selected fitted pipeline, feature order, configuration, labels and metrics. Individual models and random forest feature importances are also saved. |

Read `results.rf.sequence` or `results.logreg.sequence` for clip-level performance. A clip is positive when the offline product's default postprocessor emits at least one alert. The trailing average uses only current and past scores and resets at clip boundaries. Clips with fewer windows than the required positive run are marked insufficient and excluded from the sequence confusion matrix. The abstained count is reported separately. Confusion matrices use true labels as rows and predictions as columns, ordered `[no_fall, fall]`. Undefined precision or recall is reported as zero.

The top-level metrics for each model use raw window probabilities at the default threshold. Each window inherits its clip's label, including windows before a fall. Long clips contribute more windows and overlapping windows are correlated. These scores cannot establish when the event occurred, live alert latency or false alarms per hour.

For a generalization study, group related recordings by person and setting before splitting, check for transformed duplicates, and obtain time-stamped events and recording durations. The current split distinguishes clips only. The offline alert policy and the live backend state machine also require separate evaluation.
