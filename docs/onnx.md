# CPU inference with a versioned ONNX release

A release packages the trained window classifier and its feature contract. The application still extracts poses, computes the 153 window features and decides when to alert. ONNX Runtime executes the fitted classifier on CPU.

## Build a release

Run from the repository root in a fresh Python 3.11 or 3.12 environment. Use training artifacts that you trust. The offline exporter reads a joblib bundle, which can execute code when loaded.

```bash
python -m pip install -r requirements-edge.txt
python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir Output --model rf
python -m poseguard_edge.export --artifacts Output --registry models --version demo-v1
```

To try logistic regression, repeat the training command with `--model logreg` and a different output directory. Supply that directory to the exporter and give the release a new version. Both estimators are trained with the same [clip-level split](training.md). The selected estimator in `baseline_bundle.joblib` determines which one is exported.

The exporter reads the selected bundle, checks its configuration, feature order and evaluation summary against `metrics.json`, then scores **every row** of `features.csv` with both implementations. When the bundle includes the feature table digest, the CSV must match it byte for byte. Earlier window-local bundles can be exported using the same metadata and row-count checks but lack this source check.

The gate requires a maximum absolute difference of **0.00001** over both class probabilities and **zero changes** in the decision `P(fall) >= 0.5`. The manifest records the number of rows, maximum error and decision disagreements. These checks measure conversion fidelity. The six sample clips provide no evidence of deployment readiness. Changing the alert policy, threshold, hardware or input population warrants independent validation.

## Inspect and load

Publication creates `models/demo-v1/model.onnx` and `models/demo-v1/manifest.json`. The exporter validates the staged release with the runtime loader, then renames it into place on the same filesystem. Existing versions are never overwritten. Publication leaves the active release unchanged.

```python
from pathlib import Path
import pandas as pd
from poseguard_edge.runtime import load_release

release = load_release(Path("models/demo-v1"))
windows = pd.read_csv("Output/features.csv", nrows=8)
print(release.version, release.sha256, release.parity)
print(release.model.predict_proba(windows)[:, 1])
```

For inference, install the pinned versions of numpy, pandas, onnx and onnxruntime from `requirements-runtime.txt`. The loader reads JSON and ONNX only. It verifies the model SHA-256 before parsing the graph. ONNX metadata binds the graph to the rest of the manifest, including the version, feature order, source bundle digest, feature table digest and measured parity. Swapping a model or editing a configuration invalidates the pair. These hashes detect corruption and accidental mixing. They do not authenticate a publisher who can replace both files. Restrict registry writes to trusted operators and mount the registry read-only in the runtime.

## Supported contract

- Schema 1 accepts window-local models with a median imputer followed by a random forest, or a median imputer, standard scaler and logistic regression. The exporter uses ONNX IR 8, opset 17 and the machine learning operators at version 1. It disables ZipMap so probabilities are a dense float32 matrix of shape `[N, 2]`.
- The only graph input is `features` with type float32 and shape `[N, 153]`. Supply a pandas DataFrame in the exact order recorded in `release.feature_columns`. Values must be numeric and finite after conversion to float32. The runtime accepts 1 through 65,536 rows per call.
- Outputs are `label` (int64) and `probabilities` (float32). Column 0 means no fall and column 1 means fall. The adapter exposes the probability matrix, leaving threshold decisions to the caller. It rejects nonfinite or invalid probability distributions and clips roundoff near 0 and 1.
- Window and stride are positive integers up to 4,096. Confidence is in [0, 1]. The session uses one thread per operator, one inter-operator thread and sequential CPU execution.
- Versions start with an ASCII letter or digit. The remaining characters may include letters, digits, periods, underscores and hyphens. The limit is 64 characters. Consecutive periods and trailing periods are rejected. The directory name must equal the manifest version.
- File limits are 256 KiB for the manifest and training metrics, 64 MiB for the graph, 256 MiB for the training bundle and 512 MiB for the parity table. The exporter processes 4,096 rows at a time.

Run `python -m pytest -q tests/test_onnx_release.py` with the export dependencies and pytest installed to exercise both pipelines, the parity gate, interrupted publication and mismatched artifacts.
