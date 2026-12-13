# PoseGuard · Fall detection from pose sequences

PoseGuard estimates fall risk from 17 body landmarks. A local pipeline extracts motion features from sliding windows, scores them with a random forest and asks for several consecutive positive windows before creating an alert. A FastAPI dashboard exposes the live processing state. A Streamlit console lets a reviewer inspect events, replay skeleton motion and acknowledge alerts.

**Research prototype.** An alert can be wrong, and a missing alert cannot establish safety. The notifier writes to a local log. It cannot contact a caregiver or emergency services.

## Run a complete offline example

Use Python 3.12 and a fresh virtual environment. From this directory, run the following commands. The six included CSVs are enough to train a small demo model and reproduce the checks without a camera or a model download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir Output
python -m poseguard_product.infer --artifacts Output/baseline_bundle.joblib \
  --csv_path sample_data/Fall/Bed/B_D_0001_keypoints.csv \
  --save_json Output/bed.json --save_window_csv Output/bed_windows.csv
```

Choose an unused output directory if you already have a model in `Output/`. Run the example from the repository root. The console looks for `Output/baseline_bundle.joblib` automatically. A different model can be selected by path.

### What happened on these samples?

With seed 42, the training set contains four clips and 34 windows. The holdout contains two clips and 27 windows. Every window from a given clip stays in one partition. The export model is fixed before scoring.

| Held-out CSV sequence | Windows | Peak score | Default offline decision |
| --- | ---: | ---: | --- |
| Fall · Bed · B_D_0001 | 5 | 0.876 | Alert, correct |
| No Fall · Stand · B_D_0077 | 22 | 0.850 | Alert, false positive |

These observations test the software. Two clips cannot estimate sensitivity or false alarms per hour. The dataset labels describe entire clips, so individual windows can carry a fall label before a fall takes place. Clip-level splitting also cannot guarantee subject independence.

Inspect `Output/sequence_manifest.csv`, `Output/sequence_predictions.csv` and `Output/metrics.json` to audit the exact inputs, split, model versions and errors. See [training and evaluation](docs/training.md) for the full protocol.

## Replay the live pipeline

```bash
python -m pip install -r poseguard_backend/requirements.txt -r poseguard_product/requirements.txt
python poseguard_backend/main.py sample_data/Fall/Bed/B_D_0001.mp4 \
  --baseline-bundle Output/baseline_bundle.joblib --target-fps 30 --preserve-frames \
  --port 8010 --events-db Output/fall.db --alert-log Output/fall.jsonl
```

Open the [reviewer dashboard](http://127.0.0.1:8010/reviewer/) or [API docs](http://127.0.0.1:8010/docs). From a second terminal with the same environment active, run the product console.

```bash
python -m streamlit run poseguard_product/app.py --server.address 127.0.0.1
```

For a second replay use `"sample_data/No Fall/Bed/B_N_60.mp4"` with fresh event and log paths. In local checks, the fall replay produced a confirmed event and the no-fall bed replay produced none. The latter is a **different recording** from the standing false positive above. Repeated playback of a training or test clip is only an integration check.

### Why the replay rate matters

A 30-frame window, a 10-frame stride and three positive windows need at least 50 uninterrupted samples. The three-second clip provides only 36 samples at 12 FPS. A rewind now clears the window state. At 30 FPS there are up to seven complete windows in one pass.

`--preserve-frames` allows replay to run more slowly when the pose extractor falls behind. Omit it to prioritize freshness. Check queue drops, recent model time, frame age and readiness in [streaming diagnostics](docs/live.md). Latency and alert behavior depend on the machine and sampling rate.

| Stage | Responsibility |
| --- | --- |
| [Feature extraction](poseguard_product/poseguard_core.py) | Select a skeleton per frame, interpolate joints and compute 153 features within each window. |
| [Offline postprocessing](poseguard_product/postprocess.py) | Smooth trailing scores, enforce consecutive evidence and report insufficient windows. |
| [Live inference](poseguard_backend/inference_worker.py) | Apply the bundle schema, validate probabilities and track processing time. |
| [Event manager](poseguard_backend/event_manager.py) | Maintain state, cooldown, SQLite history and acknowledgement. |
| [Reviewer API](poseguard_backend/backend_api.py) | Expose health, status, events, acknowledgement, dismissal and WebSocket updates. |

## Privacy and model provenance

Keep both interfaces on loopback. The demo API has no authentication. The live path processes decoded frames in memory. The repository includes two example videos, and the interfaces expose skeletons, event details and timing. Treat pose exports, databases and logs as sensitive. Only load trusted joblib files because they can execute code.

The original dataset is credited to [Harvard Dataverse, DOI 10.7910/DVN/75QPKK](https://doi.org/10.7910/DVN/75QPKK). The [original external model](https://pennstateoffice365-my.sharepoint.com/:u:/g/personal/yzh5492_psu_edu/IQDUh8x3mTaKRawe1_36jq-sAVZhT_5lvn9P-t-F9RqN-oY?e=Hbif4N) is optional. The results above use the locally trained sample model. Legacy bundles without `window_local` retain whole-clip normalization for offline inference.

## Tests

With both sets of dependencies installed, run the commands below. Tests cover real MP4 decoding, offline/live feature parity, small-sample evaluation, stale UI results, queue pressure, notification failure and acknowledgement.

```bash
python -m pip install pytest httpx
python -m pytest -q tests
```
