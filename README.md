# PoseGuard · Edge inference for fall detection

PoseGuard runs a single camera or MP4 replay on a local CPU. MediaPipe extracts 17 landmarks, a sliding window builds 153 motion features, and ONNX Runtime scores the window. The event manager combines consecutive predictions before saving an event for human review.

**Research prototype.** A missed alert cannot establish safety. The local mock notifier has no connection to caregivers or emergency services. The six demo recordings include a known false positive.

## Explore a sample in your browser

![PoseGuard motion study: the current pose in bone white with dashed left limbs over three grey earlier poses, the third scored window at 87.6% against the labelled 0.50 threshold, and a timeline marking where the five scored windows end](docs/project-page.png)

Open the [interactive tour](https://louis93621.github.io/poseguard/) on GitHub Pages. To run the same files locally instead, start a static server with Python 3 from the repository root and open the [local copy](http://127.0.0.1:8080/).

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory site
```

Press Play or use the arrow keys on the timeline. Turn off **Motion trail** to isolate the current pose. The tour replays bundled landmarks and five precomputed scores. It never opens a camera or connects to the Reviewer console. See [data and playback notes](docs/tour.md) for the source, timing and packaging instructions.

## Start a monitored replay

With Docker and Compose v2, run these commands from the repository root. The demo builds its model from the included CSVs and starts a looping MP4. No camera, pretrained download or external account is needed.

```bash
docker compose --profile monitoring up -d --build
python scripts/smoke_edge.py --prometheus http://127.0.0.1:9090
```

Open the [Reviewer console](http://127.0.0.1:8010/reviewer/). The annunciator at the top lights red while a confirmed fall waits for review, and the backend, inference, event manager, queue and worker tiles light amber or red with a caption when they need attention. Switch between centered and full-frame skeleton views and inspect scores with the arrow keys. Select **Review** or an event ID to see its timestamps, threshold and exact model fingerprint, then acknowledge or dismiss it there; the list itself never acknowledges an event. Acknowledging a record saves the review decision locally. Dismissing an active event also closes it and starts a cooldown.

![PoseGuard Reviewer console during a real MP4 replay: a red annunciator tile reports a confirmed fall pending review, the bone-white skeleton with a dashed left side, the event state Confirmed with the latest window above the labelled 50% threshold, processing metrics and the event list](docs/reviewer.png)

The Reviewer console starts in dark mode. Use the theme control to switch to the light day panel. Toggle **Trail** to inspect recent joint motion. The browser receives keypoints without the video. The chart shows the last 10, 30 or 80 windows and resets at stream discontinuities. The queue counts show when work is accumulating even if classification is fast.

[Deployment and rollback](docs/deployment.md) · [Camera setup](docs/camera.md) · [Model format](docs/onnx.md) · [Monitoring](docs/metrics.md) · [Benchmark protocol](docs/benchmark.md)

Stop the stack with `docker compose --profile monitoring down`. Event history remains in the named volume. The optional [Prometheus server](http://127.0.0.1:9090/) scrapes [metrics](http://127.0.0.1:8010/metrics) every five seconds. All published ports bind to loopback.

## Architecture

```mermaid
flowchart LR
    V[MP4 or USB] --> P[MediaPipe pose]
    P --> W[30 frames · stride 10]
    W --> M[ONNX Runtime CPU]
    R[Verified local release] --> M
    M --> E[Event state machine]
    E --> D[(SQLite)]
    E --> N[Mock notifier]
    P --> A[FastAPI + WebSocket]
    E --> A
    M --> A
    A --> U[Reviewer]
    A --> T[Prometheus]
```

- **Model lifecycle.** Train a random forest or logistic regression, convert its preprocessing and classifier together, then check the exported probabilities against the original feature table. A failed check blocks publication. Each process pins a version and SHA-256 on start. Restart after activation or rollback.
- **Stream integrity.** Bounded queues favor fresh camera frames. Replays can wait for the pose extractor. Gaps, rewinds and reconnections reset motion history. An all-missing window casts no vote.
- **Operations.** Inspect `/health/live`, `/health/ready`, `/api/v1/model` and `/metrics`. The inference image runs as UID 10001 without joblib, scikit-learn or a converter. The Compose service uses a read-only root filesystem.

## Measured classifier latency

Each entry below uses the same 61 precomputed windows from the demo, one native thread per engine and 1,000 timed requests per engine and batch size. The host was a shared Linux x86-64 AMD EPYC 9V74 with a four-CPU quota. The measurement starts with a prepared feature batch and ends with validated probabilities.

| Clients | Batch | Engine | p50 ms | p95 ms | p99 ms | Windows/s |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | scikit-learn | 11.604 | 15.707 | 21.275 | 81 |
| 1 | 1 | ONNX Runtime | 0.161 | 0.350 | 0.605 | 4,952 |
| 4 | 1 | scikit-learn | 93.110 | 161.244 | 192.917 | 40 |
| 4 | 1 | ONNX Runtime | 0.912 | 2.247 | 3.030 | 3,673 |

Maximum absolute fall probability difference was **8.66 × 10⁻⁷** with zero decision changes at 0.50. Four clients increased contention and reduced single-window throughput on this host. The live service uses one inference worker. Video decoding, pose estimation, feature extraction, queueing and notification add latency. Use the frame-age histogram for a streaming check.

See the [single-client report](docs/measurements/cpu-1.json), [four-client report](docs/measurements/cpu-4.json) and [reproduction steps](docs/benchmark.md) for batch sizes 1, 8 and 32, hashes and package versions.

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

This example uses the local scikit-learn reference. For ONNX Runtime, follow the [release and activation steps](docs/deployment.md). Open the [Reviewer console](http://127.0.0.1:8010/reviewer/) or [API docs](http://127.0.0.1:8010/docs). From a second terminal with the same environment active, run the Analysis console.

```bash
python -m streamlit run poseguard_product/app.py --server.address 127.0.0.1
```

The Analysis console previews keypoints before inference, lets you inspect motion and probability timelines, and exports results. Changing the input clears stale predictions. Its theme is set in `.streamlit/config.toml`, so start it from the repository root. Its **Live review** page takes snapshots of the same backend and links to the Reviewer console.

![PoseGuard Analysis console, offline analysis of the included bed sequence: a fall alert with a peak score of 87.6% over five windows, the smoothed and raw scores against the 50% threshold, and the alert policy in words](docs/analysis.png)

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

Run the full suite from the repository root. It covers MP4 decoding, scripted camera reconnects, offline and streaming parity, conversion, corrupted releases, rollback, both review interfaces, queue pressure and notification failures. The [CI workflow](.github/workflows/poseguard.yml) also builds the demo and checks Chrome, Prometheus and SQLite event provenance.

```bash
python -m pip install -r requirements-edge.txt -r poseguard_backend/requirements.txt -r poseguard_product/requirements.txt pytest httpx
python -m pytest -q tests
```
