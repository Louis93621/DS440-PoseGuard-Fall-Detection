# PoseGuard replay and alert semantics

Use [the backend commands](../poseguard_backend/README_backend.md) with a trusted local bundle. Keep this prototype on loopback. The review API has no authentication. It returns skeletons, timing and file paths. The mock notifier writes locally and cannot call emergency services.

## Why replay at 30 FPS?

With a 30-frame window, stride 10 and three positive windows required to confirm, the earliest possible decision uses **50 uninterrupted samples**. The included fall clip lasts three seconds. At 12 FPS it yields only 36 samples. Rewinding to fill the remaining 14 would join unrelated motion across the end of the clip.

At 30 FPS the two clips have the following capacity, assuming no dropped frames and a visible person throughout.

| Input | Sampled frames per pass | Complete windows per pass |
| --- | ---: | ---: |
| B_D_0001.mp4 | 90 | 7 |
| B_N_60.mp4 | 60 | 4 |

The source uses nominal video FPS and a fractional sampling step. A 30 Hz video sampled at 12 Hz alternates gaps of three and two input frames. Sampling never exceeds native FPS. This assumes constant frame rate. The replay clock uses monotonic time for pacing, while event timestamps use wall time.

- In live mode, full video queues evict the oldest frame to bound delay.
- For slower computers, `--preserve-frames` makes the MP4 reader wait for space in the pose extractor's input queue. Playback can slow down. Downstream queues remain bounded and can still drop items.
- A rewind resets MediaPipe tracking. A new replay, a frame gap, a clock reversal or a change of camera or person starts a fresh window buffer. All-missing windows abstain. Missing samples, repeated predictions and discontinuities cannot accumulate votes across a boundary.
- Live and window-local CSV modes share the same feature functions. Legacy whole-clip normalization, different pose models, frame rates and missing joints can still cause score differences.

## Read the status snapshot

Inspect `GET /api/v1/status`. When inference is enabled, `GET /health/ready` returns 503 until a recent prediction exists.

| Field | Interpretation |
| --- | --- |
| `camera.effective_fps`, `camera.last_pass_emitted` | Requested sample cadence capped by input FPS, and actual samples in the last full pass |
| `camera.queue_drops`, `pose_worker.queue_drops`, `inference_input_drops`, `inference_worker.queue_drops` | Queue evictions by stage |
| `inference_worker.feature_service` | Buffer fill, discontinuity count and windows without a detected pose |
| `inference_worker.last_model_ms` | Model execution time for the last window, excluding features and queueing |
| `inference_worker.last_frame_age_ms` | Wall time from capture of the newest frame in the window through model completion |
| `event_manager.stale_windows` | Out-of-order or duplicate predictions ignored during an event |
| `alert_service.alerts_failed`, `alert_service.queue_drops` | Failed local delivery attempts and rejected enqueues |

Confirmation writes the event to SQLite before any WebSocket broadcast. Only confirmed events can be reviewed. The mock notifier sets `notified` in SQLite after successful console and configured JSONL output. An alert log contains the pre-delivery snapshot. Query the event endpoint for the current status. A full alert queue preserves pending entries and leaves new events unnotified. No automatic retries or delivery guarantees are provided.

## Reproduce the checks

Run the following commands from the repository root using the backend environment.

```bash
python -m pip install pytest httpx
python -m pytest -q tests/test_live_pipeline.py
```

These tests decode the real fall MP4, compare all five windows of its companion keypoint CSV with the shared offline feature pipeline, exercise queue saturation, and send scripted probabilities through FastAPI, SQLite and the mock notifier. They run without pretrained weights. For the separate end-to-end check, replay each MP4 with `--target-fps 30 --preserve-frames` and a fresh database. Check emitted predictions, drop counters and event state. Repeated passes of the demo clips cannot establish model accuracy or clinical safety.
