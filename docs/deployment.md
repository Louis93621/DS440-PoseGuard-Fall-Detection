# Run PoseGuard on a local CPU

One process owns one input, one pose tracker, one window buffer and one pinned classifier. Run a single Uvicorn worker per device. Multiple server workers would open the same camera and write duplicate events. The reference deployment targets Linux x86-64, Python 3.12 and the ONNX Runtime CPU provider. The model conversion applies to the fall classifier. MediaPipe still extracts poses.

## Try the bundled replay

From the repository root, use Docker with the Compose v2 plugin.

```bash
docker compose --profile monitoring up -d --build
python scripts/smoke_edge.py --prometheus http://127.0.0.1:9090
```

The Python check uses the standard library. It waits up to two minutes for a ready worker, the expected model contract, populated timing histograms, a confirmed event from the selected model, a Prometheus sample and four loaded rules. It does not acknowledge events. For the reviewer alone, omit the profile and run the check without the Prometheus argument.

| Local endpoint | Purpose |
| --- | --- |
| [Reviewer](http://127.0.0.1:8010/reviewer/) | Watch pose, inspect individual window scores and review confirmed events. |
| [Model](http://127.0.0.1:8010/api/v1/model) | Verify the running version, SHA-256 and feature settings. |
| [Readiness](http://127.0.0.1:8010/health/ready) | Check whether the pipeline has produced recent results. |
| [Metrics](http://127.0.0.1:8010/metrics) | Scrape counters, gauges and latency histograms. |
| [Prometheus](http://127.0.0.1:9090/) | Query the optional local scraper. Start with `poseguard_ready`. |

Change the host ports with `POSEGUARD_PORT` and `PROMETHEUS_PORT`. Give the smoke check the corresponding `--url` and `--prometheus` URLs. Both host bindings default to loopback. Keep them private. The services have no authentication. The reviewer receives keypoints and event metadata, and the diagnostic API can include source paths.

```bash
docker compose --profile monitoring logs --tail 50
docker compose --profile monitoring down
```

The named volume `events` retains SQLite history and mock delivery logs across restarts. A new Compose project name gives a separate demo history. Treat volumes and logs as sensitive. The Prometheus profile loads alert rules for local inspection. No external alert delivery is configured.

## Publish a local model

Use a POSIX host with a local filesystem for activation and rollback. In a fresh Python 3.12 environment, choose an unused training directory and a unique version. Only use trusted training artifacts. Loading a joblib file can execute code.

```bash
python -m pip install -r requirements-edge.txt -r poseguard_backend/requirements.txt
python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir Output
python -m poseguard_edge.export --artifacts Output --registry models --version demo-v1
python -m poseguard_edge.registry --registry models activate demo-v1
python -m poseguard_edge.registry --registry models verify
python -m poseguard_product.infer --registry models \
  --csv_path sample_data/Fall/Bed/B_D_0001_keypoints.csv
```

The [exporter](onnx.md) checks the selected pipeline against the training feature table, then stages a self-contained model and manifest. Keep the matching training artifacts for the [benchmark](benchmark.md). Never overwrite a published folder. SHA-256 detects corruption or accidental mixing. Registry writers must still be trusted.

Start the service in the same environment.

```bash
python poseguard_backend/main.py sample_data/Fall/Bed/B_D_0001.mp4 \
  --registry models --target-fps 30 --preserve-frames \
  --events-db Output/edge.db --alert-log Output/edge.jsonl
```

Choose an MP4 path or `--camera-index 0`. Frame preservation applies only to replay. Choose `--registry` for a verified ONNX release, `--baseline-bundle` for local scikit-learn comparison, or omit both for pose-only mode. Compare [sampling and event semantics](live.md) before changing the frame rate.

### Promote and roll back

For a local rehearsal, train the alternative classifier in a separate directory.

```bash
python train_fallvision_baseline_tqdm.py --data_root sample_data --model logreg --output_dir Output/candidate
python -m poseguard_edge.export --artifacts Output/candidate --registry models --version demo-v2
python -m poseguard_edge.registry --registry models activate demo-v2
python -m poseguard_edge.registry --registry models show
```

Restart the local service and compare `GET /api/v1/model` to the active pin. To revert, run the commands below and restart again.

```bash
python -m poseguard_edge.registry --registry models rollback
python -m poseguard_edge.registry --registry models verify
```

The registry locks the directory for writers, verifies the target and atomically replaces `.selection.json`. Repeating an activation keeps the previous pin. Rollback swaps the two pins. A failed validation leaves the selection untouched. An already running process continues using its verified snapshot until restart. Stop and restart between events when possible. In-flight window state lives in memory. Persisted events retain their original digest.

## Deploy a USB camera on Linux

The `runtime` build target contains no sample video, model or training libraries. Mount a verified registry read-only. Give UID 10001 read and traversal permissions on that directory, including `.selection.json`. The default command expects the camera at index 0.

```bash
docker build --target runtime -t poseguard:runtime .
docker run --rm --init --read-only --tmpfs /tmp:rw,noexec,nosuid,size=128m \
  --cap-drop ALL --security-opt no-new-privileges \
  --device /dev/video0:/dev/video0 --group-add "$(stat -c '%g' /dev/video0)" \
  --mount "type=bind,src=$PWD/models,dst=/models,readonly" \
  --mount type=volume,src=poseguard-camera-events,dst=/var/lib/poseguard \
  -p 127.0.0.1:8010:8010 poseguard:runtime
```

Check device permissions and consent before use. The USB path has scripted device tests for retries, disconnects and queue pressure. Physical camera performance depends on the driver and host. See [camera recovery](camera.md). Validate throughput, heat, dropped frames and alert behavior on the actual device before relying on any measurement.

## Diagnose a failed run

- **Image healthy, readiness 503.** The Docker health check verifies HTTP liveness. A disconnected camera, an empty scene, a slow extractor or warmup can delay readiness. Inspect `/api/v1/status`.
- **Release rejected.** Inspect `registry show` and run `registry verify`. Restore the intact release or roll back. A failed load stops startup before camera capture.
- **Low classifier time, old frames.** Inspect buffer depth and feature time in the reviewer. Replay can queue frames intentionally. See [metric definitions](metrics.md) before changing the sampling rate.
- **Local events persist after a rebuild.** History is stored in the volume. Compare the event fingerprint with the running digest. Use a separate Compose project for a fresh rehearsal.
