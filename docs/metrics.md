# Monitoring a PoseGuard process

Each FastAPI application has its own Prometheus registry. Use one server process per pipeline and scrape each instance separately. Counters and histograms reset on process restart. Processing times are measured for individual successful windows in the inference worker. Scraping the endpoint never adds observations.

## Local check

Start [the backend](../poseguard_backend/README_backend.md), then run these commands on the same host.

```sh
curl -fsS http://127.0.0.1:8010/api/v1/model
curl -fsS http://127.0.0.1:8010/metrics
curl -i http://127.0.0.1:8010/health/ready
```

`GET /api/v1/model` reports the loaded runtime, model name, version, SHA-256 digest, decision threshold, feature count and window settings. Legacy scikit-learn bundles report version `unversioned` and a null digest. Pose-only mode returns `{"enabled":false}`. Neither this endpoint nor metrics expose frames, keypoints, event identifiers, filenames or error messages. Use non-sensitive model names and versions. Other endpoints expose operational and pose data. Keep the API private and restrict scraper traffic to `/metrics`.

Readiness requires a connected source, running workers and a pose received within five seconds. When inference is configured, its worker also needs a prediction within ten seconds and no active worker error. The readiness endpoint returns 503 during warmup or after a stall. An empty scene can produce no valid windows. Check camera connectivity and pose visibility before restarting the process.

## Metric reference

| Series | What to check |
| --- | --- |
| `poseguard_ready`, `poseguard_inference_ready` | Boolean pipeline and prediction readiness. In pose-only mode, the second gauge stays at zero. |
| `poseguard_camera_connected`, `poseguard_worker_up{stage}` | A reconnecting camera can have a live worker but no connection. |
| `poseguard_frames_total{outcome}` | Frames emitted or intentionally skipped by the source sampler. |
| `poseguard_predictions_total`, `poseguard_discontinuities_total` | Completed predictions and window resets, including intentional replay boundaries. |
| `poseguard_model_info` | One series per active model with `runtime`, `model_name`, `model_version` and `model_sha256` labels. |
| `poseguard_feature_seconds`, `poseguard_model_seconds` | Histograms for feature preparation and model execution. |
| `poseguard_frame_age_seconds` | Histogram from capture of the newest window frame through prediction. Excludes earlier frames and subsequent alert delivery. |
| `poseguard_queue_depth{queue}`, `poseguard_queue_capacity{queue}` | Sampled occupancy and configured bound for `frames`, `poses`, `inference_input` and `inference_output`. Unbounded queues omit capacity. |
| `poseguard_queue_drops_total{queue}` | Evictions by processing queue and rejected mock alerts under `alerts`. |
| `poseguard_errors_total{stage}` | Device camera failures, inference errors, pose and inference bridge exceptions, delivery failures and rejected timing values. |

Disabled components may omit series. The histogram suffixes are `_bucket`, `_sum` and `_count`. Compare frame age with model execution time to distinguish a queue backlog from slow inference. The following query estimates p95 frame age in seconds over five minutes.

```promql
histogram_quantile(0.95,
  sum by (instance, le) (rate(poseguard_frame_age_seconds_bucket{job="poseguard"}[5m]))
)
```

## Prometheus setup

For a Prometheus process on the same host, copy [the example rules](../deploy/alerts.yml) alongside its configuration and merge the following entries. Use the private service address when the scraper runs in a separate container.

```yaml
rule_files:
  - alerts.yml
scrape_configs:
  - job_name: poseguard
    scrape_interval: 15s
    static_configs:
      - targets: ["127.0.0.1:8010"]
```

The examples check target availability, prolonged unreadiness, sustained queue pressure and mock notification failures. Adjust durations to observed traffic. Replaying with `--preserve-frames` can intentionally keep the input queue full. These rules monitor service operation only.

```sh
promtool check rules deploy/alerts.yml
python -m pytest -q tests/test_metrics.py
```
