# Local USB camera

From the repository root, start the backend with a camera index and an active local model release in `models/`.

```bash
python poseguard_backend/main.py --camera-index 0 --registry models --target-fps 30
```

OpenCV assigns device indices on the host. Index 0 may be a built-in camera. Check the selected device, OS permissions and consent before capture. Keep the service on loopback. Its review API exposes pose coordinates and event information. The camera worker passes BGR frames in memory and does not record video. The backend can still persist events and alert logs.

Use [MP4 replay](live.md) for repeatable inputs. The `--preserve-frames` option belongs to file playback. A live device always uses a bounded queue and evicts its oldest pending frame when full.

## Check capture

```bash
curl http://127.0.0.1:8010/api/v1/status
curl -i http://127.0.0.1:8010/health/ready
```

Inspect the `camera` object in the status response.

| Field | How to read it |
| --- | --- |
| `alive`, `connected` | The worker can remain alive during a retry. Connection requires a valid BGR frame. |
| `device_index`, `video_path` | Local OpenCV index and its metadata label, such as `device://0`. |
| `native_fps`, `effective_fps` | Nominal device rate and sampling target capped by that rate. An invalid device rate falls back to the requested FPS. Actual throughput can be lower. |
| `frames_skipped`, `queue_drops` | Intentional sampling skips and frames evicted under load. Repeated evictions can prevent a complete inference window. |
| `failures`, `last_error`, `retry_delay_s` | Cumulative failed attempts, current error and scheduled retry delay. A successful frame clears the error. |
| `replay_id` | Connection segment. An increase signals the first valid frame after a previous stream ended. |

Capture uses a monotonic clock to pace reads and sampling. Packet timestamps use wall time at receipt. A slow consumer or a camera driver with internal buffering can increase latency. A 30-frame window spans roughly two seconds at 15 FPS, twice the duration at 30 FPS. Verify sampling and model assumptions before interpreting predictions.

## Recovery and shutdown

An open failure, an unsuccessful read or a malformed frame releases the capture handle. The worker retries after 0.25, 0.5, 1, 2 and then 4 seconds per attempt. If the problem persists, check for another application using the camera and confirm the index still identifies the intended device. Reconnecting a USB camera may change its index.

The first valid frame after reconnection advances `replay_id`, resets `raw_frame_index` to 1 and keeps `frame_id` increasing. Tracking and feature windows restart at the boundary. Readiness requires a connected camera and recent downstream data. Check that new predictions arrive after a reconnect.

Ctrl+C interrupts pacing and retry waits. A native driver blocked in open or read can outlive the worker's two-second join timeout. Recovery begins when that call returns. This prototype provides local review and mock alerts only.

## Hardware-free tests

```bash
python -m pytest -q tests/test_camera_device.py tests/test_live_pipeline.py
```

The tests substitute scripted devices and a local MP4 decoder for the camera. They exercise frame timing, queue saturation, resource release, backoff, reconnection and shutdown without opening a physical camera.
