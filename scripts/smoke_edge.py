"""Check the local demo from outside its container, using only the standard library."""

import argparse
import json
import re
import time
from urllib.error import URLError
from urllib.request import urlopen


def get(url):
    with urlopen(url, timeout=4) as response:
        return response.read().decode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(url, prometheus=None):
    ready = json.loads(get(url + "/health/ready"))
    require(ready["ready"] and ready["inference_ready"], "Waiting for a complete prediction")
    model = json.loads(get(url + "/api/v1/model"))
    require(model.get("runtime") == "onnxruntime" and model.get("model_version") == "demo-v1",
            "Expected the demo ONNX release")
    digest = model["model_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", digest) and model["feature_count"] == 153,
            "Missing release fingerprint or feature schema")
    status = json.loads(get(url + "/api/v1/status"))
    worker = status["inference_worker"]
    require(worker["model_sha256"] == digest and worker["errors_total"] == 0, "Inference failed")
    require(worker["predictions_emitted"] > 0, "No windows have reached the worker")
    require("PoseGuard" in get(url + "/reviewer/"), "Dashboard is unavailable")
    metrics = get(url + "/metrics")
    for name in ("feature", "model", "frame_age"):
        count = re.search(rf"^poseguard_{name}_seconds_count (\S+)", metrics, re.M)
        require(count and float(count[1]) > 0, f"Missing {name} timings")
    events = json.loads(get(url + "/api/v1/events"))["items"]
    require(any(e["metadata"].get("model_sha256") == digest and e["confirmed_at_ts_ms"] is not None
                for e in events), "Waiting for a confirmed replay event from this release")
    if prometheus:
        data = json.loads(get(prometheus + "/api/v1/query?query=poseguard_predictions_total"))["data"]
        require(any(s["metric"]["job"] == "poseguard" and float(s["value"][1]) > 0 for s in data["result"]),
                "Waiting for a successful Prometheus scrape")
        groups = json.loads(get(prometheus + "/api/v1/rules"))["data"]["groups"]
        require(any(g["name"] == "poseguard-pipeline" and len(g["rules"]) == 4 for g in groups),
                "Missing alert rules")
    print(json.dumps({"model": model, "predictions": worker["predictions_emitted"],
                      "event_verified": True, "prometheus_verified": bool(prometheus)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--prometheus", help="Prometheus URL when the monitoring profile is active")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout
    while True:
        try:
            check(args.url.rstrip("/"), args.prometheus and args.prometheus.rstrip("/"))
            break
        except (URLError, OSError, ValueError) as error:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Demo verification failed: {error}") from error
            time.sleep(1)
