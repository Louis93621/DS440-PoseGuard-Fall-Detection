"""Compare warmed, CPU-only PoseGuard window classifiers on identical feature batches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poseguard_product.infer import (
    align_feature_columns,
    load_baseline_artifacts,
)
from poseguard_product.infer import predict_positive_class_probabilities as score

from .runtime import load_release


def _cpu_name():
    if platform.system() == "Linux":
        try:
            with Path("/proc/cpuinfo").open(encoding="utf-8") as metadata:
                for line in metadata:
                    key, _, value = line.partition(":")
                    if key.strip() == "model name":
                        return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _sha256(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _inputs(artifacts, release):
    bundle = artifacts / "baseline_bundle.joblib"
    csv = artifacts / "features.csv"
    if _sha256(bundle) != release.source_sha256:
        raise ValueError("baseline_bundle.joblib differs from the exported source")
    if _sha256(csv) != release.parity["features_sha256"]:
        raise ValueError("features.csv differs from the export parity corpus")
    baseline = load_baseline_artifacts(bundle)
    if (
        baseline.model_name != release.model_name
        or baseline.config != release.config
        or baseline.feature_columns != list(release.feature_columns)
    ):
        raise ValueError("Model name, preprocessing config or feature schema differs")
    frame = pd.read_csv(csv, float_precision="round_trip")
    if frame.columns.tolist() != baseline.feature_columns:
        raise ValueError("Unexpected feature columns or ordering")
    features = align_feature_columns(frame, baseline.feature_columns)
    if len(features) != release.parity["n_rows"] or features.empty:
        raise ValueError("Expected every row of the export parity corpus")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Benchmark features must be finite")
    return baseline.model, features


def _batches(features, batch_size):
    """Cycle from row zero, wrapping the last batch so every request has the same size."""
    for offset in range(0, len(features), batch_size):
        indices = np.arange(offset, offset + batch_size) % len(features)
        yield features.take(indices).reset_index(drop=True)


def _parity(reference, candidate, features, batch_size, threshold):
    maximum = 0.0
    disagreements = 0
    rows = 0
    for batch in _batches(features, batch_size):
        # Count each feature row once, even if the last request wraps.
        count = min(batch_size, len(features) - rows)
        expected = score(reference, batch)[:count]
        actual = score(candidate, batch)[:count]
        maximum = max(maximum, float(np.max(np.abs(expected - actual))))
        disagreements += int(np.count_nonzero((expected >= threshold) != (actual >= threshold)))
        rows += count
    return {
        "batch_size": batch_size,
        "rows": rows,
        "max_abs_error": maximum,
        "threshold_disagreements": disagreements,
    }


def _measure(model, pool, runs, warmup, workers):
    # Submit one long-lived task per client. No request queue or unbounded futures.
    ready = Barrier(workers)

    def client(worker):
        try:
            for i in range(warmup):
                score(model, pool[(i + worker) % len(pool)])
            ready.wait()
        except BaseException:
            ready.abort()
            raise
        samples = []
        start = perf_counter_ns()
        for i in range(worker, runs, workers):
            batch = pool[i % len(pool)]
            tick = perf_counter_ns()
            score(model, batch)
            samples.append(perf_counter_ns() - tick)
        return start, perf_counter_ns(), samples

    if workers == 1:
        measurements = [client(0)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            measurements = list(executor.map(client, range(workers)))

    first = min(start for start, _, _ in measurements)
    last = max(stop for _, stop, _ in measurements)
    wall = (last - first) / 1e9
    elapsed = [ns for _, _, samples in measurements for ns in samples]
    p50, p95, p99 = np.percentile(elapsed, [50, 95, 99]) / 1e6
    size = len(pool[0])
    return {
        "batch_size": size,
        "requests": len(elapsed),
        "windows": len(elapsed) * size,
        "wall_seconds": wall,
        "requests_per_second": len(elapsed) / wall,
        "windows_per_second": len(elapsed) * size / wall,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
    }


def benchmark(
    artifacts: Path, release_dir: Path, *, batches=(1, 8, 32), runs=100, warmup=10, workers=1, threshold=0.5
):
    """Return a JSON-ready report. Skip timing if any numerical or decision check fails."""
    if not batches or len(set(batches)) != len(batches) or any(not 1 <= n <= 4096 for n in batches):
        raise ValueError("Supply distinct batch sizes between 1 and 4096")
    if not 1 <= workers <= min(16, runs):
        raise ValueError("Use 1 to 16 workers and at least one measured run per worker")
    if warmup < 1 or not 0 <= threshold <= 1:
        raise ValueError("Use at least one warmup and a threshold in [0, 1]")

    release = load_release(release_dir)
    baseline, features = _inputs(artifacts, release)
    engines = {"sklearn": baseline, "onnxruntime": release.model}
    tolerance = float(release.parity["tolerance"])
    results = []
    with threadpool_limits(limits=1):
        checks = [_parity(baseline, release.model, features, n, threshold) for n in batches]
        maximum = max(check["max_abs_error"] for check in checks)
        disagreements = sum(check["threshold_disagreements"] for check in checks)
        passed = maximum <= tolerance and disagreements == 0
        if passed:
            for n in batches:
                # Pre-build only the batches used by the timed loop. A long stress
                # run repeats the corpus without growing the feature pool.
                pool = list(islice(_batches(features, n), runs))
                for engine, model in engines.items():
                    timing = _measure(model, pool, runs, warmup, workers)
                    results.append({"engine": engine, **timing})
    return {
        "scope": "cpu_window_classifier",
        "version": release.version,
        "model": release.model_name,
        "onnx_sha256": release.sha256,
        "bundle_sha256": release.source_sha256,
        "features_sha256": release.parity["features_sha256"],
        "feature_rows": len(features),
        "feature_columns": features.shape[1],
        "settings": {"runs": runs, "warmup_per_worker": warmup, "workers": workers, "batches": list(batches)},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "native_threads": 1,
            "onnx_provider": "CPUExecutionProvider",
            "packages": {key: version(key) for key in ("numpy", "pandas", "scikit-learn", "onnxruntime")},
        },
        "parity": {
            "passed": passed,
            "threshold": threshold,
            "tolerance": tolerance,
            "max_abs_error": maximum,
            "threshold_disagreements": disagreements,
            "checks": checks,
        },
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        required=True,
        type=Path,
        help="Trusted training directory with baseline_bundle.joblib and features.csv",
    )
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--runs", type=int, default=100, help="Total requests per engine and size")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed requests per worker")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent clients, 1 to 16")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="Also write the JSON report here")
    args = parser.parse_args(argv)
    try:
        if args.output:
            destination = args.output.resolve()
            if (
                destination.suffix != ".json"
                or args.release.resolve() in destination.parents
                or destination == (args.artifacts / "metrics.json").resolve()
            ):
                raise ValueError("Choose a separate .json report outside the release")
        report = benchmark(
            args.artifacts,
            args.release,
            batches=args.batches,
            runs=args.runs,
            warmup=args.warmup,
            workers=args.workers,
            threshold=args.threshold,
        )
        payload = json.dumps(report, allow_nan=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(payload)
    return 0 if report["parity"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
