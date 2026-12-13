# CPU benchmark for window classification

Measure a warmed classifier call from an in-memory batch of 153-column feature
rows to validated fall probabilities. Both engines use the same pandas batches
and [positive-class helper](../poseguard_product/infer.py). Timing includes model
preprocessing, input conversion, prediction and probability checks. ONNX Runtime
also checks the feature order, converts inputs to float32 and validates outputs
in its [CPU adapter](../poseguard_edge/runtime.py).

Video decoding, pose extraction, window construction, temporal smoothing, alert
delivery and HTTP requests are outside the timed region. Windows per second
cannot establish camera capacity or time to alert.

## Reproduce the comparison

Use Python 3.12 from the repository root. The benchmark loads a scikit-learn
joblib bundle. Only run it with trusted local artifacts. A digest checks data
consistency and cannot authenticate the publisher.

For a fresh experiment, install the offline dependencies, train once and export
a new release. Skip training and export if you already have a matching pair.
Keep the original training directory with that release.

```bash
python -m pip install -r requirements-edge.txt
python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir Output
python -m poseguard_edge.export --artifacts Output --registry models --version demo-v1
```

Run the serial comparison first. The JSON report goes to standard output and
optionally to a file. Give each run a distinct report path to preserve results.

```bash
python -m poseguard_edge.benchmark --artifacts Output --release models/demo-v1 \
  --batches 1 8 32 --warmup 20 --runs 1000 --workers 1 --output Output/benchmark.json
```

For a comparison with concurrent clients, repeat the same sweep under load.

```bash
python -m poseguard_edge.benchmark --artifacts Output --release models/demo-v1 \
  --batches 1 8 32 --warmup 20 --runs 1000 --workers 4 --output Output/benchmark-4.json
```

The checked-in [serial](measurements/cpu-1.json) and [concurrent](measurements/cpu-4.json) runs used the same random forest with 20 warmups per client and 1,000 measured requests per condition. Both ran on a shared Linux host with a four-CPU cgroup quota. Expect model hashes to change on a fresh build because the serialized artifacts include release and build metadata.

## Checks before timing

1. Verify the release and compare its recorded SHA-256 digests against
   `baseline_bundle.joblib` and `features.csv`. Check the model, preprocessing
   configuration, column order, row count and finite feature values.
2. For each requested batch size, score every row with both engines before
   timing. The last batch wraps to row zero. Count each original row once per
   batch size when measuring parity. The demo corpus contains all 61 training
   and holdout windows from six clips.
3. Require a maximum absolute fall probability difference of at most `1e-5`
   and zero classification changes at `score >= 0.50`. Use `--threshold` to
   check an alternative raw window cutoff. This check precedes smoothing and
   event creation.

Inspect `parity.checks` for the results by batch size. The overall disagreement
count sums those checks. A failed comparison returns exit code 1 with an empty
`results` array. Invalid CLI arguments or mismatched files return code 2.
Reference and candidate can agree on a false positive. This test measures
conversion fidelity and runtime behavior, with no estimate of clinical accuracy.

## How to read the timing results

- `--runs` specifies **total measured requests per engine and batch size**.
  Each request processes one full batch. Input batches follow file order and
  cycle through the same corpus. Repeated windows count toward throughput.
- `--workers` accepts 1–16 concurrent clients sharing a model in one process.
  Each client runs its own warmups, waits for all clients and submits its next
  request as soon as the previous one finishes. Workers split requests evenly,
  with any remainder assigned one at a time. ONNX intra-op and inter-op threads
  are fixed at one. Native BLAS and OpenMP thread pools are limited to one.
- `p50_ms`, `p95_ms` and `p99_ms` use individual **batch** durations measured
  with a monotonic clock and NumPy's linear percentile interpolation. Batch size
  one most closely represents a single ready window. Larger batches omit the
  time spent waiting for enough windows to arrive.
- `wall_seconds` spans the earliest measured client start through the last
  completion. Divide total requests or total windows by this interval to obtain
  `requests_per_second` and `windows_per_second`. Concurrent requests overlap.
  Setup, input assembly, loading, parity checks and warmup are excluded.

For a speed comparison, pair results at the same batch size and worker count.
Divide scikit-learn p50 by ONNX Runtime p50 for the median latency ratio. For
throughput, divide ONNX Runtime windows per second by the scikit-learn value.
Preserve the environment, settings and hashes with any published numbers.

The workload reuses a small corpus in memory and measures scikit-learn first
at each size. Shared CPU load, scheduling, cache state, container quotas and
power settings can all alter the results. A 100-request run offers little
evidence about the tail. Repeat longer runs on the intended host before setting
a latency target, then measure the full streaming pipeline separately.
