"""Window-scoring benchmark invariants. No speed targets on shared CI hosts."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from poseguard_edge import benchmark as bench


class ConstantModel:
    def __init__(self, p):
        self.p = p
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        return np.tile([1 - self.p, self.p], (len(X), 1))


def test_wrapping_and_warmup_exclusion(monkeypatch):
    pool = list(bench._batches(pd.DataFrame({"x": [1, 2, 3]}), 2))
    assert [batch.x.tolist() for batch in pool] == [[1, 2], [3, 1]]
    # Request durations of 2 and 4 ms over 10 ms of wall time.
    ticks = iter([0, 1, 3, 5, 9, 10])
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
    model = ConstantModel(0.2)
    result = bench._measure(model, pool, runs=2, warmup=3, workers=1)
    assert model.calls == 5
    assert result["requests"] == 2
    assert result["p50_ms"] == 3.0
    assert result["p95_ms"] == pytest.approx(3.9)
    assert result["p99_ms"] == pytest.approx(3.98)
    assert result["requests_per_second"] == 200
    assert result["windows_per_second"] == 400


@pytest.mark.parametrize(
    "baseline, candidate, flips",
    [
        (0.4999999, 0.5, 3),  # Tiny error changes decisions at the inclusive threshold.
        (0.8, 0.82, 0),  # Large numerical error despite the same decisions.
    ],
)
def test_parity_failure_reports_and_skips_timing(monkeypatch, capsys, baseline, candidate, flips):
    model = ConstantModel(candidate)
    release = SimpleNamespace(
        model=model,
        version="test",
        model_name="rf",
        sha256="graph",
        source_sha256="source",
        parity={"tolerance": 1e-5, "features_sha256": "csv"},
    )
    monkeypatch.setattr(bench, "load_release", lambda _: release)
    monkeypatch.setattr(bench, "version", lambda _: "test")
    monkeypatch.setattr(
        bench, "_inputs", lambda *_: (ConstantModel(baseline), pd.DataFrame({"x": [1, 2, 3]}))
    )
    status = bench.main(["--artifacts", "source", "--release", "release", "--batches", "2"])
    report = json.loads(capsys.readouterr().out)
    assert status == 1
    assert report["parity"]["threshold_disagreements"] == flips
    assert report["parity"]["passed"] is False
    assert report["results"] == []
    assert model.calls == 2


@pytest.mark.parametrize(
    "options",
    [
        {"runs": 0},
        {"workers": 17},
        {"runs": 1, "workers": 2},
        {"warmup": 0},
        {"batches": [0]},
        {"batches": [4, 4]},
        {"threshold": float("nan")},
    ],
)
def test_invalid_load_rejected_before_reading_models(options):
    with pytest.raises(ValueError):
        bench.benchmark(Path("missing"), Path("missing"), **options)


def test_real_release_with_concurrent_clients(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from poseguard_edge.export import export_release
    from train_fallvision_baseline_tqdm import main as train

    source = tmp_path / "trained"
    data = Path(__file__).resolve().parents[1] / "sample_data"
    train(["--data_root", str(data), "--output_dir", str(source), "--model", "logreg"])
    release = export_release(source, tmp_path / "registry", "test-v1")
    dest = tmp_path / "reports" / "report.json"
    capsys.readouterr()
    status = bench.main(
        [
            "--artifacts",
            str(source),
            "--release",
            str(release),
            "--runs",
            "5",
            "--workers",
            "2",
            "--warmup",
            "1",
            "--batches",
            "8",
            "64",
            "--output",
            str(dest),
        ]
    )
    assert status == 0
    report = json.loads(dest.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["parity"]["passed"] is True
    assert report["feature_rows"] == 61
    assert report["feature_columns"] == 153
    assert {item["rows"] for item in report["parity"]["checks"]} == {61}
    assert {(r["engine"], r["batch_size"]) for r in report["results"]} == {
        (name, n) for name in ["sklearn", "onnxruntime"] for n in [8, 64]
    }
    for row in report["results"]:
        assert row["requests"] == 5
        assert row["windows"] == row["batch_size"] * 5
        assert 0 < row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
        assert row["windows_per_second"] == pytest.approx(row["windows"] / row["wall_seconds"])
    with (source / "features.csv").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="features.csv"):
        bench.benchmark(source, release)
    (source / "baseline_bundle.joblib").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="baseline_bundle.joblib"):
        bench.benchmark(source, release)
