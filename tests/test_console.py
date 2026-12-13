"""Exercise the real dashboard with a disposable, locally trained model."""

import json
import os
from pathlib import Path
from shutil import copytree

import pytest

import train_fallvision_baseline_tqdm as training


def open_console(tmp_path):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]
    copytree(root / "sample_data", tmp_path / "sample_data")
    copytree(
        root / "poseguard_product",
        tmp_path / "poseguard_product",
        ignore=lambda _path, names: [
            n for n in names if n.endswith(".joblib") or n == "__pycache__"
        ],
    )
    training.main(
        [
            "--data_root",
            str(tmp_path / "sample_data"),
            "--output_dir",
            str(tmp_path / "Output"),
        ]
    )
    app = AppTest.from_file(
        str(tmp_path / "poseguard_product/app.py"), default_timeout=30
    ).run()
    assert not app.exception
    return app


def run_analysis(app):
    next(b for b in app.button if b.label == "Run analysis").click().run()
    assert not app.exception


def test_console_can_run_and_clears_stale_results(tmp_path):
    app = open_console(tmp_path)
    run_analysis(app)
    assert app.session_state["pg_result"].summary["n_windows"] == 5
    app.selectbox(key="pg_label").select("No Fall").run()
    assert not app.exception
    assert "pg_result" not in app.session_state


@pytest.mark.skipif(
    os.name != "posix", reason="Registry writers use POSIX directory locks"
)
def test_console_follows_verified_registry_and_clears_stale_results(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from poseguard_edge import registry
    from poseguard_edge.export import export_release

    app = open_console(tmp_path)
    models = tmp_path / "models"
    for version in ("v1", "v2"):
        export_release(tmp_path / "Output", models, version)
    active = registry.select(models, "v1")["active"]

    app.toggle(key="pg_custom_model").set_value(True).run()
    app.text_input(key="pg_artifacts_path").set_value(str(models)).run()
    run_analysis(app)
    result = app.session_state["pg_result"].summary
    assert result["runtime"] == "onnxruntime"
    assert result["model_sha256"] == active["sha256"]
    assert result["model_version"] == "v1"

    registry.select(models, "v2")
    app.run()
    assert "pg_result" not in app.session_state
    run_analysis(app)
    assert app.session_state["pg_result"].summary["model_version"] == "v2"
    registry.select(models)
    run_analysis(app)
    assert app.session_state["pg_result"].summary["model_version"] == "v1"

    # A bad pin must invalidate the cached release even at the same size and mtime.
    marker = models / registry.STATE
    info = marker.stat()
    state = registry.selection(models)
    state["active"]["sha256"] = "0" * 64
    marker.write_text(
        json.dumps(state, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    os.utime(marker, ns=(info.st_atime_ns, info.st_mtime_ns))
    run_analysis(app)
    assert "pg_result" not in app.session_state
    assert not app.session_state["pg_preflight"]["ready"]

    app.toggle(key="pg_custom_model").set_value(False).run()
    run_analysis(app)
    assert "model_sha256" not in app.session_state["pg_result"].summary
