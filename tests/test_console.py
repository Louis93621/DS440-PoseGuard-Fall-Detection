"""Exercise the real dashboard with a disposable, locally trained model."""
from pathlib import Path
from shutil import copytree

import pytest

import train_fallvision_baseline_tqdm as training


def test_console_can_run_and_clears_stale_results(tmp_path):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    root = Path(__file__).resolve().parents[1]
    copytree(root / "sample_data", tmp_path / "sample_data")
    copytree(root / "poseguard_product", tmp_path / "poseguard_product",
             ignore=lambda _path, names: [n for n in names if n.endswith(".joblib") or n == "__pycache__"])
    training.main(["--data_root", str(tmp_path / "sample_data"), "--output_dir", str(tmp_path / "Output")])
    app = AppTest.from_file(str(tmp_path / "poseguard_product/app.py"), default_timeout=30).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Run analysis").click().run()
    assert not app.exception
    assert app.session_state["pg_result"].summary["n_windows"] == 5
    app.selectbox(key="pg_label").select("No Fall").run()
    assert not app.exception
    assert "pg_result" not in app.session_state
