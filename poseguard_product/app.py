"""Review a local keypoint sequence and inspect alert decisions."""

from __future__ import annotations

import json
import pickle
import sys
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for folder in (APP_DIR.parent, APP_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from console_charts import motion_chart, pose_view, score_chart
from console_ui import facts, footer, header, notice, readouts, safe, section, title
from infer import load_baseline_artifacts, predict_sequence
from poseguard_core import REQUIRED_COLUMNS, long_pose_csv_to_wide_sequence
from postprocess import AlertConfig


@st.cache_resource(show_spinner=False)
def load_artifacts_cached(path, revision):
    if revision and revision[0] == "registry":
        from poseguard_edge.registry import load_active

        release = load_active(path)
        if (release.version, release.sha256) != revision[1:3]:
            raise ValueError("Active release changed during load")
        return release
    return load_baseline_artifacts(path)


def file_revision(path):
    try:
        info = path.stat()
        return info.st_mtime_ns, info.st_size
    except OSError:
        return None


def registry_path(path):
    if not path or not path.is_dir():
        return False
    marker = path / ".selection.json"
    return marker.exists() or marker.is_symlink()


def model_revision(path):
    if registry_path(path):
        from poseguard_edge.registry import selection

        active = selection(path)["active"]
        folder = path / active["version"]
        return (
            "registry",
            active["version"],
            active["sha256"],
            file_revision(folder / "manifest.json"),
            file_revision(folder / "model.onnx"),
        )
    if path and path.is_dir():
        return tuple(
            (p.name, file_revision(p))
            for p in sorted(path.iterdir())
            if p.suffix in {".joblib", ".json"}
        )
    return file_revision(path) if path else None


def packaged_bundle():
    for folder in (
        APP_DIR.parent / "Output",
        APP_DIR,
        APP_DIR / "models",
        APP_DIR / "artifacts",
        APP_DIR / "Output_v2",
    ):
        path = folder / "baseline_bundle.joblib"
        if path.is_file():
            return path
    return None


@st.cache_data(show_spinner=False, ttl=30)
def catalog(root):
    rows = []
    if root.is_dir():
        for path in sorted(root.rglob("*_keypoints.csv")):
            rel = path.relative_to(root)
            rows.append(
                {
                    "label": rel.parts[0] if len(rel.parts) > 1 else "Unlabeled",
                    "scene": rel.parts[1] if len(rel.parts) > 2 else "Other",
                    "package": "/".join(rel.parts[2:-1]) or "Default",
                    "filename": path.name,
                    "path": path,
                }
            )
    return pd.DataFrame(rows)


def user_path(value):
    path = Path(value.strip())
    try:
        return path.expanduser()
    except RuntimeError:
        return path


def dataset_controls():
    with st.expander("Dataset options"):
        directory = st.text_input(
            "Dataset root",
            key="pg_data_root",
            placeholder="Use sample_data",
            help="Leave blank for the bundled samples. The app finds files ending in _keypoints.csv.",
        )
        demo = st.toggle(
            "Demo mode",
            key="pg_demo_mode",
            help="Choose a standing fall clip when available.",
        )
        if st.button("Rescan dataset"):
            catalog.clear()

    root = user_path(directory) if directory.strip() else APP_DIR.parent / "sample_data"
    items = catalog(root)
    if items.empty:
        st.caption("No keypoint files found. Check the dataset folder or upload a CSV.")
        return None
    if demo:
        preferred = items[(items.label == "Fall") & (items.scene == "Stand")]
        path = (preferred if not preferred.empty else items).iloc[0].path
        notice("Demo sequence", path.name)
        return path

    label_col, scene_col = st.columns(2)
    label = label_col.selectbox("Label", sorted(items.label.unique()), key="pg_label")
    items = items[items.label == label]
    scene = scene_col.selectbox("Scene", sorted(items.scene.unique()), key="pg_scene")
    items = items[items.scene == scene]
    if items.package.nunique() > 1:
        package = st.selectbox("Package", sorted(items.package.unique()), key="pg_pack")
        items = items[items.package == package]
    filename = st.selectbox("Sequence", items.filename.tolist(), key="pg_filename")
    return items[items.filename == filename].iloc[0].path


def source_controls():
    section("Input sequence", "CSV")
    modes = ["Dataset", "Upload", "File path"]
    mode = st.radio(
        "Sequence source",
        modes,
        key="pg_source_mode",
        horizontal=True,
        label_visibility="collapsed",
    )
    source = None
    if mode == "Dataset":
        source = dataset_controls()
    elif mode == "Upload":
        source = st.file_uploader(
            "Upload a keypoints CSV", type=["csv"], key="pg_upload"
        )
        st.caption(
            "One row per joint. Required columns are Frame, Keypoint, X, Y and Confidence."
        )
    else:
        raw = st.text_input(
            "CSV path", key="pg_csv_path", placeholder="Path to a local keypoints CSV"
        )
        source = user_path(raw) if raw.strip() else None
    st.html(
        '<div class="pg-note">Pose coordinates only. No video upload required.</div>'
    )
    run = st.button("Run analysis", type="primary", use_container_width=True, key="pg_run")
    check, clear = st.columns(2)
    return (
        source,
        run,
        check.button("System check", use_container_width=True),
        clear.button("Clear outputs", use_container_width=True),
    )


def model_controls():
    packaged = packaged_bundle()
    with st.expander("Model settings", expanded=packaged is None):
        if packaged and not st.toggle("Use a custom model", key="pg_custom_model"):
            st.caption("Using the local baseline bundle.")
            return packaged
        st.caption("Only open trusted joblib files. Loading a bundle can execute code.")
        raw = st.text_input(
            "Model bundle, training output or registry",
            key="pg_artifacts_path",
            placeholder="Output or models",
        )
        st.caption(
            "For ONNX, install requirements-edge.txt and select the registry folder "
            "containing .selection.json."
        )
        return user_path(raw) if raw.strip() else None


def alert_controls():
    with st.expander("Alert settings"):
        threshold = st.slider(
            "Window threshold", 0.05, 0.95, 0.50, 0.01, key="pg_window_threshold"
        )
        run = st.slider("Minimum positive run", 1, 8, 3, key="pg_min_positive_run")
        smoothing = st.slider(
            "Probability smoothing", 1, 9, 3, key="pg_probability_smoothing"
        )
        gap = st.slider("Merge gap (windows)", 0, 5, 1, key="pg_merge_gap_windows")
        cooldown = st.slider("Cooldown (windows)", 0, 8, 3, key="pg_cooldown_windows")
    return AlertConfig(
        window_threshold=threshold,
        min_positive_run=run,
        probability_smoothing=smoothing,
        merge_gap_windows=gap,
        cooldown_windows=cooldown,
    )


def prepare_preview(source):
    """Bound the preview read. Keep uploads and derived poses in this session only."""
    if source is None:
        return None, None, None
    if isinstance(source, Path) and (
        source.suffix.lower() != ".csv" or not source.is_file()
    ):
        return None, None, "Select an existing keypoints CSV on the server."
    try:
        if not isinstance(source, Path):
            source.seek(0)
        data = pd.read_csv(source, nrows=2001)
        data.columns = data.columns.str.strip()
        missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
        if missing:
            return None, None, "Missing required columns — " + ", ".join(missing)
        preview, _ = long_pose_csv_to_wide_sequence(
            data.iloc[:2000], collect_diag=False, interpolate=False
        )
        return preview, len(data) > 2000, None
    except (OSError, ValueError, UnicodeError, OverflowError):
        return (
            None,
            None,
            "Check the CSV encoding, integer frame IDs, joint names and confidence values (0–1).",
        )


def render_preview(preview, limited, message, threshold):
    section("Pose preview", "First 2,000 rows" if limited else "Selected sequence")
    if preview is None:
        if message:
            notice("Check the input", message, "warning")
        else:
            notice(
                "Choose a sequence",
                "Browse local samples, upload a CSV or enter a file path.",
            )
        st.code("Frame,Keypoint,X,Y,Confidence", language="csv")
        st.caption(
            "Each row describes one joint. Coordinates must be numeric and confidence must be between 0 and 1."
        )
        return

    frames = preview.Frame.to_list()
    conf = preview.filter(regex="_conf$")
    default = int(conf.mean(axis=1).idxmax())
    marker = st.empty()
    frame = (
        st.select_slider(
            "Preview frame",
            options=frames,
            value=frames[default],
            key="pg_preview_frame",
        )
        if len(frames) > 1
        else frames[0]
    )
    with marker.container():
        visible = pose_view(preview, frame, threshold)
    mean = conf.iloc[frames.index(frame)].mean()
    st.html(
        readouts(
            [
                ("Preview frames", f"{len(frames):,}"),
                ("Visible joints", f"{visible} / 17"),
                ("Mean confidence", f"{mean:.1%}"),
                ("Confidence cutoff", f"{threshold:.0%}"),
            ]
        )
    )


def decision_notice(result):
    """Say in words why the policy did or did not raise an alert."""
    config = result.summary["alert_config"]
    policy = f"{config['min_positive_run']} consecutive windows at {config['window_threshold']:.0%}"
    if result.summary["decision"] == "Insufficient windows":
        notice(
            "Insufficient windows",
            "This clip is too short to meet the minimum positive run.",
            "warning",
        )
    elif not result.events:
        notice(
            "No alert triggered",
            "The smoothed scores did not meet the current alert policy.",
        )
    else:
        count = len(result.events)
        notice(
            "Fall alert",
            f"{count} {'event meets' if count == 1 else 'events meet'} the alert policy "
            f"({policy}). Review each one in Events.",
            "danger",
        )


def event_details(result):
    if not result.events:
        st.caption("No events under the current alert policy.")
    for event in result.events:
        section(
            f"Event {event['event_id']}", f"{event['severity'].capitalize()} severity"
        )
        st.html(
            readouts(
                [
                    ("Frames", f"{event['frame_start']}–{event['frame_end']}"),
                    (
                        "Window indices",
                        f"{event['start_window_index']}–{event['end_window_index']}",
                    ),
                    ("Peak score", f"{event['max_probability']:.1%}"),
                    ("Mean score", f"{event['mean_probability']:.1%}"),
                ],
                "pg-strip",
            )
        )


def playback(result):
    frames = result.wide_sequence.Frame.to_list()
    if result.events:
        focus = st.selectbox(
            "Focus range",
            [None, *range(len(result.events))],
            format_func=lambda i: "Entire sequence" if i is None else f"Event {i + 1}",
            key="pg_focus",
        )
        if focus is not None:
            event = result.events[focus]
            frames = [
                f for f in frames if event["frame_start"] <= f <= event["frame_end"]
            ]
    peak = result.window_results.loc[
        result.window_results.fall_probability.idxmax(), "frame_start"
    ]
    initial = int(peak) if peak in frames else frames[0]
    frame = (
        st.select_slider("Frame", options=frames, value=initial, key="pg_frame")
        if len(frames) > 1
        else initial
    )
    pose_view(
        result.wide_sequence, frame, result.summary["baseline_config"]["conf_threshold"]
    )
    row = result.frame_features.loc[result.frame_features.Frame == frame].iloc[0]
    st.html(
        readouts(
            [
                ("Collapse", f"{row.collapse:.3f}"),
                ("Torso alignment", f"{row.torso_horizontalness:.3f}"),
                ("Confidence", f"{row.mean_conf:.1%}"),
                ("Confident joints", f"{row.confident_ratio:.1%}"),
                ("Relative height", f"{row.height_n:.3f}"),
            ]
        )
    )
    motion_chart(result.frame_features, frame)


def diagnostics(result, artifacts):
    config = result.summary["alert_config"]
    section("Run details", result.csv_path)
    facts(
        [
            ("Frames processed", result.summary["n_frames"]),
            ("Model inputs", result.summary["feature_count"]),
            ("Positive windows", f"{result.summary['positive_window_ratio']:.1%}"),
            ("Window threshold", f"{config['window_threshold']:.0%}"),
            ("Minimum run", config["min_positive_run"]),
            ("Smoothing length", config["probability_smoothing"]),
            ("Merge gap", config["merge_gap_windows"]),
            ("Cooldown", config["cooldown_windows"]),
        ]
    )
    if "model_sha256" in result.summary:
        section("Model release", "ONNX Runtime")
        facts(
            [
                ("Version", result.summary["model_version"]),
                ("SHA-256", result.summary["model_sha256"]),
            ]
        )
    metrics = artifacts.metrics_summary or {}
    if metrics:
        section("Baseline validation", "Window-level metrics")
        st.html(
            readouts(
                [
                    (
                        name,
                        f"{metrics[key]:.1%}" if metrics.get(key) is not None else "—",
                    )
                    for name, key in (
                        ("Precision", "precision"),
                        ("Recall", "recall"),
                        ("F1", "f1"),
                    )
                ]
            )
        )
        st.caption(
            "These values describe the model's evaluation split. A small sample cannot establish clinical performance."
        )


def exports(result, artifacts, elapsed):
    section("Download results")
    st.caption(
        "Exports can identify the sequence and contain sensitive pose or event data. Review files before sharing."
    )
    report = {
        "generated_at": st.session_state.pg_completed_at,
        "source_label": result.csv_path,
        "csv_path": result.csv_path,
        "sequence_id": result.sequence_id,
        **result.summary,
        "runtime_seconds": elapsed,
        "events": result.events,
        "baseline_metrics": artifacts.metrics_summary,
        "preflight": st.session_state.pg_preflight,
        "privacy_statement": "Playback uses keypoints. No raw video is included.",
    }
    plain = "\n".join(
        [
            "PoseGuard session report",
            f"Sequence  {result.csv_path}",
            f"Decision  {report['decision']}",
            f"Events  {report['n_events']}",
            f"Frames  {report['n_frames']}",
            f"Windows  {report['n_windows']}",
            f"Peak score  {report['max_window_probability']:.1%}",
            f"Runtime  {elapsed:.2f} s",
            report["privacy_statement"],
        ]
    )
    files = [
        (
            "Prediction JSON",
            "prediction.json",
            json.dumps(result.to_serializable(), indent=2),
            "application/json",
        ),
        (
            "Windows CSV",
            "windows.csv",
            result.window_results.to_csv(index=False),
            "text/csv",
        ),
        (
            "Frames CSV",
            "frames.csv",
            result.wide_sequence.to_csv(index=False),
            "text/csv",
        ),
        (
            "Session report",
            "session_report.json",
            json.dumps(report, indent=2),
            "application/json",
        ),
        ("Plain-text summary", "session_report.txt", plain, "text/plain"),
    ]
    for name, suffix, data, mime in files:
        st.download_button(
            name,
            data=data,
            file_name=f"{result.sequence_id}_{suffix}",
            mime=mime,
            use_container_width=True,
            on_click="ignore",
        )


def render_results(result, artifacts, elapsed):
    summary = result.summary
    alert = summary["alert"]
    tone = (
        "danger"
        if alert
        else "warning"
        if summary["decision"] == "Insufficient windows"
        else "good"
    )
    decision = (
        "Fall alert"
        if alert
        else "Insufficient windows"
        if tone == "warning"
        else "No alert"
    )
    st.html(
        f'<div class="pg-section"><h2>Analysis results</h2>'
        f'<span class="pg-status {tone}">{safe(decision)}</span></div>'
    )
    st.html(
        readouts(
            [
                ("Peak score", f"{summary['max_window_probability']:.1%}"),
                ("Events", summary["n_events"]),
                ("Windows", summary["n_windows"]),
                ("Frames", summary["n_frames"]),
                ("Runtime", f"{elapsed:.2f} s"),
            ],
            "pg-strip",
        )
    )
    overview, player, events, details, downloads = st.tabs(
        ["Overview", "Playback", "Events", "Details", "Exports"]
    )
    with overview:
        section(
            "Fall probability",
            "Shaded regions show alert windows" if alert else "By window",
        )
        score_chart(result)
        decision_notice(result)
    with player:
        playback(result)
    with events:
        event_details(result)
        section("Window scores", f"{len(result.window_results)} windows")
        cols = [
            "window_index",
            "frame_start",
            "frame_end",
            "fall_probability",
            "smoothed_probability",
            "binary_prediction",
            "predicted_label",
        ]
        st.dataframe(
            result.window_results[cols].round(4),
            hide_index=True,
            use_container_width=True,
            column_config={
                "window_index": "Window",
                "frame_start": "First frame",
                "frame_end": "Last frame",
                "fall_probability": "Score",
                "smoothed_probability": "Smoothed",
                "binary_prediction": "Smoothed at or above threshold",
                "predicted_label": "Label",
            },
        )
    with details:
        diagnostics(result, artifacts)
    with downloads:
        exports(result, artifacts, elapsed)


def clear_results():
    for key in (
        "pg_result",
        "pg_runtime_seconds",
        "pg_completed_at",
        "pg_error",
        "pg_focus",
        "pg_frame",
    ):
        st.session_state.pop(key, None)


def main():
    header()
    banner = st.empty()
    with st.container(key="analysis_layout"):
        sidebar, workspace = st.columns([1, 2.15], gap="medium")
    with sidebar, st.container(border=True, key="source_panel"):
        source, run, check, clear = source_controls()
        st.divider()
        policy = alert_controls()
        path = model_controls()

    model = None
    try:
        version = model_revision(path)
        if path and version is not None:
            model = load_artifacts_cached(path, version)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        EOFError,
        IndexError,
        AttributeError,
        pickle.UnpicklingError,
    ):
        version = None
    items = []
    if model:
        model_name = {"rf": "Random forest", "logreg": "Logistic regression"}.get(
            model.model_name, model.model_name
        )
        items = [
            ("Classifier", model_name),
            ("Window", f"{model.config['window']} frames"),
            ("Stride", f"{model.config['stride']} frames"),
            ("Features", len(model.feature_columns)),
        ]
        if hasattr(model, "sha256"):
            items.insert(0, ("ONNX release", model.version))
    with banner.container():
        title(
            "Offline analysis",
            "Model ready" if model else "Model needed",
            "good" if model else "warning",
            items,
        )

    state = st.session_state
    revision = (
        (source, file_revision(source))
        if isinstance(source, Path)
        else getattr(source, "file_id", None)
    )
    selection = (revision, path, version, policy.to_dict())
    if state.get("pg_selection") != selection or clear:
        clear_results()
        state.pg_selection = selection
        state.pop("pg_preflight", None)
        state.pop("pg_preview_frame", None)
    if (
        state.get("pg_preview_source") != revision
        or "pg_preview" not in state
        or run
        or check
    ):
        state.pg_preview = prepare_preview(source)
        state.pg_preview_source = revision
    preview, limited, error = state.pg_preview
    frame_count = len(preview) if preview is not None else 0
    insufficient = (
        model and not limited and frame_count and frame_count < model.config["window"]
    )
    ready = bool(model and frame_count and not insufficient)
    if run or check:
        state.pg_preflight = {"ready": ready, "status": "ready" if ready else "blocked"}
    if run:
        clear_results()
        if ready:
            try:
                if isinstance(source, BytesIO):
                    source.seek(0)
                started = time.perf_counter()
                with workspace, st.spinner("Scoring the sequence…"):
                    outcome = predict_sequence(source, model, policy)
                state.pg_runtime_seconds = time.perf_counter() - started
                state.pg_completed_at = datetime.now().isoformat(timespec="seconds")
                state.pg_result = outcome
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                ArithmeticError,
                RuntimeError,
            ):
                state.pg_error = "Check the complete CSV for invalid joints, confidence values or missing frames. Verify that the local model matches the feature schema."

    with workspace, st.container(border=True, key="stage"):
        if not model and registry_path(path):
            notice(
                "Release unavailable",
                "Verify the active ONNX release in the selected registry and install the edge dependencies.",
                "warning",
            )
            st.code("python -m pip install -r requirements-edge.txt", language="bash")
        elif not model:
            notice(
                "Model unavailable",
                "Choose a trusted bundle in Model settings or train the included example from the project root.",
                "warning",
            )
            st.code(
                "python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir Output",
                language="bash",
            )
        if insufficient:
            notice(
                "Sequence too short",
                f"The model needs {model.config['window']} frames. This file has {frame_count}.",
                "warning",
            )
        if check or (run and not ready):
            section("System check", "Passed" if ready else "Needs attention")
            facts(
                [
                    ("Model", "Loaded" if model else "Missing or invalid"),
                    (
                        "Input",
                        "Valid preview" if frame_count else "Select a valid file",
                    ),
                    ("Preview frames", frame_count),
                    (
                        "Alert policy",
                        f"{policy.min_positive_run} consecutive windows at {policy.window_threshold:.0%}",
                    ),
                ]
            )
        if state.get("pg_error"):
            notice("Analysis could not finish", state.pg_error, "warning")
        if "pg_result" in state:
            render_results(state.pg_result, model, state.pg_runtime_seconds)
        else:
            render_preview(
                preview,
                limited,
                error,
                float(model.config["conf_threshold"]) if model else 0.20,
            )
    footer()


main()
