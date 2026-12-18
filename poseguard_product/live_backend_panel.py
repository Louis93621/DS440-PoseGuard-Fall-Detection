"""Manual snapshots and event review for the local PoseGuard service."""

import re
from datetime import datetime
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st
from backend_client import BackendRequestError, PoseGuardBackendClient
from console_ui import facts, notice, readouts, section, title


def probability(value):
    return (
        f"{value:.1%}" if isinstance(value, (int, float)) and 0 <= value <= 1 else "—"
    )


def timestamp(value):
    if not isinstance(value, (int, float)):
        return "—"
    return datetime.fromtimestamp(value / 1000).strftime("%b %d, %H:%M:%S")


def private_snapshot(value):
    if isinstance(value, dict):
        return {
            key: private_snapshot(item)
            for key, item in value.items()
            if not key.endswith(("_path", "_error")) and key != "keypoints"
        }
    if isinstance(value, list):
        return [private_snapshot(item) for item in value]
    return value


REVIEW_STATES = {"PENDING": "Pending review", "ACKNOWLEDGED": "Acknowledged", "DISMISSED": "Dismissed"}
PUBLIC_LABEL = re.compile(r"[\w. +:-]{1,96}")
DIGEST = re.compile(r"[a-fA-F0-9]{64}")


def public(value):
    return value if isinstance(value, str) and PUBLIC_LABEL.fullmatch(value) else "—"


def count(value):
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else "—"


def evidence(event):
    """The same facts the Reviewer console shows before a decision."""
    info = event.get("metadata") or {}
    digest = info.get("model_sha256")
    return [
        ("Event ID", event.get("event_id")),
        ("Camera", public(event.get("camera_id"))),
        ("First evidence", timestamp(event.get("first_seen_ts_ms"))),
        ("Confirmed", timestamp(event.get("confirmed_at_ts_ms"))),
        ("Closed", timestamp(event.get("closed_at_ts_ms"))),
        ("Peak probability", probability(event.get("peak_probability"))),
        ("Positive windows", count(event.get("positive_windows"))),
        ("Threshold", probability(event.get("threshold"))),
        ("Model version", public(info.get("model_version"))),
        ("Runtime", public(info.get("runtime"))),
        ("SHA-256", digest if isinstance(digest, str) and DIGEST.fullmatch(digest) else "—"),
        ("Review", REVIEW_STATES.get(event.get("ack_status"), "—")),
    ]


def render_events(client, events):
    section("Confirmed events", f"{len(events)} recent")
    if not events:
        st.caption("No confirmed events in the review queue.")
        return
    rows = [
        {
            "Event": event["event_id"],
            "Confirmed": timestamp(event.get("confirmed_at_ts_ms")),
            "Peak": probability(event.get("peak_probability")),
            "Review": REVIEW_STATES.get(event.get("ack_status"), "—"),
        }
        for event in events
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    options = {item["event_id"]: item for item in events}
    selected = st.selectbox("Review event", list(options))
    event = options[selected]
    current = event.get("ack_status")
    # Every decision goes through the evidence: the facts come first, then the actions.
    section("Evidence", REVIEW_STATES.get(current, "—"))
    facts(evidence(event))
    if current == "DISMISSED":
        st.caption("This event was dismissed. The record is kept.")
        return
    notice(
        "Review",
        "Acknowledging saves the review decision locally. Dismissal keeps the record. "
        "If the event is active, dismissal also closes it and starts the cooldown.",
    )
    # Dismissal takes a second, explicit step, as in the Reviewer console.
    confirming = st.session_state.get("pg_dismiss_confirm") == selected
    ack, dismiss = st.columns(2)
    try:
        if ack.button(
            "Acknowledge",
            type="primary",
            disabled=current != "PENDING" or confirming,
            use_container_width=True,
        ):
            client.ack_event(selected)
            st.rerun()
        if not confirming:
            if dismiss.button("Dismiss", use_container_width=True, key="pg_dismiss"):
                st.session_state["pg_dismiss_confirm"] = selected
                st.rerun()
        else:
            notice(
                "Confirm dismissal",
                f"Dismiss {selected}? Select Confirm dismissal to continue, or Cancel to keep it open.",
                "warning",
            )
            confirm, cancel = st.columns(2)
            if confirm.button(
                "Confirm dismissal", use_container_width=True, key="pg_dismiss_confirmed"
            ):
                st.session_state.pop("pg_dismiss_confirm", None)
                client.dismiss_event(selected)
                st.rerun()
            if cancel.button("Cancel", use_container_width=True, key="pg_dismiss_cancel"):
                st.session_state.pop("pg_dismiss_confirm", None)
                st.rerun()
    except BackendRequestError:
        notice("Update failed", "Refresh the snapshot and try again.", "warning")


def render_live_backend_panel():
    banner = st.empty()
    with st.container(key="analysis_layout"):
        left, right = st.columns([1, 2.15], gap="medium")
    with left, st.container(border=True, key="connection"):
        section("Connection", "FastAPI")
        raw = st.text_input(
            "Backend URL", value="http://127.0.0.1:8010", key="pg_backend_base_url"
        ).strip()
        limit = st.slider("Recent events", 10, 100, 25, 5, key="pg_backend_event_limit")
        st.button(
            "Refresh snapshot", type="primary", use_container_width=True, key="pg_refresh"
        )
        st.caption(
            "Snapshots update on request. Open the Reviewer console to follow the stream continuously."
        )
        show_json = st.toggle("Show diagnostic JSON", key="pg_backend_show_raw")
    with right, st.container(border=True, key="live_panel"):
        try:
            url = urlsplit(raw)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username
                or url.query
                or url.fragment
            ):
                raise ValueError
            client = PoseGuardBackendClient(raw)
            status = client.get_status()
        except (BackendRequestError, ValueError):
            with banner.container():
                title("Live review", "Disconnected", "warning", [])
            section("Connect to the backend")
            notice(
                "Backend unavailable",
                "Check the address and start the local API. Then refresh this snapshot.",
                "warning",
            )
            st.caption(
                "From the project root, start a sample replay with the local model."
            )
            st.code(
                "python poseguard_backend/main.py sample_data/Fall/Bed/B_D_0001.mp4 "
                "--preserve-frames --baseline-bundle Output/baseline_bundle.joblib",
                language="bash",
                wrap_lines=True,
            )
            return

        left.link_button(
            "Open Reviewer console",
            client.base_url + "/reviewer/",
            icon=":material/open_in_new:",
            use_container_width=True,
        )
        worker = status.get("inference_worker") or {}
        manager = status.get("event_manager") or {}
        camera = status.get("camera") or {}
        result = status.get("latest_inference") or {}
        ready = status.get("inference_ready")
        with banner.container():
            title(
                "Live review",
                "Connected",
                "good",
                [
                    ("Runtime", worker.get("runtime", "Pose only")),
                    ("Model version", worker.get("model_version")),
                    ("SHA-256", (worker.get("model_sha256") or "—")[:10]),
                ],
            )
        section("Pipeline snapshot", datetime.now().strftime("%H:%M:%S"))
        st.html(
            readouts(
                [
                    ("Pipeline", "Ready" if status.get("ready") else "Not ready"),
                    (
                        "Event state",
                        manager.get("state", "—").title() if ready else "—",
                    ),
                    (
                        "Fall probability",
                        probability(result.get("fall_probability")) if ready else "—",
                    ),
                    (
                        "Prediction",
                        result.get("predicted_label_name") if ready else "—",
                    ),
                ],
                "pg-strip",
            )
        )
        if worker and not ready:
            notice(
                "Inference unavailable",
                "Check the stream and refresh for a current prediction.",
                "warning",
            )
        payload = {}
        if status.get("event_ready"):
            try:
                payload = client.get_events(limit=limit)
                render_events(client, payload.get("items") or [])
            except BackendRequestError:
                notice("Queue unavailable", "Refresh the snapshot to retry.", "warning")
        else:
            st.caption("The event manager is disabled for this stream.")
        with st.expander("Pipeline details"):
            facts(
                [
                    ("Camera", camera.get("camera_id")),
                    (
                        "Connection",
                        "Connected" if camera.get("connected") else "Disconnected",
                    ),
                    ("Target FPS", camera.get("target_fps")),
                    ("Frames emitted", camera.get("frames_emitted")),
                    ("Frames skipped", camera.get("frames_skipped")),
                    ("Window index", result.get("window_index")),
                    ("Threshold", probability(worker.get("threshold"))),
                    ("Current event", manager.get("current_event_id")),
                    (
                        "Cooldown",
                        "Active" if manager.get("in_cooldown") else "Inactive",
                    ),
                    (
                        "Last confirmed event",
                        (manager.get("last_confirmed_event") or {}).get("event_id"),
                    ),
                    (
                        "Worker error",
                        "Check server logs"
                        if status.get("last_error")
                        else "None reported",
                    ),
                ]
            )
        if show_json:
            st.caption("Source paths, raw error messages and keypoints are omitted.")
            st.json(
                private_snapshot({"status": status, "events": payload}), expanded=False
            )
