"""Render only coordinates and model outputs from the selected sequence."""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from poseguard_core import KEYPOINT_SLUG, KEYPOINTS, SKELETON_EDGES

TEAL = "#00796c"
INK = "#28485f"
GOLD = "#a45b03"


def pose_view(sequence, frame, threshold):
    """Use a constant scale across frames, keeping low-confidence joints out of view."""
    row = sequence.loc[sequence.Frame == frame].iloc[0]
    coords = {}
    visible = []
    for kp in KEYPOINTS:
        slug = KEYPOINT_SLUG[kp]
        position = sequence[[slug + "_x", slug + "_y"]].to_numpy(float)
        mask = (sequence[slug + "_conf"].to_numpy() >= threshold) & np.isfinite(
            position
        ).all(axis=1)
        visible.append(position[mask])
        x, y, conf = (row[slug + suffix] for suffix in ("_x", "_y", "_conf"))
        if math.isfinite(x) and math.isfinite(y) and conf >= threshold:
            coords[kp] = (x, y, conf)

    if coords:
        points = np.concatenate(visible)
        low, high = points.min(axis=0), points.max(axis=0)
        cx, cy = (high + low) * 0.5
        scale = min(
            550 / max(high[0] - low[0], 0.001), 268 / max(high[1] - low[1], 0.001)
        )
        positions = {
            kp: (320 + (x - cx) * scale, 160 + (y - cy) * scale)
            for kp, (x, y, _) in coords.items()
        }
        paths, joints = [], []
        for a, b in SKELETON_EDGES:
            if a in positions and b in positions:
                ax, ay = positions[a]
                bx, by = positions[b]
                paths.append(f"M{ax:.2f} {ay:.2f}L{bx:.2f} {by:.2f}")
        for name, (x, y) in positions.items():
            joints.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5">'
                f"<title>{name} · {coords[name][2]:.1%} confidence</title></circle>"
            )
        visual = (
            '<svg viewBox="0 0 640 320" preserveAspectRatio="xMidYMid meet" role="img" '
            f'aria-label="Pose at frame {int(frame)}">'
            f'<path d="{" ".join(paths)}" stroke="#63e6c6" stroke-width="3.5" fill="none"/>'
            f'<g fill="#f4fffd" stroke="#168f80" stroke-width="2">{"".join(joints)}</g></svg>'
        )
    else:
        visual = "<span>No joints meet the confidence threshold.</span>"
    st.markdown(
        f'<div class="pg-pose">{visual}<small>Keypoints only</small>'
        f"<small>Frame {int(frame):,}</small></div>",
        unsafe_allow_html=True,
    )
    return len(coords)


def _plot(fig, height, x_label):
    fig.update_layout(
        height=height,
        margin={"l": 48, "r": 14, "t": 40, "b": 46},
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font={"color": "#526974", "family": "Arial, sans-serif", "size": 12},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
    )
    fig.update_xaxes(title=x_label, showgrid=False, zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor="#dee8ea", zeroline=False, fixedrange=True)
    st.plotly_chart(
        fig, theme=None, use_container_width=True, config={"displayModeBar": False}
    )


def score_chart(result):
    data = result.window_results
    threshold = result.summary["alert_config"]["window_threshold"]
    fig = go.Figure()
    for key, name, color in (
        ("fall_probability", "Raw", INK),
        ("smoothed_probability", "Smoothed", TEAL),
    ):
        fig.add_trace(
            go.Scatter(
                x=data.window_index,
                y=data[key],
                name=name,
                mode="lines+markers" if len(data) < 60 else "lines",
                line={
                    "color": color,
                    "width": 2.5,
                    "dash": "dot" if name == "Raw" else "solid",
                },
                marker={"size": 7},
                hovertemplate="%{y:.1%}<extra></extra>",
            )
        )
    for event in result.events:
        fig.add_vrect(
            x0=event["start_window_index"] - 0.16,
            x1=event["end_window_index"] + 0.16,
            fillcolor="#fdf3ef",
            line_width=0,
            layer="below",
        )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_width=1.5,
        line_color=GOLD,
        annotation_text=f"Threshold {threshold:.0%}",
        annotation_font_color=GOLD,
        annotation_position="bottom left" if threshold > 0.7 else "top left",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=0.25)
    fig.update_xaxes(dtick=1 if len(data) < 11 else None, range=[-0.2, len(data) - 0.8])
    _plot(fig, 300, "Window index")


def motion_chart(features, frame):
    fig = go.Figure()
    for key, name, color in (
        ("collapse", "Collapse", INK),
        ("torso_horizontalness", "Torso alignment", TEAL),
    ):
        fig.add_trace(
            go.Scatter(
                x=features.Frame,
                y=features[key],
                mode="lines",
                line={"color": color, "width": 2},
                name=name,
                hovertemplate="%{y:.3f}<extra></extra>",
            )
        )
    fig.add_vline(x=frame, line_color=GOLD, line_dash="dot", line_width=1.5)
    _plot(fig, 246, "Frame")
