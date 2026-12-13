"""Render only coordinates and model outputs from the selected sequence."""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from poseguard_core import KEYPOINT_SLUG, KEYPOINTS, SKELETON_EDGES

ICE = "#85e6ff"
VIOLET = "#a28eff"
TEXT = "#d3ddfa"


def _joint_color(name):
    if name.startswith("Left"):
        return ICE
    if name.startswith("Right"):
        return VIOLET
    return TEXT


def _joint_callouts(positions, coords):
    """Label a shoulder and a knee when there is room beside the pose."""
    labels = []
    for joint, side in (("Shoulder", 1), ("Knee", -1)):
        options = [name for name in positions if name.endswith(joint)]
        if not options:
            continue
        name = max(options, key=lambda n: side * positions[n][0])
        x, y = positions[name]
        # Wide or reclining poses can extend across the annotation area.
        if any(side * (px - 260) > 136 for px, _ in positions.values()):
            continue
        if not -25 <= side * (x - 260) <= 98 or not 55 < y < 246:
            continue
        end = 260 + 162 * side
        level = y - side * 22
        color = _joint_color(name)
        anchor = "start" if side > 0 else "end"
        labels.append(
            f'<g class="pg-guide" fill="{color}" text-anchor="{anchor}">'
            f'<path d="M{x:.2f} {y:.2f}l{side * 22} {-side * 22}H{end}" stroke="{color}" '
            'stroke-opacity=".66" fill="none" stroke-width=".9"/>'
            f'<text x="{end + side * 6}" y="{level - 2:.2f}">{name.upper()}</text>'
            f'<text x="{end + side * 6}" y="{level + 12:.2f}" fill="#bec9de">{coords[name][2]:.1%}</text></g>'
        )
    return "".join(labels)


def pose_view(sequence, frame, threshold):
    """Use a constant scale across frames, keeping low-confidence joints out of view."""
    current = int(np.flatnonzero(sequence.Frame.to_numpy() == frame)[0])
    row = sequence.iloc[current]
    trail = []
    coords = {}
    visible = []
    for kp in KEYPOINTS:
        slug = KEYPOINT_SLUG[kp]
        position = sequence[[slug + "_x", slug + "_y"]].to_numpy(float)
        mask = (sequence[slug + "_conf"].to_numpy() >= threshold) & np.isfinite(
            position
        ).all(axis=1)
        visible.append(position[mask])
        if kp.endswith(("Ankle", "Wrist")):
            for i in range(max(0, current - 8), current):
                if mask[i]:
                    trail.append((kp, *position[i], current - i))
        x, y, conf = (row[slug + suffix] for suffix in ("_x", "_y", "_conf"))
        if math.isfinite(x) and math.isfinite(y) and conf >= threshold:
            coords[kp] = (x, y, conf)

    if coords:
        points = np.concatenate(visible)
        low, high = points.min(axis=0), points.max(axis=0)
        cy = (high[1] + low[1]) * 0.5
        scale = min(
            500 / max(high[0] - low[0], 0.001), 282 / max(high[1] - low[1], 0.001)
        )
        # Follow the subject horizontally without losing the vertical fall motion.
        xs = [x for x, _, _ in coords.values()]
        cx = (min(xs) + max(xs)) * 0.5
        positions = {
            kp: (260 + (x - cx) * scale, 161 + (y - cy) * scale)
            for kp, (x, y, _) in coords.items()
        }
        paths, joints, dots = [], [], []
        for name, x, y, age in trail:
            px, py = 260 + (x - cx) * scale, 161 + (y - cy) * scale
            dots.append(
                f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.9" '
                f'fill="{_joint_color(name)}" opacity="{(9 - age) / 11:.2f}"/>'
            )
        for a, b in SKELETON_EDGES:
            if a in positions and b in positions:
                ax, ay = positions[a]
                bx, by = positions[b]
                color = _joint_color(b) if a.split()[0] == b.split()[0] else TEXT
                paths.append(
                    f'<path d="M{ax:.2f} {ay:.2f}L{bx:.2f} {by:.2f}" stroke="{color}"/>'
                )
        for name, (x, y) in positions.items():
            radius = 3 if name.endswith(("Eye", "Ear", "Nose")) else 5
            color = _joint_color(name)
            joints.append(
                f'<g transform="translate({x:.2f} {y:.2f})">'
                f"<title>{name} · {coords[name][2]:.1%} confidence</title>"
                f'<circle r="{radius}" fill="#080d19" stroke="{color}" stroke-width="1.9"/>'
                f'<circle r="{radius / 2.7:.2f}" fill="#ffffff"/></g>'
            )
        visual = (
            '<svg viewBox="0 0 520 320" preserveAspectRatio="xMidYMid meet" role="img" '
            f'aria-label="Pose at frame {int(frame)}">'
            f"{''.join(dots)}"
            f"{_joint_callouts(positions, coords)}"
            f'<g stroke-width="3.4" stroke-linecap="round">{"".join(paths)}</g>'
            f"{''.join(joints)}</svg>"
        )
    else:
        visual = "<span>No joints meet the confidence threshold.</span>"
    trail_label = "<span>Recent motion</span>" if coords and trail else ""
    st.markdown(
        f'<div class="pg-pose"><div class="pg-axes"></div>{visual}'
        f"<small>Keypoints only</small><small>Frame {int(frame):04d}</small>"
        '<div class="pg-legend"><span>Left</span><span>Right</span>'
        f"{trail_label}</div></div>",
        unsafe_allow_html=True,
    )
    return len(coords)


def _plot(fig, height, x_label):
    fig.update_layout(
        height=height,
        margin={"l": 48, "r": 14, "t": 40, "b": 46},
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#080d19",
        hoverlabel={
            "bgcolor": "#17233e",
            "font_color": "#f4f6ff",
            "bordercolor": "#344b71",
        },
        font={
            "color": "#a4b4d4",
            "family": "IBM Plex Sans, Arial, sans-serif",
            "size": 12,
        },
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
    )
    fig.update_xaxes(title=x_label, showgrid=False, zeroline=False, fixedrange=True)
    for axis in (fig.update_xaxes, fig.update_yaxes):
        axis(tickfont={"family": "IBM Plex Mono, monospace", "size": 11})
    fig.update_yaxes(gridcolor="#2a354b", zeroline=False, fixedrange=True)
    st.plotly_chart(
        fig, theme=None, use_container_width=True, config={"displayModeBar": False}
    )


def score_chart(result):
    data = result.window_results
    threshold = result.summary["alert_config"]["window_threshold"]
    fig = go.Figure()
    for key, name, color in (
        ("fall_probability", "Raw", VIOLET),
        ("smoothed_probability", "Smoothed", ICE),
    ):
        fig.add_trace(
            go.Scatter(
                x=data.window_index,
                fill="tozeroy" if name == "Smoothed" else None,
                fillcolor="rgba(102,221,255,.065)",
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
            fillcolor="rgba(255,116,141,.10)",
            line_width=0,
            layer="below",
        )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_width=1.5,
        line_color=TEXT,
        annotation_text=f"Threshold {threshold:.0%}",
        annotation_font_color=TEXT,
        annotation_position="bottom left" if threshold > 0.7 else "top left",
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%", dtick=0.25)
    fig.update_xaxes(dtick=1 if len(data) < 11 else None, range=[-0.2, len(data) - 0.8])
    _plot(fig, 300, "Window index")


def motion_chart(features, frame):
    fig = go.Figure()
    for key, name, color in (
        ("collapse", "Collapse", VIOLET),
        ("torso_horizontalness", "Torso alignment", ICE),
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
    fig.add_vline(x=frame, line_color=TEXT, line_dash="dot", line_width=1.5)
    _plot(fig, 246, "Frame")
