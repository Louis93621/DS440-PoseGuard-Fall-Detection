from __future__ import annotations

import sys
from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Sequence

import numpy as np
import pandas as pd

# Support "cd poseguard_backend && python main.py" as well as repository imports.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poseguard_product.infer import align_feature_columns as align_feature_columns
from poseguard_product.poseguard_core import (
    KEYPOINT_SLUG,
    build_frame_feature_table,
    extract_window_features,
    interpolate_positions,
)

KEYPOINTS = list(KEYPOINT_SLUG.values())


@dataclass
class WindowPacket:
    """A feature-engineered sliding window derived from a PoseFrame stream."""

    ts_ms: int
    camera_id: str
    person_id: int
    window_index: int
    start_ts_ms: int
    end_ts_ms: int
    start_frame_id: int
    end_frame_id: int
    n_frames: int
    source_fps: float
    detected_ratio: float
    mean_pose_conf: float
    feature_vector: Dict[str, float]
    segment_id: int = 0
    replay_id: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FeatureBridgeStats:
    pose_frames_seen: int = 0
    windows_built: int = 0
    rows_with_missing_points: int = 0
    discontinuities: int = 0
    windows_without_pose: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _coerce_pose_frame(pose_frame: Any) -> Dict[str, Any]:
    if is_dataclass(pose_frame):
        return asdict(pose_frame)
    if hasattr(pose_frame, "to_dict"):
        return pose_frame.to_dict()
    if isinstance(pose_frame, dict):
        return pose_frame
    raise TypeError(f"Unsupported pose_frame type: {type(pose_frame)!r}")


def _keypoint_mapping(pose_frame: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    mapping: Dict[str, Dict[str, float]] = {}
    for kp in pose_frame.get("keypoints", []):
        if hasattr(kp, "to_dict"):
            kp = kp.to_dict()
        elif is_dataclass(kp):
            kp = asdict(kp)
        name = str(kp.get("name", "")).strip().lower()
        if not name:
            continue
        mapping[name] = {
            "x": kp.get("x"),
            "y": kp.get("y"),
            "conf": float(kp.get("conf", 0.0) or 0.0),
        }
    return mapping


def pose_frame_to_wide_row(pose_frame: Any) -> Dict[str, float]:
    """Convert one PoseFrame into the same wide row shape used in CSV preprocessing."""
    pf = _coerce_pose_frame(pose_frame)
    keypoints = _keypoint_mapping(pf)

    row: Dict[str, float] = {"Frame": int(pf["frame_id"])}
    for kp in KEYPOINTS:
        item = keypoints.get(kp)
        row[f"{kp}_x"] = float(item["x"]) if item and item["x"] is not None else np.nan
        row[f"{kp}_y"] = float(item["y"]) if item and item["y"] is not None else np.nan
        row[f"{kp}_conf"] = float(item["conf"]) if item else 0.0
    return row


def build_wide_df_from_pose_frames(pose_frames: Sequence[Any]) -> pd.DataFrame:
    if not pose_frames:
        raise ValueError("pose_frames is empty.")

    rows = [pose_frame_to_wide_row(pf) for pf in pose_frames]
    wide_df = pd.DataFrame(rows).sort_values("Frame").reset_index(drop=True)

    return interpolate_positions(wide_df)


class SlidingWindowFeatureService:
    """Accumulate PoseFrames and emit model-ready feature windows.

    This is the real-time bridge that replaces CSV files while preserving the
    same downstream feature contract used by the offline Random Forest pipeline.
    """

    def __init__(
        self,
        *,
        window: int = 30,
        stride: int = 10,
        conf_threshold: float = 0.20,
    ) -> None:
        if window <= 0:
            raise ValueError("window must be > 0")
        if stride <= 0:
            raise ValueError("stride must be > 0")

        self.window = int(window)
        self.stride = int(stride)
        self.conf_threshold = float(conf_threshold)
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=self.window)
        self._frames_since_emit = 0
        self._window_index = 0
        self._segment_id = 0
        self._emitted_in_segment = False
        self._stats = FeatureBridgeStats()

    def reset(self) -> None:
        self._buffer.clear()
        self._frames_since_emit = 0
        self._window_index = 0
        self._segment_id = 0
        self._emitted_in_segment = False
        self._stats = FeatureBridgeStats()

    def get_status(self) -> dict:
        return {
            "window": self.window,
            "segment_id": self._segment_id,
            "stride": self.stride,
            "conf_threshold": self.conf_threshold,
            "buffer_size": len(self._buffer),
            "frames_since_emit": self._frames_since_emit,
            **self._stats.to_dict(),
        }

    def push(self, pose_frame: Any) -> Optional[WindowPacket]:
        pf = _coerce_pose_frame(pose_frame)
        self._stats.pose_frames_seen += 1
        # frame_id counts emitted samples, independent of intentional FPS conversion.
        if self._buffer:
            prev = self._buffer[-1]
            changed = any(
                prev.get(key) != pf.get(key) for key in ("camera_id", "person_id", "replay_id")
            )
            if changed or pf["frame_id"] != prev["frame_id"] + 1 or pf["ts_ms"] < prev["ts_ms"]:
                self._buffer.clear()
                self._frames_since_emit = 0
                self._emitted_in_segment = False
                self._segment_id += 1
                self._stats.discontinuities += 1
        if not pf.get("detected"):
            self._stats.rows_with_missing_points += 1
        self._buffer.append(pf)
        self._frames_since_emit += 1

        if len(self._buffer) < self.window:
            return None

        if self._frames_since_emit < self.stride and self._emitted_in_segment:
            return None

        self._frames_since_emit = 0
        self._emitted_in_segment = True
        if not any(frame.get("detected") for frame in self._buffer):
            # An empty room is missing evidence, not a negative or positive vote.
            self._stats.windows_without_pose += 1
            self._segment_id += 1
            return None

        packet = self._build_window_packet(list(self._buffer))
        self._window_index += 1
        self._stats.windows_built += 1
        return packet

    def _build_window_packet(self, pose_frames: Sequence[Dict[str, Any]]) -> WindowPacket:
        wide_df = build_wide_df_from_pose_frames(pose_frames)
        if wide_df.empty:
            raise ValueError("No rows were produced from the PoseFrame window.")

        frame_feats = build_frame_feature_table(wide_df, conf_threshold=self.conf_threshold)
        feature_vector = extract_window_features(frame_feats)

        first = pose_frames[0]
        last = pose_frames[-1]
        detected_ratio = float(np.mean([1.0 if pf.get("detected") else 0.0 for pf in pose_frames]))
        mean_pose_conf = float(np.mean([float(pf.get("pose_conf", 0.0) or 0.0) for pf in pose_frames]))
        source_fps = float(last.get("source_fps") or first.get("source_fps") or 0.0)

        return WindowPacket(
            ts_ms=int(last["ts_ms"]),
            camera_id=str(last["camera_id"]),
            person_id=int(last.get("person_id", 0) or 0),
            window_index=int(self._window_index),
            start_ts_ms=int(first["ts_ms"]),
            end_ts_ms=int(last["ts_ms"]),
            start_frame_id=int(first["frame_id"]),
            end_frame_id=int(last["frame_id"]),
            n_frames=int(len(pose_frames)),
            source_fps=source_fps,
            detected_ratio=detected_ratio,
            mean_pose_conf=mean_pose_conf,
            feature_vector=feature_vector,
            segment_id=self._segment_id,
            replay_id=int(last.get("replay_id", 0) or 0),
        )
