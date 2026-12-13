"""Prepare the static tour from the bundled example without accessing the live service."""

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poseguard_edge.registry import load_active
from poseguard_product.infer import predict_sequence
from poseguard_product.poseguard_core import KEYPOINT_SLUG


def sample(registry):
    model = load_active(registry)
    source = ROOT / "sample_data/Fall/Bed/B_D_0001_keypoints.csv"
    prediction = predict_sequence(source, model)
    if model.model_name != "rf" or model.config["window"] != 30 or model.config["stride"] != 10:
        raise ValueError("Use the demo random forest with window 30 and stride 10")
    frames = []
    for frame in prediction.wide_sequence.to_dict(orient="records"):
        points = []
        for key in KEYPOINT_SLUG.values():
            x, y = frame[key + "_x"], frame[key + "_y"]
            if frame[key + "_conf"] >= .20 and math.isfinite(x) and math.isfinite(y):
                points.append([round(x), round(y)])
            else:
                points.append(None)
        frames.append([int(frame["Frame"]), points])
    scores = [
        [int(row.frame_end), round(float(row.fall_probability), 6)]
        for row in prediction.window_results.itertuples()
    ]
    return {"frames": frames, "scores": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(sample(args.registry), separators=(",", ":"), allow_nan=False)
    (ROOT / "site/sample.js").write_text("const sample = " + data + ";\n", encoding="utf-8")
