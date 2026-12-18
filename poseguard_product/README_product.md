# PoseGuard Analysis console

Run these commands from the repository root after [training the sample baseline](../README.md). Streamlit reads the console theme from `.streamlit/config.toml` in the folder it starts from.

```bash
python -m pip install -r poseguard_product/requirements.txt
python -m streamlit run poseguard_product/app.py --server.address 127.0.0.1
```

Keep the console on a trusted machine. Local paths refer to the machine running Streamlit. Joblib can execute code during loading. Only select artifacts from a trusted source.

## Offline analysis

1. Choose a sample, upload a keypoints CSV or enter a local CSV path. Each row represents a joint and must include `Frame`, `Keypoint`, `X`, `Y` and `Confidence`.
2. Inspect the pose preview and run **System check**. The preview reads up to 2,000 rows without interpolation. **Run analysis** processes the complete sequence using the selected model's preprocessing.
3. Review the probability trace, scrub through frames in **Playback** and inspect individual windows in **Events**. **Details** lists the applied alert policy. Changing the input, model or policy clears stale results.
4. Download predictions, frames, windows or session reports under **Exports**. These files may contain identifying sequence names and sensitive coordinates. Review before sharing.

The default model is `Output/baseline_bundle.joblib`. To use an active ONNX release, install `python -m pip install -r requirements-edge.txt`, open **Model settings**, enable **Use a custom model** if shown and enter the registry directory containing `.selection.json` (for example, `models`). The console checks the selected release on rerun. The version and SHA-256 appear in **Details** after analysis.

## Live review

Start the [local FastAPI backend](../README.md) and select **Live review**. The default URL is `http://127.0.0.1:8010`. Choose **Refresh snapshot** for a current reading or **Open Reviewer console** to follow the stream continuously. Select an event under **Review event** to see its evidence (times, peak, threshold and model) before you acknowledge or dismiss it. Dismissal asks for a second confirmation. Both update the connected backend.

PoseGuard is a research prototype. Review alerts independently. A missed alert cannot establish safety.
