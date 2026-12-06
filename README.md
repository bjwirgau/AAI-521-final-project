# Aerial People Counting & Tracking

Stream aerial footage through OpenCV preprocessing, YOLO person detection, and Kalman tracking. The workflow runs from [VisDrone_People_Tracking.ipynb](notebooks/VisDrone_People_Tracking.ipynb) and uses independently testable classes in `visdrone_tracking/`.

## Setup

```bash
uv venv .venv --python 3.12
.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install torch torchvision ultralytics
```

The last command is for the default Ultralytics backend (standard `python -m venv` and `pip install` work as well). The notebook setup cell also lists the optional dependencies for exporting an ONNX model.

- **Apple Silicon (MPS):** Use a native `arm64` Python kernel so `device="auto"` can select MPS.
- **NVIDIA GPU (CUDA on Windows/Linux):** Install CUDA-enabled PyTorch before `ultralytics` so `device="auto"` selects `"0"`:
  ```bash
  uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  uv pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
  ```

## Data

Extract each **VisDrone2019-MOT** split into its own directory under `data/raw/` ([dataset layout](data/README.md)). In the notebook, edit `CFG` to choose a sequence, run the tests, and run the tracking cell. Each run writes a manifest, frame log, annotated video, tracks, and summary under `outputs/merged_tracking/`. Run **Play the annotated video** to watch every processed frame inline. Set `VIEW_RUN_DIR` to an earlier run's output folder to play that run. Run **Evaluations and ablations** to reproduce occlusion-recovery checks, tracking/stabilization ablations, paired blob/shadow/watershed diagnostics, and multi-sequence batch summaries.

## Package layout

- [`ingestion/`](visdrone_tracking/ingestion) handles frame sources, annotations, resizing, stabilization, and frame sessions.
- [`detection/`](visdrone_tracking/detection) handles foreground blobs, person models, and PyTorch device selection.
- [`tracking/`](visdrone_tracking/tracking) handles track association, evaluation, export, and H.264 playback.

Shared configuration, geometry, diagnostics, and reusable evaluation/ablation routines ([`experiments.py`](visdrone_tracking/experiments.py)) stay at the package root with the streaming pipeline.

## Tests

Run the notebook's test cell or run the suite from the repository root.

```bash
python -m unittest discover -v
```

The suite exercises ingestion, preprocessing, blob and person detection, device selection, tracking, evaluation, exports, and reusable ablation/batch helpers. It uses temporary clips and mock model output, so it can run without VisDrone, weights, or GPU access. Tests involving MP4 export require OpenCV's `mp4v` encoder.
