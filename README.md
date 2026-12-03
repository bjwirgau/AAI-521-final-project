# Aerial People Counting & Tracking

OpenCV + **VisDrone2019-MOT** pipeline across four standalone notebooks sharing per-clip artifacts in `data/processed/<clip_name>/`.

## Notebooks

1. `notebooks/01_ingestion_and_preprocessing.ipynb` — Frame ingestion, resizing, camera stabilization, validity masks, and coordinate transforms (`data/raw/` → `data/processed/<clip_name>/`).
2. `notebooks/02_blob_detection.ipynb` — MOG2 foreground extraction (`data/processed/<clip_name>/blobs.json`).
3. `notebooks/03_person_detection.ipynb` — Person detection baseline (`data/processed/<clip_name>/detections.json`).
4. `notebooks/04_tracking_and_export.ipynb` — Kalman tracking, occlusion recovery, and raw-coordinate exports (`outputs/<clip_name>/`).

## Setup

```bash
uv venv .venv
.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
```

## Data

Extract **VisDrone2019-MOT** (`val`, `train`, or `test-dev`) into `data/raw/VisDrone2019-MOT-val/` (see `data/README.md`), then run notebooks `01` → `04`.
