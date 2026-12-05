# Data Directory Layout

Contents of `data/raw/` and `data/processed/` are gitignored.

## `data/raw/`

Source video footage and extracted datasets:

- **VisDrone2019-MOT** (https://github.com/VisDrone/VisDrone-Dataset):
  ```text
  data/raw/VisDrone2019-MOT-val/
  ├── sequences/
  │   └── uav0000086_00000_v/
  │       ├── 0000001.jpg
  │       ├── 0000002.jpg
  │       └── ...
  └── annotations/
      └── uav0000086_00000_v.txt
  ```
- **Video files**: e.g., `data/raw/clip.mp4`
- **Image sequences**: e.g., `data/raw/frames/0001.jpg`, `0002.jpg`, ...

## Run artifacts

The [merged notebook](../notebooks/VisDrone_People_Tracking.ipynb) streams frames through the tracking pipeline. Each run writes to a separate directory under `outputs/merged_tracking/`. Its `manifest.json` describes the source and points to `frames.jsonl`, which stores per-frame transforms, alignment state, candidate boxes, and detections.

Enable `CFG["ingestion"]["cache_frames"]` for optional `frame_cache/` files or `CFG["ingestion"]["export_ground_truth_csv"]` for a copy of the source annotations. Validity masks in the cache use 255 for valid pixels and 0 for warp borders. The notebook also writes the annotated MP4, track CSV, VisDrone TXT, and diagnostic figures.
