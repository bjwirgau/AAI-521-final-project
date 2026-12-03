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

## `data/processed/<clip_name>/`

Standardized per-clip artifacts written by `01_ingestion_and_preprocessing.ipynb`:

```text
data/processed/<clip_name>/
├── manifest.json        # FPS, dimensions, per-frame timestamps, alignment status, and 3x3 coordinate transforms
├── stabilized/          # Camera-stabilized BGR frames
├── resized/             # Unwarped resized BGR frames
├── masks/               # Single-channel binary validity masks (255 = valid image, 0 = warp border)
├── raw_preview/         # Selected original raw frames for coordinate overlay verification
├── ground_truth.csv     # Parsed 10-column VisDrone annotations (evaluation/diagnostics only)
├── blobs.json           # Foreground candidate boxes per frame (written by 02_blob_detection.ipynb)
└── detections.json      # Person detections per frame (written by 03_person_detection.ipynb)
```
