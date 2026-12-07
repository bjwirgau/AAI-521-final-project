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

## Compare blob proposals with YOLO

Run tracking on separate labeled VisDrone sequences for training, validation, and final testing, then reuse their saved run directories. The offline experiment uses HOG to describe local edges in the saved blob crops and fits a linear SVM to distinguish pedestrian proposals from background. Pretrained tiled YOLOv8s provides a comparison that can detect pedestrians independently of motion.

```bash
python -m visdrone_tracking.tracking.blob_baseline \
  --train-run outputs/merged_tracking/TRAIN_RUN \
  --validation-run outputs/merged_tracking/VALIDATION_RUN \
  --test-run outputs/merged_tracking/HELD_OUT_RUN \
  --output-dir outputs/blob_baseline/experiment_01
```

Repeat any run flag to include more sequences. All splits must use distinct sequence IDs. The experiment fits each SVM on training proposals only, tries `C` values of 0.01, 0.1, 1, and 10, and selects the highest validation F1 at IoU 0.50 on all frames. Ties favor the smaller `C`. It saves the frozen model as `blob_person_svm.xml` and records the selection in `validation.json` before generating `comparison.json` from the final test. The report includes category 1 precision, recall, and proposal recall for all frames and for post-warmup frames.

To freeze the model before generating any test predictions, call `fit_validated_blob_detector(train_runs, validation_runs, output_dir)` first, then call `evaluate_frozen_blob_detector(test_runs, output_dir)` after the untouched test run is ready. The experiment uses the source paths in each manifest by default. Use `--dataset-root` for moved runs that share one dataset root.

### Recorded train, validation, and test split

| Role | VisDrone split | Sequence | Frames used |
| --- | --- | --- | ---: |
| Fit the SVMs | MOT-val | `uav0000086_00000_v` | 464 |
| Select `C` | MOT-val | `uav0000117_02622_v` | First 120 |
| Final test | MOT-test-dev | `uav0000297_00000_v` | All 146 |

The full test sequence was selected as the shortest labeled MOT-test-dev clip with category 1 pedestrian annotations, before scoring any test predictions. The selected SVM was saved before running the pipeline on this clip. The test reused the validation run's tiled YOLOv8s ONNX settings, including confidence 0.20 and NMS IoU 0.45. This is a single-sequence final test drawn from the official test-dev split. The metrics are the project's diagnostic scores.

The fit used 1,128 positive and 4,512 sampled negative proposals. Validation F1 was 0.388%, **0.528%**, 0.272%, and 0.221% for `C = 0.01, 0.1, 1, 10`, respectively, so the frozen model used `C = 0.1`.

| Detector | Test precision, all 146 frames | Test recall, all 146 frames | Test precision, 85 post-warmup frames | Test recall, 85 post-warmup frames |
| --- | ---: | ---: | ---: | ---: |
| Blob + HOG/SVM | 22.83% | 5.22% | 22.83% | 8.47% |
| Pretrained YOLOv8s | 40.11% | 54.41% | 41.75% | 50.78% |

The unfiltered blob proposals reached 7.09% recall on all test frames and 11.50% after warmup. That limited the classifier's achievable recall on this clip. The machine-readable validation and test results are in `outputs/blob_baseline/item3_validation_test/`.

## Tests

Run the notebook's test cell or run the suite from the repository root.

```bash
python -m unittest discover -v
```

The suite exercises ingestion, preprocessing, blob and person detection, device selection, tracking, evaluation, exports, and reusable ablation/batch helpers. It uses temporary clips and mock model output, so it can run without VisDrone, weights, or GPU access. Tests involving MP4 export require OpenCV's `mp4v` encoder.
