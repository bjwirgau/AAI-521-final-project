<!-- fullWidth: false tocVisible: false tableWrap: true -->

# Aerial People Counting and Multi-Object Tracking

Group 9's final project for **AAI-521: Computer Vision** at the University of\
San Diego. The system detects pedestrians in drone footage, links detections\
into anonymous trajectories, and estimates both the people visible per frame\
and the distinct people observed across a clip.

The [integrated notebook](notebooks/VisDrone_People_Tracking.ipynb) runs the\
pipeline and reproduces the project evaluations. The [project report](report/README.md)\
documents the design, experiments, and supporting figures.

## Results

### Pretrained detection and tracking

The full-length COCO-pretrained YOLOv8s baseline processed seven\
VisDrone2019-MOT validation clips. Detection metrics include all evaluated\
Category 1 pedestrians, with one-to-one matching at an intersection over union\
(IoU) of at least 0.50. MOTA and IDF1 are project diagnostics.

| Split       | Frames | Precision | Recall | F1     | MOTA   | IDF1  |
| ----------- | ------:| ---------:| ------:| ------:| ------:| -----:|
| Development | 1,102  | 43.72%    | 68.84% | 53.47% | −0.178 | 0.398 |
| Held-out    | 1,744  | 27.33%    | 51.92% | 35.81% | −0.843 | 0.226 |
| Overall     | 2,846  | 36.19%    | 61.85% | 45.66% | −0.453 | 0.322 |

On the 464-frame development clip, the tracker counted **99 confirmed,\
observed IDs** and the annotations recorded **59 pedestrians**. Per-frame\
count MAE was 10.98 people. False detections and fragmented tracks can\
inflate clip-level counts. See the [tracking results](report/sections/04_tracking_crowd_counting.tex)\
and [supporting figures](report/appendices/appendix_d_tracking.tex).

### VisDrone domain adaptation

The archived fine-tuning experiment evaluated visible Category 1 pedestrians\
on the four held-out MOT validation clips, totaling 1,744 frames.

| YOLOv8s configuration | Confidence | Precision | Recall | F1    |
| --------------------- | ----------:| ---------:| ------:| -----:|
| COCO pretrained       | 0.20       | 27.5%     | 52.6%  | 36.1% |
| VisDrone fine-tuned   | 0.45       | 41.6%     | 41.7%  | 41.7% |

Category 2 false positives fell from 5,156 to 797. This comparison changes\
both the weights and the confidence threshold and uses the pretrained\
baseline from the same archived experiment.\
The [detection appendix](report/appendices/appendix_c_detection.tex) records\
the run provenance, training curves, confidence sweep, and per-clip examples.

### Foreground proposals and classical detection

#### Recorded train, validation, and test split

| Role         | VisDrone split | Sequence             | Frames used |
| ------------ | -------------- | -------------------- | -----------:|
| Fit the SVMs | MOT-val        | `uav0000086_00000_v` | 464         |
| Select `C`   | MOT-val        | `uav0000117_02622_v` | First 120   |
| Final test   | MOT-test-dev   | `uav0000297_00000_v` | All 146     |

The test clip was selected before scoring as the shortest labeled MOT\
test-dev sequence containing Category 1 pedestrians. The SVM fit used\
1,128 positive and 4,512 sampled negative proposals. Validation F1 was\
0.388%, **0.528%**, 0.272%, and 0.221% for `C = 0.01, 0.1, 1, 10`,\
respectively. The frozen model used `C = 0.1`. The paired tiled YOLOv8s\
ONNX run used confidence 0.20 and NMS IoU 0.45.

| Detector           | Precision (all 146 frames) | Recall (all 146 frames) | Precision (85 post-warmup frames) | Recall (85 post-warmup frames) |
| ------------------ | --------------------------:| -----------------------:| ---------------------------------:| ------------------------------:|
| Blob + HOG/SVM     | 22.83%                     | 5.22%                   | 22.83%                            | 8.47%                          |
| Pretrained YOLOv8s | 40.11%                     | 54.41%                  | 41.75%                            | 50.78%                         |

Unfiltered foreground proposals reached 7.09% recall across all test frames\
and 11.50% after warmup, limiting what the classifier could recover. These\
scores come from a separate, single-clip diagnostic test. The recorded run\
wrote its validation and test summaries to\
`outputs/blob_baseline/item3_validation_test/`.

## Project workflow

```mermaid
flowchart LR
    A["Ordered aerial frames"] --> B["Resize and stabilize with ORB/RANSAC"]
    A --> C["Detect with native-resolution YOLOv8s tiles"]
    B --> D["Extract MOG2 foreground evidence"]
    B --> E["Project and validate detections"]
    C --> E
    D --> E
    E --> F["Associate tracks with Kalman motion and HSV appearance"]
    E --> G["Count detections per frame"]
    F --> H["Export trajectories and count unique observed IDs"]
    G --> I["Run detection, tracking, and counting diagnostics"]
    H --> I
    J["VisDrone annotations"] --> I
```

The detector runs on the original frame. Motion analysis and track association\
use a resized, stabilized canvas. Evaluation uses the original image\
coordinates so predictions can be matched to source annotations.

## Dataset

The [VisDrone benchmark](https://github.com/VisDrone/VisDrone-Dataset) provides\
the aerial images and annotations. The pipeline evaluates Category 1\
(`pedestrian`) and reports overlaps with Category 2 (`people`) separately\
when analyzing false positives.

| Data                             | Role                                  | Size used in the recorded work |
| -------------------------------- | ------------------------------------- | ------------------------------:|
| VisDrone2019-MOT-val development | Confidence selection and ablations    | 3 clips, 1,102 frames          |
| VisDrone2019-MOT-val held-out    | Evaluation with the selected settings | 4 clips, 1,744 frames          |
| VisDrone2019-DET train           | Supervised YOLOv8s fine-tuning        | 6,471 images                   |
| VisDrone2019-DET validation      | Fine-tuned checkpoint selection       | 548 images                     |
| VisDrone2019-MOT-test-dev        | Separate classical detector test      | 1 clip, 146 frames             |

The MOT validation split is assigned by whole clip. Development uses\
`uav0000086_00000_v`, `uav0000182_00000_v`, and `uav0000339_00001_v`.\
The other four MOT validation clips form the held-out set. The loader checks\
frame numbering, annotation format, and ignore regions. For directory names\
and annotation placement, see the [data layout](data/README.md).

## Model inputs and training

### Tiled YOLOv8s

YOLOv8s processes overlapping native-scale `640 × 640` crops with 25% nominal\
overlap plus a full-frame pass. It maps boxes back to source coordinates and\
applies global nonmaximum suppression at IoU 0.45. The default COCO baseline\
uses confidence 0.20. This configuration can detect stationary pedestrians\
from their appearance, with foreground motion attached as supporting evidence.

The adaptation experiment fine-tuned COCO weights on all 10 VisDrone DET\
classes for 20 epochs. It selected a checkpoint on DET validation, then\
selected the inference threshold on the MOT development clips. The fine-tuned\
configuration filters to the VisDrone pedestrian class and uses the frozen\
threshold for held-out scoring.

### Foreground proposals and tracking

MOG2 on the stabilized canvas supplies foreground blobs. The separate\
classical detector computes histogram of oriented gradients (HOG) features on\
blob crops and fits a linear SVM to classify proposals. The main tracker\
associates YOLO detections using a constant-velocity Kalman filter, staged\
Hungarian assignment, and smoothed `16 × 16` hue–saturation histograms.\
Confirmed tracks can persist through short detection gaps.

## Repository guide

| Path                                                                                   | Purpose                                                             |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `[notebooks/VisDrone_People_Tracking.ipynb](notebooks/VisDrone_People_Tracking.ipynb)` | Integrated workflow, playback, evaluations, and ablations           |
| `[visdrone_tracking/ingestion/](visdrone_tracking/ingestion/)`                         | Input validation, frame loading, camera stabilization, and metadata |
| `[visdrone_tracking/detection/](visdrone_tracking/detection/)`                         | Foreground proposals, tiled YOLO inference, and device selection    |
| `[visdrone_tracking/tracking/](visdrone_tracking/tracking/)`                           | Association, classical detection, scoring, and export               |
| `[visdrone_tracking/pipeline.py](visdrone_tracking/pipeline.py)`                       | End-to-end streaming pipeline                                       |
| `[visdrone_tracking/experiments.py](visdrone_tracking/experiments.py)`                 | Evaluation and ablation routines                                    |
| `[scripts/train_visdrone_yolo.py](scripts/train_visdrone_yolo.py)`                     | Fine-tuning, development calibration, and full-length evaluation    |
| `[tests/](tests/)`                                                                     | Unit and integration tests                                          |
| `[data/README.md](data/README.md)` and `[outputs/](outputs/)`                          | Input layout and generated run directories                          |
| `[report/](report/)`                                                                   | APA 7 LaTeX report, appendices, and figures                         |

## Setup

Use Python 3.12 and `uv` for the setup below. Allow local storage for the\
VisDrone data and generated videos. Create and activate the environment from\
the repository root.

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
```

Use this activation command in Windows PowerShell.

```powershell
.venv\Scripts\Activate.ps1
```

Install the project dependencies and the default detector backend.

```bash
uv pip install -r requirements.txt
uv pip install torch torchvision ultralytics
```

Standard `python -m venv` and `python -m pip install` also work. Choose a\
native `arm64` Python kernel on Apple Silicon for MPS. On a supported NVIDIA\
system using the CUDA 12.8 PyTorch wheels, use these commands for the detector\
dependencies.

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

The default `device="auto"` tries CUDA, then MPS, then CPU. The notebook setup\
cell lists the optional ONNX export dependencies. Extract each MOT split to\
its own directory under `data/raw/`, starting with `VisDrone2019-MOT-val`.\
Raw datasets, model weights, and generated runs are excluded by `.gitignore`.

## Reproduce the project

Run the commands from the repository root.

### 1\. Open the notebook and run a sequence

```bash
jupyter notebook notebooks/VisDrone_People_Tracking.ipynb
```

Select the environment's kernel and set `CFG["visdrone_root"]` and\
`CFG["visdrone_sequence"]` in **Shared configuration**. Set\
`CFG["max_frames"] = 50` for a short check or `None` for the full clip. To use\
an image directory or video file, set `CFG["mode"]` to `"images"` or `"video"`\
and set `CFG["source"]`. Execute the test and tracking cells. Each tracking run\
creates a new directory beneath `outputs/merged_tracking/` by default.

### 2\. Review playback, counts, and ablations

Run **Play the annotated video** after tracking. Set `VIEW_RUN_DIR` to an\
earlier run directory to play a saved result. Run the **Evaluations and\
ablations** cells to reproduce occlusion recovery, stabilization and tracking\
ablations, blob/shadow/watershed diagnostics, and the multi-sequence benchmark.\
The notebook also plots per-frame detections against the annotated counts and\
reports clip-level count error for labeled data.

### 3\. Fine-tune and calibrate YOLOv8s

This command requires the MOT validation clips and the pretrained checkpoint\
at `models/yolov8s.pt`.

```bash
python scripts/train_visdrone_yolo.py --epochs 20 --batch 8 --keep-zips
```

The script prepares VisDrone DET if needed, trains the detector, sweeps\
confidence on development clips, and evaluates the full MOT validation clips\
with the selected configuration. It saves the checkpoint as\
`models/yolov8s_visdrone.pt` and writes training and evaluation summaries under\
`outputs/training/yolov8s_visdrone/` and\
`outputs/merged_tracking/finetuned_eval/`. Refresh the comparison in notebook\
section 6.5.1 using baseline and fine-tuned runs with the same evaluation\
protocol.

### 4\. Compare blob proposals with YOLO

Generate pipeline runs for separate labeled training, validation, and test\
sequences, then pass the run directories to the classical detector benchmark.

```bash
python -m visdrone_tracking.tracking.blob_baseline \
  --train-run outputs/merged_tracking/TRAIN_RUN \
  --validation-run outputs/merged_tracking/VALIDATION_RUN \
  --test-run outputs/merged_tracking/HELD_OUT_RUN \
  --output-dir outputs/blob_baseline/experiment_01
```

Repeat a run flag to include multiple sequences. Use distinct sequence IDs\
across splits. The benchmark selects `C` by validation F1 at IoU 0.50 over\
all frames, with ties favoring the smaller value. It writes\
`blob_person_svm.xml`, `validation.json`, and `comparison.json`.

To freeze the SVM before generating the test run, call\
`fit_validated_blob_detector(train_runs, validation_runs, output_dir)` first,\
then call `evaluate_frozen_blob_detector(test_runs, output_dir)` when the\
test run is ready. The benchmark reads source paths from each manifest.\
Use `--dataset-root` to override them for moved runs that share a dataset root.

## Output contract

| Artifact                              | Contents                                                                                        |
| ------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `manifest.json` and `run_config.json` | Input sequence, run settings, and artifact metadata                                             |
| `frames.jsonl`                        | One record per source frame with transforms, detections, and ground-truth counts when available |
| `tracks.csv`                          | Track ID, state, observation flag, and boxes in stabilized and source coordinates               |
| `<sequence>.txt`                      | VisDrone-format confirmed tracks in source coordinates                                          |
| `annotated.mp4`                       | Original-view video with track overlays                                                         |
| `summary.json`                        | Detection, tracking, and counting diagnostics                                                   |

Per-frame counts use accepted detections. The clip-level count uses distinct\
confirmed IDs with at least one observation. The CSV labels predicted track\
rows separately. The frame log preserves the counts needed to reproduce the\
per-frame count plot.

## Validation

Use the notebook test cell or run the suite from the activated environment.

```bash
python -m unittest discover -v
```

The suite exercises ingestion, stabilization, detection, device selection,\
tracking, evaluation, exports, and experiment helpers using temporary clips\
and mock detections. It runs without VisDrone, weights, or GPU access. Set\
`MPLBACKEND=Agg` for headless test sessions. Video export tests require\
OpenCV's `mp4v` encoder, and notebook playback uses `imageio-ffmpeg` from\
`requirements.txt`. See the\
[report build instructions](report/README.md) to compile the paper and appendices.

## Team contributions

- **James McCarthy** contributed to tracking, crowd counting, the HOG/SVM\
  detector comparison, and the tracking report.
- **Pravin Suranthiran** contributed to dataset analysis, evaluation and\
  ablations, and the fine-tuning and confidence-calibration workflow.
- **Brandon Wirgau** contributed to foreground experiments, package and\
  notebook integration, playback, and the introduction and detection report.

AI tools, including ChatGPT and Codex, supported code organization and debugging, exploratory analysis, evaluation and visualization, document formatting, and editorial review. The team selected the methods, ran and verified the experiments, interpreted the results, and remains responsible for the accuracy and integrity of the submission.

## Contributing

1. Keep sequence-level splits intact and reserve held-out clips for final scoring.
2. Keep raw data, model weights, and generated runs outside version control.
3. Run the test suite and a short notebook run for the affected workflow.
4. Update the reported metrics and record the split, model, and thresholds\
   when an experiment changes.

## Limitations and licensing

Very small pedestrians and long occlusions remain difficult. The similarity\
warp has limited ability to correct parallax, and tracking uses 2D image\
coordinates. JPG sequences use an assumed frame rate, while sequential 4K\
tiling processed about 1.42 frames per second on the recorded 4K baseline clip.\
The tracker assigns temporary IDs within a clip.

This repository currently has no software license file. VisDrone data and\
pretrained weights are distributed separately under their respective terms.

## AI Use Notice

AI was used in the creation of this repository for code and writing assistance but all analyses and claims were diligently verified by the authors. 