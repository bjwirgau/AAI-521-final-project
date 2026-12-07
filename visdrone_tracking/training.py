"""Reproducible VisDrone-DET fine-tuning, Dev calibration, and model comparison.

This module prepares VisDrone2019-DET annotations into YOLO format with strict
split-hygiene checks against VisDrone2019-MOT-val, runs hardware-safe YOLOv8s
fine-tuning, sweeps detector confidence thresholds strictly on Dev sequences,
and builds portable comparison summaries and figures for notebook reporting.
"""

from collections import Counter, defaultdict
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import portable_path, validate_config
from .detection import PersonIdentifier
from .experiments import DEFAULT_DEV_SEQUENCES, DEFAULT_HELD_OUT_SEQUENCES
from .ingestion import VisDroneDataset
from .tracking.evaluation import detection_counts, fp_category_breakdown, metric_summary

VISDRONE_DET_CLASSES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)

VISDRONE_DET_URLS = {
    "train": (
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
        "VisDrone2019-DET-train.zip"
    ),
    "val": (
        "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
        "VisDrone2019-DET-val.zip"
    ),
}

DEFAULT_CONF_GRID = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)


def convert_visdrone_det_annotation_lines(
    lines,
    img_width,
    img_height,
    *,
    two_class_only=False,
):
    """Convert raw VisDrone2019-DET annotation lines to normalized YOLO labels.

    VisDrone-DET rows follow:
        ``bbox_left,bbox_top,bbox_width,bbox_height,score,category,truncation,occlusion``

    Rows with ``score == 0``, ``category == 0`` (ignored regions), or
    ``category == 11`` (others) are always excluded. Valid categories ``1..10``
    map to zero-based YOLO class indices ``0..9`` (so ``0 = pedestrian``,
    ``1 = people``). When ``two_class_only=True``, only categories ``1`` and
    ``2`` are retained.
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")

    max_category = 2 if two_class_only else len(VISDRONE_DET_CLASSES)
    yolo_lines = []
    class_counts = Counter()
    stats = {
        "total_rows": 0,
        "kept": 0,
        "skipped_ignored": 0,
        "skipped_other_class": 0,
        "skipped_degenerate": 0,
        "skipped_malformed": 0,
    }

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        stats["total_rows"] += 1
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 6:
            stats["skipped_malformed"] += 1
            continue
        try:
            left, top, width, height = map(float, parts[:4])
            score = int(float(parts[4]))
            category = int(float(parts[5]))
        except ValueError:
            stats["skipped_malformed"] += 1
            continue

        if score == 0 or category == 0:
            stats["skipped_ignored"] += 1
            continue
        if category < 1 or category > max_category:
            stats["skipped_other_class"] += 1
            continue

        x1 = max(0.0, min(float(img_width), left))
        y1 = max(0.0, min(float(img_height), top))
        x2 = max(0.0, min(float(img_width), left + width))
        y2 = max(0.0, min(float(img_height), top + height))
        clipped_w = x2 - x1
        clipped_h = y2 - y1
        if clipped_w <= 0.0 or clipped_h <= 0.0:
            stats["skipped_degenerate"] += 1
            continue

        cls_idx = category - 1
        cx = (x1 + clipped_w / 2.0) / float(img_width)
        cy = (y1 + clipped_h / 2.0) / float(img_height)
        wn = clipped_w / float(img_width)
        hn = clipped_h / float(img_height)

        yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")
        stats["kept"] += 1
        class_counts[cls_idx] += 1

    stats["class_counts"] = dict(sorted(class_counts.items()))
    return yolo_lines, stats


def assert_no_mot_val_leakage(train_image_paths, mot_val_root):
    """Raise ``ValueError`` if any training image overlaps ``VisDrone2019-MOT-val``.

    Verifies both directory containment (no training image sits inside
    ``mot_val_root``) and sequence-ID overlap (no training file path or stem
    references any sequence name present in ``mot_val_root/sequences``).
    """
    mot_root = Path(mot_val_root).resolve()
    val_sequences = set()
    seq_root = mot_root / "sequences"
    if seq_root.is_dir():
        val_sequences = {
            entry.name for entry in seq_root.iterdir() if entry.is_dir()
        }
    val_sequences.update(DEFAULT_DEV_SEQUENCES)
    val_sequences.update(DEFAULT_HELD_OUT_SEQUENCES)

    for img_path in train_image_paths:
        resolved = Path(img_path).resolve()
        try:
            resolved.relative_to(mot_root)
            raise ValueError(
                f"Data leakage detected: training image resides inside MOT-val "
                f"directory ({portable_path(resolved)})."
            )
        except ValueError as exc:
            if "Data leakage detected" in str(exc):
                raise

        path_parts = set(resolved.parts)
        stem = resolved.stem
        for seq_name in val_sequences:
            if seq_name in path_parts or seq_name in stem:
                raise ValueError(
                    f"Data leakage detected: training image references MOT-val "
                    f"sequence '{seq_name}' ({portable_path(resolved)})."
                )


def _download_archive(url, dest_path):
    """Download ``url`` to ``dest_path`` via streaming writes."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "visdrone-tracking/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, tmp_path.open("wb") as fh:
        shutil.copyfileobj(response, fh, length=1024 * 1024)
    tmp_path.replace(dest_path)
    return dest_path


def _read_image_size(image_path):
    """Return ``(width, height)`` for an image file without decoding full tensors."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            return img.size
    except ImportError:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Unreadable image: {image_path}")
        return frame.shape[1], frame.shape[0]


def prepare_visdrone_det_dataset(
    dataset_root,
    *,
    splits=("train", "val"),
    two_class_only=False,
    download=True,
    delete_zip=True,
    mot_val_root=None,
    project_root=None,
    verbose=True,
):
    """Download (if needed) and convert VisDrone2019-DET into Ultralytics YOLO format.

    Moves images into ``images/{split}`` (avoiding duplicate copies on disk),
    writes normalized YOLO labels into ``labels/{split}``, verifies split
    hygiene against ``mot_val_root``, and creates ``dataset.yaml``.
    """
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    class_names = (
        VISDRONE_DET_CLASSES[:2] if two_class_only else VISDRONE_DET_CLASSES
    )

    split_summaries = {}
    all_image_paths = []

    for split in splits:
        if split not in VISDRONE_DET_URLS:
            raise ValueError(f"Unsupported VisDrone-DET split: {split}")

        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        raw_split_dir = root / f"VisDrone2019-DET-{split}"

        # Skip download/conversion if already prepared.
        existing_imgs = sorted(images_dir.glob("*.jpg")) if images_dir.is_dir() else []
        existing_lbls = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []
        if existing_imgs and len(existing_imgs) == len(existing_lbls):
            all_image_paths.extend(existing_imgs)
            split_summaries[split] = {
                "images": len(existing_imgs),
                "labels": len(existing_lbls),
                "reused_existing": True,
            }
            if verbose:
                print(
                    f"[dataset] Reusing prepared {split} split "
                    f"({len(existing_imgs)} images) at "
                    f"{portable_path(images_dir, root=project_root)}"
                )
            continue

        if not raw_split_dir.is_dir():
            if not download:
                raise FileNotFoundError(
                    f"Missing {raw_split_dir}; pass download=True or extract manually."
                )
            zip_path = root / f"VisDrone2019-DET-{split}.zip"
            if not zip_path.is_file():
                if verbose:
                    print(f"[dataset] Downloading VisDrone2019-DET-{split}.zip ...")
                _download_archive(VISDRONE_DET_URLS[split], zip_path)
            if verbose:
                print(f"[dataset] Extracting {zip_path.name} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(root)
            if delete_zip and zip_path.is_file():
                zip_path.unlink()

        src_images = raw_split_dir / "images"
        src_anns = raw_split_dir / "annotations"
        if not src_images.is_dir() or not src_anns.is_dir():
            raise FileNotFoundError(
                f"Expected images/ and annotations/ inside {raw_split_dir}"
            )

        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        moved_images = 0
        for img_file in sorted(src_images.glob("*.jpg")):
            target_img = images_dir / img_file.name
            if not target_img.exists():
                img_file.replace(target_img)
                moved_images += 1

        agg_stats = Counter()
        agg_classes = Counter()
        converted = 0
        for ann_file in sorted(src_anns.glob("*.txt")):
            img_file = images_dir / ann_file.with_suffix(".jpg").name
            if not img_file.is_file():
                continue
            width, height = _read_image_size(img_file)
            raw_lines = ann_file.read_text(encoding="utf-8").splitlines()
            yolo_lines, row_stats = convert_visdrone_det_annotation_lines(
                raw_lines,
                width,
                height,
                two_class_only=two_class_only,
            )
            lbl_path = labels_dir / ann_file.name
            lbl_path.write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )
            converted += 1
            for key in (
                "total_rows",
                "kept",
                "skipped_ignored",
                "skipped_other_class",
                "skipped_degenerate",
                "skipped_malformed",
            ):
                agg_stats[key] += row_stats[key]
            for cls_id, count in row_stats["class_counts"].items():
                agg_classes[cls_id] += count

        # Remove extracted raw split directory once images & labels are converted.
        if raw_split_dir.is_dir():
            shutil.rmtree(raw_split_dir)

        final_imgs = sorted(images_dir.glob("*.jpg"))
        all_image_paths.extend(final_imgs)
        split_summaries[split] = {
            "images": len(final_imgs),
            "labels": converted,
            "moved_images": moved_images,
            "boxes_kept": agg_stats["kept"],
            "boxes_skipped_ignored": agg_stats["skipped_ignored"],
            "boxes_skipped_other_class": agg_stats["skipped_other_class"],
            "boxes_skipped_degenerate": agg_stats["skipped_degenerate"],
            "class_counts": {
                class_names[k]: int(v) for k, v in sorted(agg_classes.items())
            },
            "reused_existing": False,
        }
        if verbose:
            print(
                f"[dataset] Prepared {split}: {len(final_imgs)} images, "
                f"{agg_stats['kept']:,} boxes kept "
                f"(pedestrian={agg_classes.get(0, 0):,}, "
                f"people={agg_classes.get(1, 0):,})."
            )

    if mot_val_root is not None:
        assert_no_mot_val_leakage(all_image_paths, mot_val_root)

    yaml_path = root / "dataset.yaml"
    yaml_lines = [
        f"path: {root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        yaml_lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return {
        "dataset_root": portable_path(root, root=project_root),
        "yaml_path": yaml_path,
        "yaml_portable": portable_path(yaml_path, root=project_root),
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "splits": split_summaries,
        "mot_val_leakage_checked": mot_val_root is not None,
    }


def sanitize_ultralytics_args_yaml(args_path, project_root=None):
    """Rewrite absolute local paths inside Ultralytics ``args.yaml`` to portable paths."""
    path = Path(args_path)
    if not path.is_file():
        return
    path_keys = {"model", "data", "project", "save_dir", "source", "cfg"}
    updated_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, raw_val = line.split(":", 1)
            stripped_key = key.strip()
            val = raw_val.strip().strip('"').strip("'")
            if stripped_key in path_keys and val and val.lower() != "null":
                line = f"{stripped_key}: {portable_path(val, root=project_root)}"
        updated_lines.append(line)
    path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")


def parse_ultralytics_results_csv(csv_path):
    """Parse Ultralytics ``results.csv`` into structured per-epoch numeric records."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Training results CSV not found: {path}")

    epochs = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            if not cleaned:
                continue

            def _get(keys):
                for key in keys:
                    if key in cleaned and cleaned[key] != "":
                        return float(cleaned[key])
                return None

            epochs.append(
                {
                    "epoch": int(float(cleaned.get("epoch", len(epochs) + 1))),
                    "train_box_loss": _get(("train/box_loss",)),
                    "train_cls_loss": _get(("train/cls_loss",)),
                    "train_dfl_loss": _get(("train/dfl_loss",)),
                    "val_box_loss": _get(("val/box_loss",)),
                    "val_cls_loss": _get(("val/cls_loss",)),
                    "val_dfl_loss": _get(("val/dfl_loss",)),
                    "precision": _get(("metrics/precision(B)",)),
                    "recall": _get(("metrics/recall(B)",)),
                    "map50": _get(("metrics/mAP50(B)",)),
                    "map50_95": _get(("metrics/mAP50-95(B)",)),
                }
            )
    return epochs


def finetune_visdrone_yolov8(
    data_yaml,
    *,
    base_weights,
    output_weights,
    training_output_dir,
    epochs=20,
    imgsz=640,
    batch=8,
    fallback_batch=4,
    workers=2,
    amp=True,
    lr0=0.001,
    lrf=0.01,
    optimizer="AdamW",
    cos_lr=True,
    warmup_epochs=2.0,
    close_mosaic=5,
    patience=8,
    seed=42,
    device=None,
    project_root=None,
    verbose=True,
):
    """Fine-tune YOLOv8s on VisDrone-DET with 4 GB VRAM guardrails and OOM fallback."""
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO

    base_weights = Path(base_weights)
    output_weights = Path(output_weights)
    training_output_dir = Path(training_output_dir)
    if not base_weights.is_file():
        raise FileNotFoundError(f"Base weights missing: {base_weights}")
    if not Path(data_yaml).is_file():
        raise FileNotFoundError(f"Dataset YAML missing: {data_yaml}")

    resolved_device = (
        device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    )
    run_parent = training_output_dir.parent
    run_name = training_output_dir.name
    run_parent.mkdir(parents=True, exist_ok=True)
    output_weights.parent.mkdir(parents=True, exist_ok=True)

    used_batch = int(batch)
    t0 = time.perf_counter()
    for attempt_batch in (
        (used_batch, int(fallback_batch))
        if fallback_batch and fallback_batch < used_batch
        else (used_batch,)
    ):
        used_batch = attempt_batch
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = YOLO(str(base_weights))
            model.train(
                data=str(Path(data_yaml).resolve()),
                epochs=int(epochs),
                imgsz=int(imgsz),
                batch=used_batch,
                amp=bool(amp),
                workers=int(workers),
                cache=False,
                optimizer=optimizer,
                lr0=float(lr0),
                lrf=float(lrf),
                cos_lr=bool(cos_lr),
                warmup_epochs=float(warmup_epochs),
                close_mosaic=int(close_mosaic),
                patience=int(patience),
                seed=int(seed),
                deterministic=True,
                device=resolved_device,
                project=str(run_parent.resolve()),
                name=run_name,
                exist_ok=True,
                plots=True,
                verbose=verbose,
            )
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and attempt_batch != fallback_batch:
                if verbose:
                    print(
                        f"[train] CUDA OOM at batch={attempt_batch}; "
                        f"retrying with batch={fallback_batch}."
                    )
                continue
            raise
    elapsed_s = time.perf_counter() - t0

    best_pt = training_output_dir / "weights" / "best.pt"
    last_pt = training_output_dir / "weights" / "last.pt"
    chosen_pt = best_pt if best_pt.is_file() else last_pt
    if not chosen_pt.is_file():
        raise FileNotFoundError(
            f"Expected trained checkpoint under {training_output_dir / 'weights'}"
        )
    shutil.copy2(chosen_pt, output_weights)

    sanitize_ultralytics_args_yaml(
        training_output_dir / "args.yaml", project_root=project_root
    )
    results_csv = training_output_dir / "results.csv"
    epoch_rows = parse_ultralytics_results_csv(results_csv)
    best_row = max(
        epoch_rows,
        key=lambda r: (
            r["map50_95"] if r["map50_95"] is not None else -1.0,
            r["map50"] if r["map50"] is not None else -1.0,
        ),
    )

    # Record class-specific VisDrone-DET validation AP (pedestrian vs. people)
    # alongside the 10-class mean so class-0 convergence is directly auditable.
    per_class_val = {}
    try:
        best_model = YOLO(str(output_weights))
        val_res = best_model.val(
            data=str(Path(data_yaml).resolve()),
            imgsz=int(imgsz),
            batch=used_batch,
            workers=int(workers),
            device=resolved_device,
            plots=False,
            verbose=False,
        )
        ap50_arr = getattr(val_res.box, "ap50", None)
        ap_arr = getattr(val_res.box, "ap", None)
        class_indices = getattr(val_res.box, "ap_class_index", None)
        names_map = getattr(best_model, "names", {})
        if ap50_arr is not None and class_indices is not None:
            for pos, cls_idx in enumerate(class_indices):
                cls_id = int(cls_idx)
                cls_name = str(names_map.get(cls_id, cls_id))
                per_class_val[cls_name] = {
                    "class_id": cls_id,
                    "ap50": float(ap50_arr[pos]),
                    "ap50_95": float(ap_arr[pos]) if ap_arr is not None else None,
                }
    except Exception:
        per_class_val = {}

    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available() and resolved_device != "cpu"
        else "CPU"
    )
    summary = {
        "base_weights": portable_path(base_weights, root=project_root),
        "output_weights": portable_path(output_weights, root=project_root),
        "dataset_yaml": portable_path(data_yaml, root=project_root),
        "training_dir": portable_path(training_output_dir, root=project_root),
        "results_csv": portable_path(results_csv, root=project_root),
        "device": device_name,
        "elapsed_s": round(elapsed_s, 2),
        "hyperparameters": {
            "epochs_requested": int(epochs),
            "epochs_completed": len(epoch_rows),
            "imgsz": int(imgsz),
            "batch": used_batch,
            "amp": bool(amp),
            "workers": int(workers),
            "cache": False,
            "optimizer": optimizer,
            "lr0": float(lr0),
            "lrf": float(lrf),
            "cos_lr": bool(cos_lr),
            "warmup_epochs": float(warmup_epochs),
            "close_mosaic": int(close_mosaic),
            "patience": int(patience),
            "seed": int(seed),
        },
        "best_epoch": best_row,
        "final_epoch": epoch_rows[-1],
        "per_class_det_val": per_class_val,
        "epochs": epoch_rows,
    }
    summary_path = training_output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    curve_path = training_output_dir / "training_curves.png"
    plot_training_curves(summary, save_path=curve_path, show=False)
    summary["training_summary_json"] = portable_path(summary_path, root=project_root)
    summary["training_curves_png"] = portable_path(curve_path, root=project_root)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_finetuned_config(
    base_cfg,
    weights_path,
    *,
    num_classes=len(VISDRONE_DET_CLASSES),
    person_class=0,
    confidence=0.25,
):
    """Return a validated pipeline config pointing ``PersonIdentifier`` at custom weights."""
    cfg = copy.deepcopy(base_cfg)
    cfg["detector"]["backend"] = "ultralytics"
    cfg["detector"]["weights"] = str(weights_path)
    cfg["detector"]["num_classes"] = int(num_classes)
    cfg["detector"]["person_class"] = int(person_class)
    cfg["detector"]["confidence"] = float(confidence)
    cfg["detector"]["prepare_if_missing"] = False
    return validate_config(cfg)


def score_confidence_grid_from_cache(
    cached_predictions,
    gt_by_seq_frame,
    thresholds=DEFAULT_CONF_GRID,
):
    """Evaluate pooled visible/all precision, recall, F1, and Cat-2 FP share over a grid.

    ``cached_predictions`` maps ``(sequence, frame_num)`` to a list of
    ``(raw_bbox, score)`` tuples obtained from a single detector pass at
    ``min(thresholds)``.
    """
    sorted_thresholds = sorted(float(t) for t in thresholds)
    if not sorted_thresholds:
        raise ValueError("thresholds must be non-empty")

    sweep_rows = []
    for thr in sorted_thresholds:
        counts_vis = Counter()
        counts_all = Counter()
        fp_brk = Counter()
        det_total = 0

        for key, gt_rows in gt_by_seq_frame.items():
            preds = [
                box for box, score in cached_predictions.get(key, ()) if score >= thr
            ]
            det_total += len(preds)
            counts_vis.update(detection_counts(preds, gt_rows, visible_only=True))
            counts_all.update(detection_counts(preds, gt_rows, visible_only=False))
            fp_brk.update(fp_category_breakdown(preds, gt_rows))

        vis = metric_summary(counts_vis)
        all_m = metric_summary(counts_all)
        fp_tot = int(fp_brk["fp_cat2_people"] + fp_brk["fp_background"])
        sweep_rows.append(
            {
                "confidence": round(thr, 4),
                "detections": det_total,
                "precision_visible": vis["precision"],
                "recall_visible": vis["recall"],
                "f1_visible": vis["f1"],
                "tp_visible": vis["tp"],
                "fp_visible": vis["fp"],
                "fn_visible": vis["fn"],
                "precision_all": all_m["precision"],
                "recall_all": all_m["recall"],
                "f1_all": all_m["f1"],
                "fp_cat2_people": int(fp_brk["fp_cat2_people"]),
                "fp_background": int(fp_brk["fp_background"]),
                "cat2_fp_share": (
                    fp_brk["fp_cat2_people"] / fp_tot if fp_tot else None
                ),
            }
        )

    best_row = max(
        sweep_rows,
        key=lambda r: (
            r["f1_visible"] if r["f1_visible"] is not None else -1.0,
            r["precision_visible"] if r["precision_visible"] is not None else -1.0,
        ),
    )
    return {
        "thresholds": sorted_thresholds,
        "rows": sweep_rows,
        "best_operating_point": best_row,
        "selected_confidence": best_row["confidence"],
    }


def sweep_dev_confidence_thresholds(
    base_cfg,
    *,
    sequences=DEFAULT_DEV_SEQUENCES,
    held_out_sequences=DEFAULT_HELD_OUT_SEQUENCES,
    thresholds=DEFAULT_CONF_GRID,
    max_frames=None,
    output_dir=None,
    identifier=None,
    project_root=None,
    verbose=True,
):
    """Calibrate detector confidence strictly on Dev sequences with a single tiled pass.

    Raises ``ValueError`` if any sequence in ``held_out_sequences`` is included
    in ``sequences`` to enforce strict Dev/Held-Out split hygiene.
    """
    seq_list = list(sequences)
    overlap = set(seq_list) & set(held_out_sequences or ())
    if overlap:
        raise ValueError(
            "Split-hygiene violation: confidence calibration must not include "
            f"Held-Out sequences: {sorted(overlap)}"
        )

    sorted_thresholds = sorted(float(t) for t in thresholds)
    min_conf = sorted_thresholds[0]
    run_cfg = copy.deepcopy(base_cfg)
    run_cfg["detector"]["confidence"] = min_conf
    validate_config(run_cfg)

    if identifier is None:
        identifier = PersonIdentifier(run_cfg["detector"])

    dataset = VisDroneDataset(run_cfg["visdrone_root"])
    cached_predictions = {}
    gt_by_seq_frame = {}
    total_frames = 0
    t0 = time.perf_counter()

    for seq_name in seq_list:
        _, jpgs, ann_path = dataset.resolve(seq_name)
        if ann_path is None:
            raise ValueError(f"Ground-truth annotations required for Dev sweep: {seq_name}")
        gt_rows = dataset.load_annotations(ann_path)
        frame_gt = defaultdict(list)
        for row in gt_rows:
            frame_gt[int(row["frame"])].append(row)

        limit = min(len(jpgs), int(max_frames)) if max_frames is not None else len(jpgs)
        for idx in range(limit):
            frame_num = idx + 1
            frame = cv2.imread(str(jpgs[idx]))
            if frame is None:
                raise ValueError(f"Unreadable frame: {jpgs[idx]}")
            dets = identifier.detect(frame)
            key = (seq_name, frame_num)
            cached_predictions[key] = [
                (tuple(d["raw_bbox"]), float(d["score"])) for d in dets
            ]
            gt_by_seq_frame[key] = frame_gt.get(frame_num, [])
            total_frames += 1

        if verbose:
            print(f"[dev-sweep] Cached {limit} frames from {seq_name} at conf>={min_conf:.2f}")

    elapsed_s = time.perf_counter() - t0
    report = score_confidence_grid_from_cache(
        cached_predictions, gt_by_seq_frame, thresholds=sorted_thresholds
    )
    report.update(
        {
            "sequences": seq_list,
            "total_frames": total_frames,
            "weights": portable_path(run_cfg["detector"]["weights"], root=project_root),
            "elapsed_s": round(elapsed_s, 2),
        }
    )

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        json_path = out_root / "dev_threshold_sweep.json"
        csv_path = out_root / "dev_threshold_sweep.csv"
        png_path = out_root / "dev_pr_curve.png"

        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(report["rows"][0].keys()))
            writer.writeheader()
            writer.writerows(report["rows"])

        plot_dev_pr_curve(report, save_path=png_path, show=False)
        report["json_path"] = portable_path(json_path, root=project_root)
        report["csv_path"] = portable_path(csv_path, root=project_root)
        report["pr_curve_png"] = portable_path(png_path, root=project_root)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def plot_training_curves(training_summary, *, save_path=None, show=False):
    """Render a compact 2-panel YOLOv8s fine-tuning curve figure (losses & mAP)."""
    epochs_data = training_summary["epochs"]
    ep = [row["epoch"] for row in epochs_data]
    train_box = [row["train_box_loss"] for row in epochs_data]
    val_box = [row["val_box_loss"] for row in epochs_data]
    train_cls = [row["train_cls_loss"] for row in epochs_data]
    val_cls = [row["val_cls_loss"] for row in epochs_data]
    prec = [(row["precision"] or 0.0) * 100.0 for row in epochs_data]
    rec = [(row["recall"] or 0.0) * 100.0 for row in epochs_data]
    map50 = [(row["map50"] or 0.0) * 100.0 for row in epochs_data]
    map50_95 = [(row["map50_95"] or 0.0) * 100.0 for row in epochs_data]
    best_ep = training_summary["best_epoch"]["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=110)

    axes[0].plot(ep, train_box, label="Train box loss", color="#1f77b4", linewidth=2)
    axes[0].plot(ep, val_box, label="Val box loss", color="#1f77b4", linestyle="--", linewidth=2)
    axes[0].plot(ep, train_cls, label="Train cls loss", color="#ff7f0e", linewidth=2)
    axes[0].plot(ep, val_cls, label="Val cls loss", color="#ff7f0e", linestyle="--", linewidth=2)
    axes[0].axvline(best_ep, color="#666666", linestyle=":", linewidth=1.4, label=f"Best epoch ({best_ep})")
    axes[0].set_title("Box & Classification Loss (VisDrone2019-DET)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper right")

    axes[1].plot(ep, map50, label="Val mAP@50", color="#2ca02c", linewidth=2.2)
    axes[1].plot(ep, map50_95, label="Val mAP@50-95", color="#1f77b4", linewidth=2.2)
    axes[1].plot(ep, prec, label="Val Precision", color="#9467bd", linestyle="--", linewidth=1.6)
    axes[1].plot(ep, rec, label="Val Recall", color="#d62728", linestyle="--", linewidth=1.6)
    axes[1].axvline(best_ep, color="#666666", linestyle=":", linewidth=1.4)
    axes[1].set_title("Validation Detection Metrics (All 10 VisDrone Classes)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, min(100.0, max(prec + rec + map50 + [20.0]) * 1.18))
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower right")

    fig.suptitle("YOLOv8s Fine-Tuning Progress on VisDrone2019-DET", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_dev_pr_curve(sweep_report, *, save_path=None, show=False):
    """Plot Dev Precision-Recall curve and F1 vs. confidence threshold sweep."""
    rows = sweep_report["rows"]
    confs = [r["confidence"] for r in rows]
    precs = [(r["precision_visible"] or 0.0) * 100.0 for r in rows]
    recs = [(r["recall_visible"] or 0.0) * 100.0 for r in rows]
    f1s = [(r["f1_visible"] or 0.0) * 100.0 for r in rows]
    best = sweep_report["best_operating_point"]
    best_conf = best["confidence"]
    best_p = (best["precision_visible"] or 0.0) * 100.0
    best_r = (best["recall_visible"] or 0.0) * 100.0
    best_f1 = (best["f1_visible"] or 0.0) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=110)

    axes[0].plot(recs, precs, marker="o", color="#1f77b4", linewidth=2, markersize=5.5)
    axes[0].scatter([best_r], [best_p], color="#d62728", s=95, zorder=5, label=f"Selected conf={best_conf:.2f} (F1={best_f1:.1f}%)")
    for idx, (r_val, p_val, c_val) in enumerate(zip(recs, precs, confs)):
        is_best = abs(c_val - best_conf) < 1e-6
        if is_best or idx in (0, 2, 4, len(confs) - 1):
            offset = (10, 6) if not is_best else (10, 8)
            if idx == len(confs) - 1 and not is_best:
                offset = (-26, 8)
            axes[0].annotate(
                f"{c_val:.2f}",
                (r_val, p_val),
                textcoords="offset points",
                xytext=offset,
                fontsize=8.5,
                fontweight="bold" if is_best else "normal",
                color="#b30000" if is_best else "#222222",
            )
    r_pad_lo = max(0.0, min(recs, default=0.0) - 10.0)
    r_pad_hi = min(100.0, max(recs, default=100.0) + 12.0)
    p_pad_lo = max(0.0, min(precs, default=0.0) - 10.0)
    p_pad_hi = min(100.0, max(precs, default=100.0) + 12.0)
    axes[0].set_title("Dev Split Precision–Recall Curve (Visible Cat-1)")
    axes[0].set_xlabel("Recall (%)")
    axes[0].set_ylabel("Precision (%)")
    axes[0].set_xlim(r_pad_lo, r_pad_hi)
    axes[0].set_ylim(p_pad_lo, p_pad_hi)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="lower left")

    axes[1].plot(confs, precs, marker="s", label="Precision (vis)", color="#1f77b4", linewidth=1.8)
    axes[1].plot(confs, recs, marker="^", label="Recall (vis)", color="#2ca02c", linewidth=1.8)
    axes[1].plot(confs, f1s, marker="o", label="F1 (vis)", color="#d62728", linewidth=2.2)
    axes[1].axvline(best_conf, color="#d62728", linestyle="--", linewidth=1.4, label=f"Frozen conf={best_conf:.2f}")
    axes[1].set_title("Dev Threshold Calibration (Frozen Before Held-Out Eval)")
    axes[1].set_xlabel("Confidence Threshold")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5, loc="lower left")

    fig.suptitle("VisDrone-Fine-Tuned YOLOv8s — Dev Confidence Calibration", fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _extract_split_metrics(batch_summary, split_key):
    """Extract pooled metrics dictionary for ``'Dev'``, ``'Held-Out'``, or ``'Overall'``."""
    agg = batch_summary["aggregate"]
    bucket = agg if split_key == "Overall" else agg["by_split"][split_key]
    vis = bucket["pooled_detection_visible"]
    mot = bucket["pooled_mot"]
    brk = bucket["pooled_fp_breakdown"]
    return {
        "frames": bucket["total_frames"],
        "precision_visible": vis["precision"],
        "recall_visible": vis["recall"],
        "f1_visible": vis["f1"],
        "mota": mot["mota"],
        "idf1": mot["idf1"],
        "id_switches": mot["id_switches"],
        "frag": mot["frag"],
        "cat2_fp_share": brk["cat2_share"],
        "fps": bucket["overall_processing_fps"],
    }


def build_model_characteristics_rows(
    baseline_summary,
    finetuned_summary,
    *,
    finetuned_confidence=0.45,
):
    """Build a model characteristics & headline accuracy table for Rubric §5."""
    def _fmt_pct(val):
        return f"{val:.1%}" if val is not None else "—"

    def _fmt_f(val):
        return f"{val:.3f}" if val is not None else "—"

    base_dev = _extract_split_metrics(baseline_summary, "Dev")
    base_ho = _extract_split_metrics(baseline_summary, "Held-Out")
    ft_dev = _extract_split_metrics(finetuned_summary, "Dev")
    ft_ho = _extract_split_metrics(finetuned_summary, "Held-Out")

    # Average post-warmup blob visible recall across sequences from baseline summary.
    blob_dev_vals = [
        r["blob_recall_post_warmup"]
        for r in baseline_summary.get("sequences", [])
        if r.get("split") == "Dev" and r.get("blob_recall_post_warmup") is not None
    ]
    blob_ho_vals = [
        r["blob_recall_post_warmup"]
        for r in baseline_summary.get("sequences", [])
        if r.get("split") == "Held-Out" and r.get("blob_recall_post_warmup") is not None
    ]
    blob_dev_str = (
        f"{(sum(blob_dev_vals) / len(blob_dev_vals)):.1%} rec (motion-only)"
        if blob_dev_vals
        else "—"
    )
    blob_ho_str = (
        f"{(sum(blob_ho_vals) / len(blob_ho_vals)):.1%} rec (motion-only)"
        if blob_ho_vals
        else "—"
    )

    return [
        [
            "Classical MOG2 Foreground Blobs",
            "Unsupervised background subtraction + morphology",
            "None (online per-clip 400-frame history)",
            "0 (non-parametric)",
            "960 px stabilized",
            "Class-agnostic motion",
            "No (stationary people fade into BG)",
            "No",
            blob_dev_str,
            blob_ho_str,
        ],
        [
            "Blob + HOG / Linear SVM",
            "Classical feature descriptor + linear classifier on MOG2 proposals",
            "MOT-val `086` (fit) / `117` (select `C=0.1`)",
            "Linear SVM (~3.8k HOG weights)",
            "64×128 HOG crops on 960 px blobs",
            "2 (pedestrian vs. BG; `C=0.1`)",
            "No (bounded by MOG2 proposal recall)",
            "No (Cat-1 vs. BG)",
            "Val F1 0.53% (`117`, 120f)",
            "MOT-test-dev `297`: Prec 22.8% / Rec 5.2% (8.5% post-warmup)*",
        ],
        [
            "Zero-Shot COCO YOLOv8s",
            "Pretrained single-stage CNN detector (tiled)",
            "MS COCO 2017 (80 classes, ground-level)",
            "~11.1M (FP16/FP32)",
            "640×640 overlapping tiles + full",
            "80 (filters `person`=0; conf=0.20)",
            "Yes",
            "No (conflates Cat-1 & Cat-2)",
            f"F1 {_fmt_pct(base_dev['f1_visible'])} / MOTA {_fmt_f(base_dev['mota'])}",
            f"F1 {_fmt_pct(base_ho['f1_visible'])} / MOTA {_fmt_f(base_ho['mota'])}",
        ],
        [
            "**VisDrone-Fine-Tuned YOLOv8s**",
            "Domain-adapted single-stage CNN detector (tiled)",
            "COCO init → VisDrone2019-DET-train (6,471 aerial imgs)",
            "~11.1M (FP16 AMP)",
            "640×640 overlapping tiles + full",
            f"10 VisDrone (filters `pedestrian`=0; conf={finetuned_confidence:.2f})",
            "Yes",
            "**Yes** (`pedestrian` vs. `people`)",
            f"**F1 {_fmt_pct(ft_dev['f1_visible'])} / MOTA {_fmt_f(ft_dev['mota'])}**",
            f"**F1 {_fmt_pct(ft_ho['f1_visible'])} / MOTA {_fmt_f(ft_ho['mota'])}**",
        ],
    ]


def build_model_comparison_rows(
    baseline_summary,
    finetuned_summary,
    *,
    baseline_label="Zero-Shot COCO YOLOv8s",
    finetuned_label="VisDrone-Fine-Tuned YOLOv8s",
):
    """Build apples-to-apples Dev / Held-Out / Overall comparison table rows."""
    def _fmt_pct(val):
        return f"{val:.1%}" if val is not None else "—"

    def _fmt_f(val):
        return f"{val:.3f}" if val is not None else "—"

    def _fmt_delta_pp(new_v, old_v):
        if new_v is None or old_v is None:
            return "—"
        return f"{(new_v - old_v) * 100.0:+.1f} pp"

    def _fmt_delta_f(new_v, old_v):
        if new_v is None or old_v is None:
            return "—"
        return f"{(new_v - old_v):+.3f}"

    def _fmt_delta_i(new_v, old_v):
        if new_v is None or old_v is None:
            return "—"
        return f"{int(new_v) - int(old_v):+d}"

    rows = []
    for split_key in ("Dev", "Held-Out", "Overall"):
        b = _extract_split_metrics(baseline_summary, split_key)
        f = _extract_split_metrics(finetuned_summary, split_key)
        rows.append(
            [
                split_key,
                baseline_label,
                _fmt_pct(b["precision_visible"]),
                _fmt_pct(b["recall_visible"]),
                _fmt_pct(b["f1_visible"]),
                _fmt_f(b["mota"]),
                _fmt_f(b["idf1"]),
                b["id_switches"],
                b["frag"],
                _fmt_pct(b["cat2_fp_share"]),
                f"{b['fps']:.2f}" if b["fps"] else "—",
            ]
        )
        rows.append(
            [
                split_key,
                f"**{finetuned_label}**",
                f"**{_fmt_pct(f['precision_visible'])}**",
                f"**{_fmt_pct(f['recall_visible'])}**",
                f"**{_fmt_pct(f['f1_visible'])}**",
                f"**{_fmt_f(f['mota'])}**",
                f"**{_fmt_f(f['idf1'])}**",
                f"**{f['id_switches']}**",
                f"**{f['frag']}**",
                f"**{_fmt_pct(f['cat2_fp_share'])}**",
                f"{f['fps']:.2f}" if f["fps"] else "—",
            ]
        )
        rows.append(
            [
                split_key,
                "_Δ (Fine-Tuned − COCO)_",
                _fmt_delta_pp(f["precision_visible"], b["precision_visible"]),
                _fmt_delta_pp(f["recall_visible"], b["recall_visible"]),
                _fmt_delta_pp(f["f1_visible"], b["f1_visible"]),
                _fmt_delta_f(f["mota"], b["mota"]),
                _fmt_delta_f(f["idf1"], b["idf1"]),
                _fmt_delta_i(f["id_switches"], b["id_switches"]),
                _fmt_delta_i(f["frag"], b["frag"]),
                _fmt_delta_pp(f["cat2_fp_share"], b["cat2_fp_share"]),
                f"{(f['fps'] - b['fps']):+.2f}" if (f["fps"] and b["fps"]) else "—",
            ]
        )
    return rows


def plot_model_comparison(
    baseline_summary,
    finetuned_summary,
    *,
    baseline_label="Zero-Shot COCO YOLOv8s",
    finetuned_label="VisDrone-Fine-Tuned YOLOv8s",
    save_path=None,
    show=False,
):
    """Render side-by-side Zero-Shot COCO vs. VisDrone-Fine-Tuned comparison charts."""
    splits = ("Dev", "Held-Out", "Overall")
    base_m = {s: _extract_split_metrics(baseline_summary, s) for s in splits}
    fine_m = {s: _extract_split_metrics(finetuned_summary, s) for s in splits}

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=110)

    # Panel 1: Pooled Held-Out & Overall key metrics (Precision, Recall, F1, IDF1, Cat-2 FP Share).
    metric_specs = [
        ("Prec (vis)", "precision_visible"),
        ("Rec (vis)", "recall_visible"),
        ("F1 (vis)", "f1_visible"),
        ("IDF1", "idf1"),
        ("Cat-2 FP\nShare (↓)", "cat2_fp_share"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.36
    b_vals = [(base_m["Held-Out"][k] or 0.0) * 100.0 for _, k in metric_specs]
    f_vals = [(fine_m["Held-Out"][k] or 0.0) * 100.0 for _, k in metric_specs]

    bars_b = axes[0].bar(x - width / 2, b_vals, width, label=baseline_label, color="#7f9bb8")
    bars_f = axes[0].bar(x + width / 2, f_vals, width, label=finetuned_label, color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for label, _ in metric_specs], fontsize=9)
    axes[0].set_ylabel("Percentage (%)")
    left_max = max(b_vals + f_vals, default=50.0)
    axes[0].set_ylim(0, min(100.0, max(left_max * 1.32, 65.0)))
    axes[0].set_title("Held-Out Split: Zero-Shot COCO vs. Fine-Tuned")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper right")
    for bars in (bars_b, bars_f):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    # Panel 2: Split-by-split F1 (vis) and MOTA across Dev, Held-Out, and Overall.
    x2 = np.arange(len(splits))
    b_f1 = [(base_m[s]["f1_visible"] or 0.0) * 100.0 for s in splits]
    f_f1 = [(fine_m[s]["f1_visible"] or 0.0) * 100.0 for s in splits]
    b_mota = [(base_m[s]["mota"] or 0.0) * 100.0 for s in splits]
    f_mota = [(fine_m[s]["mota"] or 0.0) * 100.0 for s in splits]

    w2 = 0.20
    b1 = axes[1].bar(x2 - 1.5 * w2, b_f1, w2, label="COCO F1 (vis)", color="#7f9bb8")
    b2 = axes[1].bar(x2 - 0.5 * w2, f_f1, w2, label="Fine-Tuned F1 (vis)", color="#2ca02c")
    b3 = axes[1].bar(x2 + 0.5 * w2, b_mota, w2, label="COCO MOTA×100", color="#f2a65a")
    b4 = axes[1].bar(x2 + 1.5 * w2, f_mota, w2, label="Fine-Tuned MOTA×100", color="#d62728")
    axes[1].axhline(0.0, color="#333333", linewidth=1.0)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(list(splits), fontsize=9.5)
    axes[1].set_ylabel("Score (% / MOTA×100)")
    y_min = min(min(b_mota + f_mota, default=0.0) - 16.0, -15.0)
    y_max = max(max(b_f1 + f_f1 + b_mota + f_mota, default=60.0) + 34.0, 98.0)
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_title("Detection F1 & Tracking MOTA Across Splits")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2, loc="upper right")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 2.0 if h >= 0 else -2.5
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                h + offset,
                f"{h:.1f}",
                ha="center",
                va=va,
                fontsize=7.6,
            )

    fig.suptitle(
        f"{baseline_label} vs. {finetuned_label} (Full-Length VisDrone2019-MOT-val)",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
