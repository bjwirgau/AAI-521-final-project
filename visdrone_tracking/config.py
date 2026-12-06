"""Defaults and validation for the editable notebook configuration."""

from pathlib import Path

import numpy as np


def default_config(project_root):
    project_root = Path(project_root)
    raw_dir = project_root / "data" / "raw"
    outputs_dir = project_root / "outputs"
    return {
        "mode": "visdrone",  # visdrone | images | video
        "visdrone_root": str(raw_dir / "VisDrone2019-MOT-val"),
        "visdrone_sequence": "uav0000086_00000_v",  # None selects first sequence
        "source": str(raw_dir / "clip.mp4"),
        "target_categories": [1],  # this COCO-person pipeline exports category 1 only
        "jpg_fps": 30.0,  # assumption; verify against your release metadata
        "target_width": 960,
        "max_frames": None,  # None = all frames. Use 300 for testing purposes
        "stabilize": True,
        "min_matches": 12, "min_inlier_ratio": 0.45,
        "min_valid_fraction": 0.70, "max_frame_jump_px": 90.0,
        "output_root": str(outputs_dir / "merged_tracking"),
        "save_preview_every": 100,
        "ingestion": {
            "audit_dataset": True,
            "cache_frames": "none",  # none | sampled | all; one NPZ per cached frame
            "diagnostic_indices": [0, 45, 180, 320],  # zero-based; bounded sample set
            "max_diagnostic_samples": 4,
            "temporal_average_frames": 50,
            "save_diagnostic_figure": True,
            "export_ground_truth_csv": False,  # optional copy; source annotations are retained
        },
        "detector": {
            "backend": "ultralytics",  # opencv_dnn or ultralytics, explicitly selected
            "weights": str(project_root / "models" / "yolov8s.pt"),
            "onnx": str(project_root / "models" / "yolov8s.onnx"),
            "prepare_if_missing": True,
            "input_size": 640, "num_classes": 80, "person_class": 0,
            "confidence": 0.20, "nms_iou": 0.45,
            "tile_size": 640, "tile_overlap": 0.25, "include_full_frame": True,
            "device": "auto",  # Ultralytics: CUDA, then Apple MPS, then CPU
            "min_valid_coverage": 0.50,
        },
        "blob": {
            "history": 400, "var_threshold": 25.0, "detect_shadows": True,
            "warmup_frames": 20, "morph_kernel_size": 3, "close_iterations": 2,
            "min_area": 30, "max_area": 12000, "min_aspect": 0.12, "max_aspect": 4.0,
            "diagnostic_indices": [0, 45, 180, 320],
            "max_diagnostic_samples": 4,
            "save_diagnostic_figure": True,
            "candidate_iou": 0.30,
            "support_fraction": 0.10,  # descriptive foreground-support threshold, NOT a person gate
            "support_blob_iou": 0.10,
        },
        "tracking": {
            "min_hits": 3, "max_lost_seconds": 1.5, "max_tentative_misses": 1,
            "gate_pixels": 60.0, "use_appearance": True,
            "appearance_gate": 0.80, "appearance_weight": 0.25,
            "export_predicted_to_visdrone": False,
        },
    }


def validate_config(cfg):
    if cfg["mode"] not in ("visdrone", "images", "video"):
        raise ValueError("Unknown source mode")
    for key in ("jpg_fps",):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0: raise ValueError(f"Invalid {key}")
    for key in ("max_frames", "target_width"):
        value=cfg[key]
        if value is not None and (isinstance(value,bool) or not isinstance(value,int) or value <= 0):
            raise ValueError(f"{key} must be a positive integer or None")
    if cfg["target_categories"] != [1]:
        raise ValueError("This COCO-person adapter supports pedestrian category 1 only; do not relabel category 2")

    d=cfg["detector"]
    if d["backend"] not in ("opencv_dnn","ultralytics"): raise ValueError("Unsupported detector backend")
    if d["input_size"] <= 0 or d["input_size"] % 32: raise ValueError("input_size must be a positive multiple of 32")
    if d["tile_size"] < 32 or not 0 <= d["tile_overlap"] < 1: raise ValueError("Invalid tile settings")
    if not 0 < d["confidence"] < 1 or not 0 < d["nms_iou"] < 1: raise ValueError("Invalid detector thresholds")
    if not 0 <= d["person_class"] < d["num_classes"]: raise ValueError("Invalid person class index")
    if not 0 <= d["min_valid_coverage"] <= 1: raise ValueError("Invalid valid-mask coverage")

    t=cfg["tracking"]
    if t["min_hits"] < 1 or t["max_lost_seconds"] < 0 or t["max_tentative_misses"] < 0 or t["gate_pixels"] <= 0:
        raise ValueError("Invalid tracker settings")
    if not 0 <= t["appearance_weight"] <= 1 or not 0 <= t["appearance_gate"] <= 1:
        raise ValueError("Invalid appearance settings")

    b=cfg["blob"]
    if b["morph_kernel_size"] < 1 or b["morph_kernel_size"] % 2 == 0: raise ValueError("Morphology kernel must be positive and odd")
    if b["warmup_frames"] < 0 or b["min_area"] <= 0 or b["max_area"] < b["min_area"]: raise ValueError("Invalid blob settings")
    if cfg["save_preview_every"] < 1: raise ValueError("save_preview_every must be positive")
    if cfg["min_matches"] < 3 or not 0 < cfg["min_inlier_ratio"] <= 1 or not 0 < cfg["min_valid_fraction"] <= 1:
        raise ValueError("Invalid alignment settings")
    ing=cfg.get("ingestion",{})
    if ing.get("cache_frames","none") not in ("none","sampled","all"):
        raise ValueError("cache_frames must be none, sampled, or all")
    for key,default in (("max_diagnostic_samples",4),("temporal_average_frames",50)):
        v=ing.get(key,default)
        if isinstance(v,bool) or not isinstance(v,int) or v<1: raise ValueError(f"Invalid ingestion {key}")
    inds=ing.get("diagnostic_indices",[0,45,180,320])
    if not isinstance(inds,(list,tuple)) or any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in inds):
        raise ValueError("diagnostic_indices must be nonnegative integer indices")

    for key in ("candidate_iou","support_fraction","support_blob_iou"):
        if not 0 <= b.get(key,.3) <= 1: raise ValueError(f"Invalid blob {key}")
    if b.get("max_diagnostic_samples",4)<1: raise ValueError("Blob sample limit must be positive")
    if any(not isinstance(i,int) or i<0 for i in b.get("diagnostic_indices",[0,45,180,320])):
        raise ValueError("Blob diagnostic indices must be nonnegative integers")
    return cfg
