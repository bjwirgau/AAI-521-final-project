"""Default configuration values, validation, and portable path helpers."""

import copy
from pathlib import Path
import tempfile

import numpy as np

PACKAGE_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def portable_path(path, root=None):
    """Format ``path`` as a portable POSIX string without exposing local user dirs.

    Paths inside ``root`` (defaulting to the repository root) become relative
    POSIX paths (e.g. ``outputs/merged_tracking/...``). Paths inside the system
    temp directory become ``<temp>/...``; other paths inside the user home
    become ``~/...``. Never climbs outside ``root`` with ``../../Users/...``.
    """
    if path is None:
        return None
    raw = str(path)
    if not raw:
        return raw

    target = Path(raw)
    base = Path(root) if root is not None else PACKAGE_PROJECT_ROOT
    try:
        resolved_target = target.resolve()
        resolved_base = base.resolve()
        rel = resolved_target.relative_to(resolved_base)
        return rel.as_posix() or "."
    except (OSError, ValueError):
        pass

    try:
        resolved_target = target.resolve()
        temp_root = Path(tempfile.gettempdir()).resolve()
        rel_tmp = resolved_target.relative_to(temp_root)
        return f"<temp>/{rel_tmp.as_posix()}" if rel_tmp.parts else "<temp>"
    except (OSError, ValueError):
        pass

    try:
        resolved_target = target.resolve()
        home_root = Path.home().resolve()
        rel_home = resolved_target.relative_to(home_root)
        return f"~/{rel_home.as_posix()}" if rel_home.parts else "~"
    except (OSError, ValueError):
        pass

    # Fallback for external drives/roots: keep at most the final two segments.
    posix_parts = [p for p in target.parts if p not in ("/", "\\") and not p.endswith(":")]
    if len(posix_parts) > 2:
        return "/".join(posix_parts[-2:])
    return target.as_posix()


def sanitize_config_paths(cfg, root=None):
    """Return a deep copy of ``cfg`` with local filesystem paths sanitized."""
    clean = copy.deepcopy(cfg)
    for key in ("visdrone_root", "source", "output_root"):
        if key in clean and clean[key] is not None:
            clean[key] = portable_path(clean[key], root=root)
    detector = clean.get("detector")
    if isinstance(detector, dict):
        for key in ("weights", "onnx"):
            if key in detector and detector[key] is not None:
                detector[key] = portable_path(detector[key], root=root)
    return clean


def default_config(project_root):
    """Build a fresh default configuration dictionary anchored at ``project_root``.

    Args:
        project_root: Repository root directory (``str`` or ``Path``).

    Returns:
        Nested ``dict`` containing source, preprocessing, blob, detector, and
        tracker settings.
    """
    project_root = Path(project_root)
    raw_dir = project_root / "data" / "raw"
    outputs_dir = project_root / "outputs"
    return {
        "mode": "visdrone",  # visdrone | images | video
        "visdrone_root": str(raw_dir / "VisDrone2019-MOT-val"),
        "visdrone_sequence": "uav0000086_00000_v",  # None selects first sequence
        "source": str(raw_dir / "clip.mp4"),
        "target_categories": [1],  # COCO-person adapter exports category 1 only
        "jpg_fps": 30.0,  # Explicit assumption; verify against release metadata
        "target_width": 960,
        "max_frames": None,  # None processes every frame; use e.g. 300 for quick runs
        "stabilize": True,
        "min_matches": 12,
        "min_inlier_ratio": 0.45,
        "min_valid_fraction": 0.70,
        "max_frame_jump_px": 90.0,
        "max_warp_drift_px": 45.0,
        "min_alignment_scale": 0.85,
        "max_alignment_scale": 1.15,
        "max_warp_fallback_frames": 8,
        "output_root": str(outputs_dir / "merged_tracking"),
        "save_preview_every": 100,
        "ingestion": {
            "audit_dataset": True,
            "cache_frames": "none",  # none | sampled | all; one NPZ per cached frame
            "diagnostic_indices": [0, 45, 180, 320],  # Zero-based bounded sample set
            "max_diagnostic_samples": 4,
            "temporal_average_frames": 50,
            "save_diagnostic_figure": True,
            "export_ground_truth_csv": False,  # Source annotations remain unmodified
        },
        "detector": {
            "backend": "ultralytics",  # ultralytics | opencv_dnn
            "weights": str(project_root / "models" / "yolov8s.pt"),
            "onnx": str(project_root / "models" / "yolov8s.onnx"),
            "prepare_if_missing": True,
            "input_size": 640,
            "num_classes": 80,
            "person_class": 0,
            "confidence": 0.20,
            "nms_iou": 0.45,
            "tile_size": 640,
            "tile_overlap": 0.25,
            "include_full_frame": True,
            "device": "auto",  # Ultralytics: CUDA, then Apple MPS, then CPU
            "min_valid_coverage": 0.50,
        },
        "blob": {
            "history": 400,
            "var_threshold": 25.0,
            "detect_shadows": True,
            "warmup_frames": 20,
            "morph_kernel_size": 3,
            "close_iterations": 2,
            "min_area": 30,
            "max_area": 12000,
            "min_aspect": 0.12,
            "max_aspect": 4.0,
            "diagnostic_indices": [0, 45, 180, 320],
            "max_diagnostic_samples": 4,
            "save_diagnostic_figure": True,
            "candidate_iou": 0.30,
            "support_fraction": 0.10,  # Descriptive motion-support threshold only
            "support_blob_iou": 0.10,
        },
        "tracking": {
            "min_hits": 3,
            "max_lost_seconds": 1.5,
            "max_tentative_misses": 1,
            "gate_pixels": 60.0,
            "iou_weight": 0.0,
            "use_appearance": True,
            "appearance_gate": 0.80,
            "appearance_weight": 0.25,
            "descriptor_ema_alpha": 0.20,
            "export_predicted_to_visdrone": False,
        },
    }


def _is_positive_int(value):
    """Return True if ``value`` is a positive integer (excluding booleans)."""
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _is_nonnegative_int(value):
    """Return True if ``value`` is a non-negative integer (excluding booleans)."""
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def validate_config(cfg):
    """Validate all pipeline configuration fields and raise ``ValueError`` on misuse.

    Args:
        cfg: Configuration dictionary produced by ``default_config`` or user edits.

    Returns:
        The validated ``cfg`` dictionary unchanged.
    """
    if cfg["mode"] not in ("visdrone", "images", "video"):
        raise ValueError("Unknown source mode")

    if not np.isfinite(cfg["jpg_fps"]) or cfg["jpg_fps"] <= 0:
        raise ValueError("Invalid jpg_fps")

    for key in ("max_frames", "target_width"):
        value = cfg[key]
        if value is not None and not _is_positive_int(value):
            raise ValueError(f"{key} must be a positive integer or None")

    if cfg["target_categories"] != [1]:
        raise ValueError(
            "This COCO-person adapter supports pedestrian category 1 only; "
            "do not relabel category 2"
        )

    # Validate person detector parameters.
    det = cfg["detector"]
    if det["backend"] not in ("opencv_dnn", "ultralytics"):
        raise ValueError("Unsupported detector backend")
    if det["input_size"] <= 0 or det["input_size"] % 32 != 0:
        raise ValueError("input_size must be a positive multiple of 32")
    if det["tile_size"] < 32 or not 0 <= det["tile_overlap"] < 1:
        raise ValueError("Invalid tile settings")
    if not 0 < det["confidence"] < 1 or not 0 < det["nms_iou"] < 1:
        raise ValueError("Invalid detector thresholds")
    if not 0 <= det["person_class"] < det["num_classes"]:
        raise ValueError("Invalid person class index")
    if not 0 <= det["min_valid_coverage"] <= 1:
        raise ValueError("Invalid valid-mask coverage")

    # Validate multi-object tracker parameters.
    trk = cfg["tracking"]
    if (
        trk["min_hits"] < 1
        or trk["max_lost_seconds"] < 0
        or trk["max_tentative_misses"] < 0
        or trk["gate_pixels"] <= 0
    ):
        raise ValueError("Invalid tracker settings")
    if not 0 <= trk["appearance_weight"] <= 1 or not 0 <= trk["appearance_gate"] <= 1:
        raise ValueError("Invalid appearance settings")
    if not 0 <= trk.get("iou_weight", 0.35) <= 1:
        raise ValueError("Invalid tracker iou_weight")
    if not 0 < trk.get("descriptor_ema_alpha", 0.20) <= 1:
        raise ValueError("Invalid tracker descriptor_ema_alpha")

    # Validate foreground blob detector parameters.
    blob = cfg["blob"]
    if blob["morph_kernel_size"] < 1 or blob["morph_kernel_size"] % 2 == 0:
        raise ValueError("Morphology kernel must be positive and odd")
    if (
        blob["warmup_frames"] < 0
        or blob["min_area"] <= 0
        or blob["max_area"] < blob["min_area"]
    ):
        raise ValueError("Invalid blob settings")
    if cfg["save_preview_every"] < 1:
        raise ValueError("save_preview_every must be positive")
    if (
        cfg["min_matches"] < 3
        or not 0 < cfg["min_inlier_ratio"] <= 1
        or not 0 < cfg["min_valid_fraction"] <= 1
    ):
        raise ValueError("Invalid alignment settings")
    if cfg.get("max_warp_drift_px", 20.0) <= 0:
        raise ValueError("max_warp_drift_px must be positive")
    min_scale = cfg.get("min_alignment_scale", 0.85)
    max_scale = cfg.get("max_alignment_scale", 1.15)
    if not (0 < min_scale <= 1.0 <= max_scale):
        raise ValueError("Invalid alignment scale bounds")
    if not _is_nonnegative_int(cfg.get("max_warp_fallback_frames", 2)):
        raise ValueError("max_warp_fallback_frames must be a nonnegative integer")

    # Validate ingestion session options.
    ingestion = cfg.get("ingestion", {})
    if ingestion.get("cache_frames", "none") not in ("none", "sampled", "all"):
        raise ValueError("cache_frames must be none, sampled, or all")
    for key, default_val in (
        ("max_diagnostic_samples", 4),
        ("temporal_average_frames", 50),
    ):
        if not _is_positive_int(ingestion.get(key, default_val)):
            raise ValueError(f"Invalid ingestion {key}")
    diag_indices = ingestion.get("diagnostic_indices", [0, 45, 180, 320])
    if not isinstance(diag_indices, (list, tuple)) or any(
        not _is_nonnegative_int(idx) for idx in diag_indices
    ):
        raise ValueError("diagnostic_indices must be nonnegative integer indices")

    for key in ("candidate_iou", "support_fraction", "support_blob_iou"):
        if not 0 <= blob.get(key, 0.3) <= 1:
            raise ValueError(f"Invalid blob {key}")
    if blob.get("max_diagnostic_samples", 4) < 1:
        raise ValueError("Blob sample limit must be positive")
    blob_indices = blob.get("diagnostic_indices", [0, 45, 180, 320])
    if any(not _is_nonnegative_int(idx) for idx in blob_indices):
        raise ValueError("Blob diagnostic indices must be nonnegative integers")

    return cfg
