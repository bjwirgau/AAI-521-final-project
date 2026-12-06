from pathlib import Path

import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.ingestion.sources import write_checked


def write_images(folder, levels=(40, 70, 100), shape=(120, 160, 3), names=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if names is None:
        names = [f"{i:06d}.jpg" for i in range(1, len(levels) + 1)]
    for name, value in zip(names, levels, strict=True):
        write_checked(folder / name, np.full(shape, value, dtype=np.uint8))
    return folder


def image_config(root, frames=(40, 70, 100)):
    root = Path(root)
    images = write_images(root / "images", frames)
    cfg = default_config(root)
    cfg.update(mode="images", source=str(images), jpg_fps=10.0, target_width=None, stabilize=False)
    cfg["ingestion"].update(diagnostic_indices=[0, 1, 2], max_diagnostic_samples=2,
                            temporal_average_frames=2)
    return cfg


def label(frame=1, gt_id=7, box=(12, 12, 20, 32), *, score=1, category=1, occlusion=0):
    x, y, width, height = box
    return {
        "frame": frame, "gt_id": gt_id, "left": float(x), "top": float(y),
        "width": float(width), "height": float(height), "score": score,
        "category": category, "truncation": 0, "occlusion": occlusion,
    }


def detection(box=(12.0, 12.0, 20.0, 32.0), *, score=0.8, category=1, descriptor=None):
    return {
        "bbox": box, "raw_bbox": box, "score": score, "label": "person",
        "category": category, "descriptor": descriptor,
    }
