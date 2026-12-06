"""VisDrone annotations and streaming image or video frame sources."""

from pathlib import Path
import re

import cv2
import numpy as np

from ..config import validate_config


def natural_key(path_or_name):
    """Build a sort key that orders embedded integers numerically."""
    name = path_or_name.name if isinstance(path_or_name, Path) else str(path_or_name)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def list_sorted_jpgs(folder):
    """Return naturally sorted ``.jpg`` / ``.jpeg`` paths inside ``folder``."""
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {folder}")
    jpgs = sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
        ],
        key=natural_key,
    )
    if not jpgs:
        raise FileNotFoundError(f"No .jpg/.jpeg images found in: {folder}")
    return jpgs


def read_checked(path, flags=cv2.IMREAD_COLOR):
    """Read an image with OpenCV and raise ``ValueError`` if decoding fails."""
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def write_checked(path, image):
    """Write an image with OpenCV and raise ``OSError`` if encoding fails."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Image write failed: {path}")


class VisDroneDataset:
    """Resolve sequences, parse 10-column MOT labels, and audit an archive."""

    def __init__(self, root):
        """Initialize dataset helper rooted at an extracted VisDrone-MOT split."""
        self.root = Path(root)

    @staticmethod
    def load_annotations(txt_path):
        """Parse a 10-column VisDrone-MOT annotation file with strict validation."""
        txt_path = Path(txt_path)
        if not txt_path.is_file():
            raise FileNotFoundError(f"VisDrone annotation file not found: {txt_path}")

        rows = []
        lines = txt_path.read_text(encoding="utf-8").splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = [value.strip() for value in line.rstrip(",").split(",")]
            if len(parts) != 10:
                raise ValueError(
                    f"{txt_path}:{line_no}: expected 10 columns, got {len(parts)}"
                )
            vals = [float(value) for value in parts]
            if not all(np.isfinite(vals)):
                raise ValueError(f"{txt_path}:{line_no}: contains NaN or infinite values")
            for col_idx in (0, 1, 6, 7, 8, 9):
                if vals[col_idx] != int(vals[col_idx]):
                    raise ValueError(
                        f"{txt_path}:{line_no}: column {col_idx} must be an integer"
                    )
            if vals[0] < 1 or vals[4] < 0 or vals[5] < 0:
                raise ValueError(
                    f"{txt_path}:{line_no}: invalid frame or box dimensions"
                )
            if vals[6] not in (0, 1) or not 0 <= vals[7] <= 11:
                raise ValueError(f"{txt_path}:{line_no}: invalid score/category")
            if vals[6] == 1 and (vals[4] <= 0 or vals[5] <= 0):
                raise ValueError(
                    f"{txt_path}:{line_no}: evaluated box must have positive area"
                )
            rows.append(
                {
                    "frame": int(vals[0]),
                    "gt_id": int(vals[1]),
                    "left": float(vals[2]),
                    "top": float(vals[3]),
                    "width": float(vals[4]),
                    "height": float(vals[5]),
                    "score": int(vals[6]),  # 0 = ignored region, 1 = evaluated
                    "category": int(vals[7]),  # 0 = ignored, 1 = pedestrian, 2 = people
                    "truncation": int(vals[8]),
                    "occlusion": int(vals[9]),  # 0 = none, 1 = partial, 2 = heavy
                }
            )
        return rows

    def list_sequences(self):
        """Return naturally sorted sequence folder names under ``sequences/``."""
        seq_root = self.root / "sequences"
        if not seq_root.is_dir():
            raise FileNotFoundError(f"Expected VisDrone sequences folder at: {seq_root}")
        return [
            path.name
            for path in sorted(
                (entry for entry in seq_root.iterdir() if entry.is_dir()),
                key=natural_key,
            )
        ]

    def resolve(self, sequence_name=None):
        """Resolve a sequence directory, its contiguous JPG frames, and optional GT."""
        seq_root = self.root / "sequences"
        ann_root = self.root / "annotations"
        if not seq_root.is_dir():
            raise FileNotFoundError(f"Expected VisDrone sequences folder at: {seq_root}")
        seq_dirs = sorted(
            [path for path in seq_root.iterdir() if path.is_dir()],
            key=natural_key,
        )
        if not seq_dirs:
            raise FileNotFoundError(f"No sequence folders found inside: {seq_root}")

        if sequence_name:
            seq_dir = seq_root / sequence_name
            if not seq_dir.is_dir():
                raise FileNotFoundError(
                    f"Requested sequence '{sequence_name}' not found in {seq_root}"
                )
        else:
            seq_dir = seq_dirs[0]

        jpgs = list_sorted_jpgs(seq_dir)
        frame_nums = [int(path.stem) for path in jpgs if path.stem.isdigit()]
        if len(frame_nums) != len(jpgs) or frame_nums != list(range(1, len(jpgs) + 1)):
            raise ValueError(
                f"VisDrone sequence '{seq_dir.name}' must have contiguous 1-based "
                "numeric JPG filenames."
            )
        ann_path = ann_root / f"{seq_dir.name}.txt"
        return seq_dir, jpgs, (ann_path if ann_path.is_file() else None)

    def audit(self):
        """Print and return per-sequence frame counts, dimensions, and class stats."""
        seq_root = self.root / "sequences"
        if not seq_root.is_dir():
            print(f"No VisDrone sequences directory at: {seq_root}")
            return []

        inventory = []
        seq_dirs = sorted(
            (path for path in seq_root.iterdir() if path.is_dir()),
            key=natural_key,
        )
        for seq_dir in seq_dirs:
            jpgs = list_sorted_jpgs(seq_dir)
            first = read_checked(jpgs[0])
            ann_path = self.root / "annotations" / f"{seq_dir.name}.txt"
            rows = self.load_annotations(ann_path) if ann_path.is_file() else []
            entry = {
                "sequence": seq_dir.name,
                "frames": len(jpgs),
                "width": first.shape[1],
                "height": first.shape[0],
                "annotation_available": ann_path.is_file(),
                "pedestrian_rows": sum(
                    row["score"] == 1 and row["category"] == 1 for row in rows
                ),
                "people_rows": sum(
                    row["score"] == 1 and row["category"] == 2 for row in rows
                ),
                "heavy_occlusion_rows": sum(
                    row["score"] == 1
                    and row["category"] == 1
                    and row["occlusion"] == 2
                    for row in rows
                ),
            }
            inventory.append(entry)
            print(
                f"{seq_dir.name}: {entry['frames']} frames | "
                f"{entry['width']}x{entry['height']} | "
                f"ped={entry['pedestrian_rows']}, people={entry['people_rows']}, "
                f"heavy_occlusion={entry['heavy_occlusion_rows']}, "
                f"GT={entry['annotation_available']}"
            )
        return inventory


class FrameSource:
    """Open a configured VisDrone sequence, image folder, or video file stream."""

    def __init__(self, cfg):
        """Store configuration dictionary for frame source resolution."""
        self.cfg = cfg

    def open(self):
        """Return ``(frame_iterator, gt_rows_or_None, meta_dict)`` for ``cfg``."""
        cfg = self.cfg
        validate_config(cfg)
        mode = cfg["mode"]
        max_frames = cfg.get("max_frames")

        if mode == "images":
            fps = float(cfg["jpg_fps"])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"jpg_fps must be a positive finite number, got {fps}")
            jpgs = list_sorted_jpgs(cfg["source"])
            if max_frames is not None:
                jpgs = jpgs[: int(max_frames)]

            def _image_stream():
                for idx, path in enumerate(jpgs):
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f"Unreadable image file: {path}")
                    yield idx, idx + 1, idx / fps, fps, path.name, image

            meta = {
                "fps": fps,
                "fps_is_assumed": True,
                "source_desc": str(cfg["source"]),
            }
            return _image_stream(), None, meta

        if mode == "visdrone":
            fps = float(cfg["jpg_fps"])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"jpg_fps must be a positive finite number, got {fps}")
            dataset = VisDroneDataset(cfg["visdrone_root"])
            seq_dir, jpgs, ann_path = dataset.resolve(cfg.get("visdrone_sequence"))
            gt_rows = (
                dataset.load_annotations(ann_path) if ann_path is not None else None
            )
            if max_frames is not None:
                jpgs = jpgs[: int(max_frames)]
                if gt_rows is not None:
                    gt_rows = [row for row in gt_rows if row["frame"] <= len(jpgs)]

            def _visdrone_stream():
                for idx, path in enumerate(jpgs):
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f"Unreadable VisDrone frame: {path}")
                    yield idx, idx + 1, idx / fps, fps, path.name, image

            meta = {
                "fps": fps,
                "fps_is_assumed": True,
                "source_desc": str(seq_dir),
                "sequence_name": seq_dir.name,
            }
            return _visdrone_stream(), gt_rows, meta

        if mode == "video":
            src = Path(cfg["source"])
            if not src.is_file():
                raise FileNotFoundError(f"Video file not found: {src}")
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                cap.release()
                raise ValueError(f"OpenCV could not open video file: {src}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 0:
                cap.release()
                raise ValueError(f"Invalid video FPS ({fps}) in: {src}")

            def _video_stream():
                try:
                    idx = 0
                    while max_frames is None or idx < int(max_frames):
                        ok, image = cap.read()
                        if not ok:
                            if idx == 0:
                                raise ValueError(
                                    f"Video contains no readable frames: {src}"
                                )
                            break
                        yield idx, idx + 1, idx / fps, fps, f"frame_{idx + 1:06d}", image
                        idx += 1
                finally:
                    cap.release()

            meta = {
                "fps": fps,
                "fps_is_assumed": False,
                "source_desc": str(src),
            }
            return _video_stream(), None, meta

        raise ValueError(
            f"Unknown mode '{mode}'. Use 'visdrone', 'images', or 'video'."
        )
