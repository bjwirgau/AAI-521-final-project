"""VisDrone annotations and streaming image/video sources."""

from pathlib import Path
import re

import cv2
import numpy as np

from ..config import validate_config


def natural_key(path_or_name):
    name = path_or_name.name if isinstance(path_or_name, Path) else str(path_or_name)
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def list_sorted_jpgs(folder):
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {folder}")
    jpgs = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")],
        key=natural_key,
    )
    if not jpgs:
        raise FileNotFoundError(f"No .jpg/.jpeg images found in: {folder}")
    return jpgs


def read_checked(path,flags=cv2.IMREAD_COLOR):
    im=cv2.imread(str(path),flags)
    if im is None: raise ValueError(f"Unreadable image: {path}")
    return im

def write_checked(path,im):
    if not cv2.imwrite(str(path),im): raise OSError(f"Image write failed: {path}")


class VisDroneDataset:
    """Resolve sequences, parse labels, and audit the extracted archive."""

    def __init__(self, root):
        self.root = Path(root)

    @staticmethod
    def load_annotations(txt_path):
        """Parse a 10-column VisDrone-MOT annotation file with strict validation."""
        txt_path = Path(txt_path)
        if not txt_path.is_file():
            raise FileNotFoundError(f"VisDrone annotation file not found: {txt_path}")
        rows = []
        for line_no, raw_line in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = [v.strip() for v in line.rstrip(",").split(",")]
            if len(parts) != 10:
                raise ValueError(f"{txt_path}:{line_no}: expected 10 columns, got {len(parts)}")
            vals = [float(v) for v in parts]
            if not all(np.isfinite(vals)):
                raise ValueError(f"{txt_path}:{line_no}: contains NaN or infinite values")
            for col_idx in (0, 1, 6, 7, 8, 9):
                if vals[col_idx] != int(vals[col_idx]):
                    raise ValueError(f"{txt_path}:{line_no}: column {col_idx} must be an integer")
            if vals[0] < 1 or vals[4] < 0 or vals[5] < 0:
                raise ValueError(f"{txt_path}:{line_no}: invalid frame or box dimensions")
            if vals[6] not in (0,1) or not 0 <= vals[7] <= 11:
                raise ValueError(f"{txt_path}:{line_no}: invalid score/category")
            if vals[6] == 1 and (vals[4] <= 0 or vals[5] <= 0):
                raise ValueError(f"{txt_path}:{line_no}: evaluated box must have positive area")
            rows.append({
                "frame": int(vals[0]),
                "gt_id": int(vals[1]),
                "left": float(vals[2]),
                "top": float(vals[3]),
                "width": float(vals[4]),
                "height": float(vals[5]),
                "score": int(vals[6]),        # 0 = ignored region, 1 = evaluated
                "category": int(vals[7]),     # 0 = ignored, 1 = pedestrian, 2 = people, ...
                "truncation": int(vals[8]),
                "occlusion": int(vals[9]),    # 0 = none, 1 = partial, 2 = heavy
            })
        return rows

    def resolve(self, sequence_name=None):
        root = self.root
        seq_root = root / "sequences"
        ann_root = root / "annotations"
        if not seq_root.is_dir():
            raise FileNotFoundError(f"Expected VisDrone sequences folder at: {seq_root}")
        seq_dirs = sorted([p for p in seq_root.iterdir() if p.is_dir()], key=natural_key)
        if not seq_dirs:
            raise FileNotFoundError(f"No sequence folders found inside: {seq_root}")
        if sequence_name:
            seq_dir = seq_root / sequence_name
            if not seq_dir.is_dir():
                raise FileNotFoundError(f"Requested sequence '{sequence_name}' not found in {seq_root}")
        else:
            seq_dir = seq_dirs[0]

        jpgs = list_sorted_jpgs(seq_dir)
        frame_nums = [int(p.stem) for p in jpgs if p.stem.isdigit()]
        if len(frame_nums) != len(jpgs) or frame_nums != list(range(1, len(jpgs) + 1)):
            raise ValueError(
                f"VisDrone sequence '{seq_dir.name}' must have contiguous 1-based numeric JPG filenames."
            )
        ann_path = ann_root / f"{seq_dir.name}.txt"
        return seq_dir, jpgs, (ann_path if ann_path.is_file() else None)

    def audit(self):
        """Sequence inventory, dimensions, class counts and heavy occlusion."""
        root = self.root
        seq_root = root / "sequences"
        if not seq_root.is_dir():
            print(f"No VisDrone sequences directory at: {seq_root}")
            return []
        inventory=[]
        for sd in sorted((p for p in seq_root.iterdir() if p.is_dir()),key=natural_key):
            jpgs=list_sorted_jpgs(sd); first=read_checked(jpgs[0])
            ann=root/"annotations"/(sd.name+".txt")
            rows=self.load_annotations(ann) if ann.is_file() else []
            row={"sequence":sd.name,"frames":len(jpgs),"width":first.shape[1],"height":first.shape[0],
                 "annotation_available":ann.is_file(),
                 "pedestrian_rows":sum(r["score"]==1 and r["category"]==1 for r in rows),
                 "people_rows":sum(r["score"]==1 and r["category"]==2 for r in rows),
                 "heavy_occlusion_rows":sum(r["score"]==1 and r["category"]==1 and r["occlusion"]==2 for r in rows)}
            inventory.append(row)
            print(f"{sd.name}: {row['frames']} frames | {row['width']}x{row['height']} | "
                  f"ped={row['pedestrian_rows']}, people={row['people_rows']}, heavy_occlusion={row['heavy_occlusion_rows']}, GT={row['annotation_available']}")
        return inventory



class FrameSource:
    """Open a configured VisDrone, image, or video stream."""

    def __init__(self, cfg):
        self.cfg = cfg

    def open(self):
        """Return (frame_iterator, gt_rows_or_None, meta_dict) for the configured source mode."""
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

            def _gen():
                for idx, p in enumerate(jpgs):
                    im = cv2.imread(str(p))
                    if im is None:
                        raise ValueError(f"Unreadable image file: {p}")
                    yield idx, idx + 1, idx / fps, fps, p.name, im

            return _gen(), None, {"fps": fps, "fps_is_assumed": True, "source_desc": str(cfg["source"])}

        if mode == "visdrone":
            fps = float(cfg["jpg_fps"])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"jpg_fps must be a positive finite number, got {fps}")
            dataset = VisDroneDataset(cfg["visdrone_root"])
            seq_dir, jpgs, ann_path = dataset.resolve(cfg.get("visdrone_sequence"))
            gt_rows = dataset.load_annotations(ann_path) if ann_path is not None else None
            if max_frames is not None:
                jpgs = jpgs[: int(max_frames)]
                if gt_rows is not None:
                    gt_rows = [r for r in gt_rows if r["frame"] <= len(jpgs)]

            def _gen():
                for idx, p in enumerate(jpgs):
                    im = cv2.imread(str(p))
                    if im is None:
                        raise ValueError(f"Unreadable VisDrone frame: {p}")
                    yield idx, idx + 1, idx / fps, fps, p.name, im

            return _gen(), gt_rows, {
                "fps": fps,
                "fps_is_assumed": True,
                "source_desc": str(seq_dir),
                "sequence_name": seq_dir.name,
            }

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

            def _gen():
                try:
                    idx = 0
                    while max_frames is None or idx < int(max_frames):
                        ok, im = cap.read()
                        if not ok:
                            if idx == 0:
                                raise ValueError(f"Video contains no readable frames: {src}")
                            break
                        yield idx, idx + 1, idx / fps, fps, f"frame_{idx + 1:06d}", im
                        idx += 1
                finally:
                    cap.release()

            return _gen(), None, {"fps": fps, "fps_is_assumed": False, "source_desc": str(src)}

        raise ValueError(f"Unknown mode '{mode}'. Use 'visdrone', 'images', or 'video'.")
