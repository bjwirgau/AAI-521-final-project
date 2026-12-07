"""Bounded-memory preprocessing session with shared frame logs and optional caches."""

from collections import Counter
import csv
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from ..config import portable_path, sanitize_config_paths
from .preprocessing import CameraMotionPreprocessor
from .sources import FrameSource

GROUND_TRUTH_FIELDS = [
    "frame",
    "gt_id",
    "left",
    "top",
    "width",
    "height",
    "score",
    "category",
    "truncation",
    "occlusion",
]


class IngestionSession:
    """Stream frames through resizing/stabilization while writing shared metadata.

    Each yielded packet includes a mutable ``record`` dictionary. Downstream
    stages enrich ``packet["record"]`` in place, and the session flushes that
    unified JSON record to ``frames.jsonl`` when iteration advances or closes.
    """

    def __init__(self, cfg):
        """Open the configured frame source and initialize bounded accumulators."""
        self.cfg = cfg
        self.options = cfg.get("ingestion", {})
        self.stream, self.gt_rows, self.source_meta = FrameSource(cfg).open()
        self.prep = CameraMotionPreprocessor(cfg)
        self.out_dir = None
        self.metadata_file = None
        self.samples = []
        self.records = []
        self.status_counts = Counter()
        self.num_frames = 0
        self.seg_count = 0
        self.seg_raw_sum = None
        self.seg_stab_sum = None
        self.seg_valid_count = None
        self.in_first_segment = True
        self.complete = False
        self.closed = False
        self.started = time.perf_counter()
        self.manifest = {}
        self.cache_count = 0
        self.iterator = self._iterate()

    def _begin(self):
        """Create the run output directory and open ``frames.jsonl`` on first frame."""
        if self.out_dir is not None:
            return
        clip = self.source_meta.get("sequence_name") or Path(self.cfg["source"]).stem
        safe_clip = re.sub(r"[^A-Za-z0-9_.-]+", "_", clip)
        root = Path(self.cfg["output_root"])
        root.mkdir(parents=True, exist_ok=True)
        self.out_dir = Path(tempfile.mkdtemp(prefix=f"{safe_clip}_", dir=root))
        self.metadata_file = (self.out_dir / "frames.jsonl").open(
            "w", encoding="utf-8"
        )

    def _finish(self):
        """Close open handles, write ``manifest.json``, and flag incomplete runs."""
        if self.closed:
            return
        self.closed = True
        if self.metadata_file is not None:
            self.metadata_file.close()
        if hasattr(self.stream, "close"):
            self.stream.close()
        if self.out_dir is None:
            return

        ann_path = None
        if self.cfg["mode"] == "visdrone":
            ann = (
                Path(self.cfg["visdrone_root"])
                / "annotations"
                / f"{self.source_meta['sequence_name']}.txt"
            )
            ann_path = portable_path(ann) if ann.is_file() else None

        gt_file = None
        if self.options.get("export_ground_truth_csv", False) and self.gt_rows is not None:
            gt_file = "ground_truth.csv"
            with (self.out_dir / gt_file).open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=GROUND_TRUTH_FIELDS)
                writer.writeheader()
                writer.writerows(self.gt_rows)

        clip_name = (
            self.source_meta.get("sequence_name") or Path(self.cfg["source"]).stem
        )
        self.manifest = {
            "clip_name": clip_name,
            "source_mode": self.cfg["mode"],
            "source_desc": portable_path(self.source_meta["source_desc"]),
            "fps": self.source_meta["fps"],
            "fps_is_assumed": self.source_meta["fps_is_assumed"],
            "raw_size": list(reversed(self.prep.raw_shape))
            if self.prep.raw_shape
            else None,
            "proc_size": list(reversed(self.prep.proc_shape))
            if self.prep.proc_shape
            else None,
            "num_frames": self.num_frames,
            "complete": self.complete,
            "alignment_summary": dict(self.status_counts),
            "stabilize_enabled": self.cfg["stabilize"],
            "frame_metadata_file": "frames.jsonl",
            "source_annotation_file": ann_path,
            "ground_truth_file": gt_file,
            "target_categories": self.cfg["target_categories"],
            "cache_policy": self.options.get("cache_frames", "none"),
            "cached_frames": self.cache_count,
            "diagnostic_frames": [
                sample["record"]["source_frame_num"] for sample in self.samples
            ],
            "temporal_average_frames": self.seg_count,
            "elapsed_s": time.perf_counter() - self.started,
            "config": sanitize_config_paths(self.cfg),
        }
        (self.out_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2),
            encoding="utf-8",
        )
        if not self.complete:
            (self.out_dir / "INCOMPLETE.txt").write_text(
                "Ingestion ended before source exhaustion; partial outputs only.",
                encoding="utf-8",
            )

    def _iterate(self):
        """Yield preprocessed frame packets while updating diagnostics and caches."""
        requested = set(self.options.get("diagnostic_indices", [0, 45, 180, 320]))
        max_samples = self.options.get("max_diagnostic_samples", 4)
        cache_policy = self.options.get("cache_frames", "none")
        avg_limit = self.options.get("temporal_average_frames", 50)

        try:
            for idx, frame_num, timestamp, fps, name, raw in self.stream:
                processed = self.prep.process(raw)
                self._begin()
                status = processed["alignment_status"]
                self.status_counts[status] += 1

                record = {
                    key: processed[key].tolist()
                    for key in (
                        "raw_to_proc",
                        "proc_to_raw",
                        "resized_to_raw",
                        "prev_to_curr",
                    )
                }
                record.update(
                    frame_idx=int(idx),
                    source_frame_num=int(frame_num),
                    time_s=float(timestamp),
                    source_name=name,
                    alignment_status=status,
                    valid_fraction=float(processed["valid_fraction"]),
                    inlier_ratio=float(processed["inlier_ratio"]),
                    cache_file=None,
                )

                if idx > 0 and status in ("cut_reset", "keyframe_reset"):
                    self.in_first_segment = False
                if self.in_first_segment and self.seg_count < avg_limit:
                    valid = (processed["valid_mask"] > 0).astype(np.float64)
                    if self.seg_raw_sum is None:
                        self.seg_raw_sum = np.zeros_like(
                            processed["resized"], dtype=np.float64
                        )
                        self.seg_stab_sum = np.zeros_like(
                            processed["stabilized"], dtype=np.float64
                        )
                        self.seg_valid_count = np.zeros(valid.shape, dtype=np.float64)
                    self.seg_raw_sum += processed["resized"]
                    self.seg_stab_sum += (
                        processed["stabilized"].astype(np.float64) * valid[:, :, None]
                    )
                    self.seg_valid_count += valid
                    self.seg_count += 1

                sampled = (idx == 0 or idx in requested) and len(
                    self.samples
                ) < max_samples
                if sampled:
                    self.samples.append(
                        {
                            "record": dict(record),
                            "raw": raw.copy(),
                            "resized": processed["resized"].copy(),
                            "stabilized": processed["stabilized"].copy(),
                            "valid_mask": processed["valid_mask"].copy(),
                        }
                    )

                if cache_policy == "all" or (cache_policy == "sampled" and sampled):
                    cache_dir = self.out_dir / "frame_cache"
                    cache_dir.mkdir(exist_ok=True)
                    rel_path = f"frame_cache/{frame_num:06d}.npz"
                    # Original raw frames already exist at the source; cache processed only.
                    np.savez_compressed(
                        self.out_dir / rel_path,
                        resized=processed["resized"],
                        stabilized=processed["stabilized"],
                        valid_mask=processed["valid_mask"],
                    )
                    record["cache_file"] = rel_path
                    self.cache_count += 1

                self.records.append(
                    {
                        key: record[key]
                        for key in (
                            "frame_idx",
                            "source_frame_num",
                            "time_s",
                            "alignment_status",
                            "valid_fraction",
                            "inlier_ratio",
                        )
                    }
                )
                self.num_frames += 1
                try:
                    yield {
                        "frame_idx": idx,
                        "source_frame_num": frame_num,
                        "time_s": timestamp,
                        "fps": fps,
                        "source_name": name,
                        "raw": raw,
                        "processed": processed,
                        "record": record,
                    }
                finally:
                    self.metadata_file.write(json.dumps(record) + "\n")
            self.complete = True
        finally:
            self._finish()

    def __enter__(self):
        """Enter context manager and return the active session."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Ensure iterator and files close cleanly on context exit."""
        self.close()

    def __iter__(self):
        """Return the session iterator."""
        return self

    def __next__(self):
        """Advance to the next preprocessed frame packet."""
        return next(self.iterator)

    def close(self):
        """Close the underlying generator and finalize the session manifest."""
        self.iterator.close()
        self._finish()

    def temporal_means(self):
        """Return ``(raw_mean, stabilized_mean)`` uint8 averages for the first segment.

        Stabilized means are weighted per pixel by valid-mask counts so warped
        black border pixels do not darken the average image.
        """
        if not self.seg_count:
            return None, None
        raw_mean = np.clip(self.seg_raw_sum / self.seg_count, 0, 255).astype(np.uint8)
        stab_mean = np.divide(
            self.seg_stab_sum,
            self.seg_valid_count[:, :, None],
            out=np.zeros_like(self.seg_stab_sum),
            where=self.seg_valid_count[:, :, None] > 0,
        )
        return raw_mean, np.clip(stab_mean, 0, 255).astype(np.uint8)
