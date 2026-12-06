"""Track CSV/VisDrone TXT exports, original-view overlays, and video checks."""

from contextlib import ExitStack
import csv
from pathlib import Path
import re

import cv2

from ..geometry import clip_box, transform_box

TRACK_FIELDS = [
    "frame_idx",
    "source_frame_num",
    "time_s",
    "track_id",
    "label",
    "category",
    "state",
    "has_observation",
    "x",
    "y",
    "width",
    "height",
    "raw_x",
    "raw_y",
    "raw_width",
    "raw_height",
    "score",
    "alignment_status",
    "foreground_coverage",
    "blob_iou",
    "motion_support",
]
STATE_COLORS = {
    "observed": (40, 210, 40),
    "predicted": (0, 155, 255),
    "tentative": (180, 180, 180),
}


class TrackingExporter:
    """Write tracks CSV, VisDrone 10-column TXT, and annotated MP4 video."""

    def __init__(self, output_dir, clip_name, *, export_predicted, preview_every):
        """Configure export paths, prediction export toggle, and preview cadence."""
        self.output_dir = Path(output_dir)
        self.video_path = self.output_dir / "annotated.mp4"
        self.clip_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", clip_name)
        self.export_predicted = export_predicted
        self.preview_every = preview_every
        self.previews = []
        self.track_rows = 0
        self._writer = None
        self._files = None
        self._csv = None
        self._txt = None

    def __enter__(self):
        """Open CSV and VisDrone TXT output streams under an ``ExitStack``."""
        with ExitStack() as files:
            csv_file = files.enter_context(
                (self.output_dir / "tracks.csv").open(
                    "w", newline="", encoding="utf-8"
                )
            )
            txt_file = files.enter_context(
                (self.output_dir / f"{self.clip_name}.txt").open(
                    "w", newline="", encoding="utf-8"
                )
            )
            self._csv = csv.DictWriter(csv_file, fieldnames=TRACK_FIELDS)
            self._csv.writeheader()
            self._txt = csv.writer(txt_file)
            self._files = files.pop_all()
        return self

    def __exit__(self, exc_type, exc, traceback):
        """Flush and release all open file handles and the MP4 writer."""
        self._files.close()

    def _write_track(self, track, packet, annotated):
        """Serialize one track row and draw its raw-coordinate overlay box."""
        processed = packet["processed"]
        observed = track.missed == 0
        if observed and track.raw_observation is not None:
            original_box = clip_box(track.raw_observation, annotated.shape)
        else:
            original_box = transform_box(
                track.box, processed["proc_to_raw"], annotated.shape
            )
        raw_x, raw_y, raw_w, raw_h = original_box
        proc_x, proc_y, proc_w, proc_h = track.box
        motion = track.motion if observed else {}
        foreground = motion.get("foreground_coverage")
        overlap = motion.get("blob_iou")

        self._csv.writerow(
            {
                "frame_idx": packet["frame_idx"],
                "source_frame_num": packet["source_frame_num"],
                "time_s": packet["time_s"],
                "track_id": track.id,
                "label": track.label,
                "category": track.category,
                "state": track.state,
                "has_observation": observed,
                "x": proc_x,
                "y": proc_y,
                "width": proc_w,
                "height": proc_h,
                "raw_x": raw_x,
                "raw_y": raw_y,
                "raw_width": raw_w,
                "raw_height": raw_h,
                "score": track.last_score if observed else "",
                "alignment_status": processed["alignment_status"],
                "foreground_coverage": foreground if foreground is not None else "",
                "blob_iou": overlap if overlap is not None else "",
                "motion_support": motion.get("motion_support", ""),
            }
        )
        self.track_rows += 1

        if raw_w > 0 and raw_h > 0:
            if track.confirmed and (observed or self.export_predicted):
                # Predicted TXT rows use a fixed placeholder rather than a model score.
                score = track.last_score if observed else 1.0
                self._txt.writerow(
                    [
                        packet["source_frame_num"],
                        track.id,
                        raw_x,
                        raw_y,
                        raw_w,
                        raw_h,
                        score,
                        track.category,
                        -1,
                        -1,
                    ]
                )
            color = STATE_COLORS[track.state]
            cv2.rectangle(
                annotated,
                (round(raw_x), round(raw_y)),
                (round(raw_x + raw_w), round(raw_y + raw_h)),
                color,
                2,
            )
            cv2.putText(
                annotated,
                f"ID {track.id} {track.state}",
                (max(0, round(raw_x)), max(14, round(raw_y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        if track.state == "observed":
            return track.id, original_box
        return None

    def write_frame(self, packet, tracks, detection_count):
        """Export one frame and return its observed tracks in source coordinates."""
        raw = packet["raw"]
        height, width = raw.shape[:2]
        if self._writer is None:
            # Pad odd frame dimensions to even pixel counts for MP4/H.264 encoders.
            self._writer = cv2.VideoWriter(
                str(self.video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                packet["fps"],
                (width + width % 2, height + height % 2),
            )
            self._files.callback(self._writer.release)
            if not self._writer.isOpened():
                raise RuntimeError(
                    "MP4 encoder unavailable; no valid output video was created"
                )

        annotated = raw.copy()
        observed = []
        for track in tracks:
            entry = self._write_track(track, packet, annotated)
            if entry is not None:
                observed.append(entry)

        frame_num = packet["source_frame_num"]
        status = packet["processed"]["alignment_status"]
        cv2.putText(
            annotated,
            f"Frame {frame_num} | detections {detection_count} | {status}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            1,
        )
        padded = cv2.copyMakeBorder(
            annotated, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT
        )
        self._writer.write(padded)
        if packet["frame_idx"] % self.preview_every == 0 and len(self.previews) < 3:
            self.previews.append((frame_num, annotated.copy()))
        return observed

    def verify_video(self, expected_frames):
        """Reopen the exported MP4 and confirm its decoded frame count matches."""
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            if not cap.isOpened():
                raise RuntimeError("Exported video could not be reopened")
            decoded = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                decoded += 1
            if decoded != expected_frames:
                raise RuntimeError(
                    f"Export video contains {decoded}, expected {expected_frames} frames"
                )
            return decoded
        finally:
            cap.release()
