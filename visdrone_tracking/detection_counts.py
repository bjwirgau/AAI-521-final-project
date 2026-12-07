"""Measure clip and frame-level person counts and plot the saved time series."""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


class CrowdCounts:
    """Count confirmed observed IDs once per clip and score labeled frame counts."""

    def __init__(self, *, has_ground_truth):
        self.has_ground_truth = has_ground_truth
        self.track_ids = set()
        self.gt_ids = set()
        self.frames = 0
        self.absolute_error = 0
        self.squared_error = 0

    def observe(self, detection_count, observed_tracks, gt_rows):
        """Accumulate counts and return the frame's reference count, if labeled."""
        self.track_ids.update(track_id for track_id, _ in observed_tracks)
        if not self.has_ground_truth:
            return None
        frame_ids = {
            row["gt_id"] for row in gt_rows if row["score"] == 1 and row["category"] == 1
        }
        self.gt_ids.update(frame_ids) # Keep track of all unique ground-truth pedestrian IDs seen so far.
        self.frames += 1 # Increment the count of frames with ground-truth annotations.
        error = detection_count - len(frame_ids) # Compute the difference between detected and ground-truth counts for this frame.

        # Accumulate absolute and squared errors for later computation of per-frame metrics.
        self.absolute_error += abs(error)
        self.squared_error += error * error
        return len(frame_ids)

    def summary(self):
        predicted = len(self.track_ids) # Total number of unique confirmed track IDs observed.
        truth = len(self.gt_ids) if self.has_ground_truth else None # Total number of unique ground-truth pedestrian IDs.
        error = predicted - truth if truth is not None else None # Signed error between predicted and ground-truth counts.

        # Compute per-frame metrics such as mean absolute error (MAE) and root mean squared error (RMSE) for later reporting.
        mae = self.absolute_error / self.frames if self.frames else None
        rmse = math.sqrt(self.squared_error / self.frames) if self.frames else None
        return {
            "unique_confirmed_track_ids": predicted,
            "unique_gt_pedestrian_ids": truth,
            "unique_count_signed_error": error,
            "unique_count_absolute_error": abs(error) if error is not None else None,
            "frames_with_ground_truth": self.frames,
            "per_frame_detection_count_mae": mae,
            "per_frame_detection_count_rmse": rmse,
        }


def render_person_detections(run_dir, *, show=True, save=True):
    """Plot accepted detections and available ground-truth counts."""
    run_dir = Path(run_dir)
    frames = []
    counts = []
    ground_truth = []
    with (run_dir / "frames.jsonl").open(encoding="utf-8") as frame_log:

        # Read each frame's record from the JSONL file and extract relevant information for plotting.
        for line in frame_log:
            record = json.loads(line)
            frames.append(record["source_frame_num"])
            counts.append(len(record["detections"]))
            ground_truth.append(record.get("gt_pedestrian_count"))

    # Plot the number of detected people and ground-truth counts per frame for visual inspection.
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames, counts, marker=".", markersize=3, linewidth=1.2, label="Detections")
    if any(count is not None for count in ground_truth):
        ax.plot(frames, ground_truth, linewidth=1.2, label="Ground-truth pedestrians")
        ax.legend()
    ax.set(
        title="People detected per frame",
        xlabel="Source frame",
        ylabel="People per frame",
    )
    ax.set_ylim(bottom=-0.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    if save:
        fig.savefig(run_dir / "person_detections_per_frame.png", dpi=100) # Save the plot to a PNG file in the run directory.

    # Show the plot interactively if requested, otherwise close the figure to free resources.
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
