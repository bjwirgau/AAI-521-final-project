"""Render per-frame person counts from a saved tracking run."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def render_person_detections(run_dir, *, show=True, save=True):
    """Plot accepted person detections for every frame in the run log."""
    run_dir = Path(run_dir)
    frames = []
    counts = []
    with (run_dir / "frames.jsonl").open(encoding="utf-8") as frame_log:
        for line in frame_log:
            record = json.loads(line)
            frames.append(record["source_frame_num"])
            counts.append(len(record["detections"]))

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames, counts, marker=".", markersize=3, linewidth=1.2)
    ax.set(
        title="People detected per frame",
        xlabel="Source frame",
        ylabel="Person detections",
    )
    ax.set_ylim(bottom=-0.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    if save:
        fig.savefig(run_dir / "person_detections_per_frame.png", dpi=100)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
