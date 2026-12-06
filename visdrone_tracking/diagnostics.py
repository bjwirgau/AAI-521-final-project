"""Bounded ingestion and blob inspection, diagnostic plotting, and checks."""

from collections import Counter
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .detection_counts import render_person_detections as render_person_detections
from .geometry import box_iou, transform_box


class IngestionDiagnostics:
    """Verify coordinate consistency and visualize a completed ingestion session."""

    def __init__(self, session):
        """Bind diagnostics to an ``IngestionSession`` instance."""
        self.session = session

    def verify(self, *, verbose=True):
        """Check completion, binary validity masks, JSONL line count, and inverse error."""
        session = self.session
        if not session.complete:
            raise AssertionError("Ingestion did not finish")
        if session.num_frames < 1:
            raise AssertionError("Empty source")
        if session.num_frames != len(session.records):
            raise AssertionError("Frame count mismatch")

        max_error = 0.0
        for sample in session.samples:
            rec = sample["record"]
            fwd = np.array(rec["raw_to_proc"], dtype=np.float64)
            inv = np.array(rec["proc_to_raw"], dtype=np.float64)
            img_h, img_w = sample["raw"].shape[:2]
            points = np.array(
                [[0.0, 0.0, 1.0], [img_w / 2.0, img_h / 2.0, 1.0], [img_w, img_h, 1.0]]
            )
            mapped = (inv @ (fwd @ points.T)).T
            mapped = mapped[:, :2] / mapped[:, 2:]
            max_error = max(max_error, float(np.abs(mapped - points[:, :2]).max()))
            if not np.isin(sample["valid_mask"], [0, 255]).all():
                raise AssertionError("Validity mask must be binary")

        if max_error >= 1e-6:
            raise AssertionError(f"Point inverse error: {max_error}")
        with (session.out_dir / "frames.jsonl").open(encoding="utf-8") as fh:
            lines = sum(1 for _ in fh)
        if lines != session.num_frames:
            raise AssertionError("Metadata log frame count mismatch")

        if verbose:
            print(
                "PASS: Ingestion count, mask and sampled point inverse checks "
                f"(max error={max_error:.2e}px)"
            )
        return {
            "frames": session.num_frames,
            "max_sampled_point_inverse_error": max_error,
            "metadata_rows": lines,
        }

    def render(self, show=True, save=True, *, verbose=True):
        """Plot stabilization, validity, GT overlays, and per-frame alignment quality."""
        session = self.session
        if not session.samples:
            if verbose:
                print("No ingestion samples available; process at least one frame first.")
            return None

        sample = min(session.samples, key=lambda item: item["record"]["valid_fraction"])
        rec = sample["record"]
        mean_raw, mean_stab = session.temporal_means()
        fig, axes = plt.subplots(3, 3, figsize=(17, 13))

        def _plot_rgb(ax, image, title):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis("off")

        _plot_rgb(
            axes[0, 0],
            sample["resized"],
            f"Frame {rec['source_frame_num']}: unwarped resized",
        )
        _plot_rgb(
            axes[0, 1],
            sample["stabilized"],
            f"Stabilized: {rec['alignment_status']}, inliers={rec['inlier_ratio']:.0%}",
        )
        axes[0, 2].imshow(sample["valid_mask"], cmap="gray", vmin=0, vmax=255)
        axes[0, 2].set_title(f"Validity mask: {rec['valid_fraction']:.1%} valid")
        axes[0, 2].axis("off")

        _plot_rgb(
            axes[1, 0],
            mean_raw,
            f"Temporal mean, unwarped ({session.seg_count} frames)",
        )
        _plot_rgb(axes[1, 1], mean_stab, "Temporal mean, aligned (valid pixels only)")
        axes[1, 2].imshow(session.seg_valid_count, cmap="viridis")
        axes[1, 2].set_title("Valid observations per mean pixel")
        axes[1, 2].axis("off")

        raw = sample["raw"].copy()
        stab = sample["stabilized"].copy()
        box_count = 0
        raw_to_proc = np.asarray(rec["raw_to_proc"], dtype=np.float64)
        for row in session.gt_rows or []:
            if (
                row["frame"] != rec["source_frame_num"]
                or row["score"] != 1
                or row["category"] not in session.cfg["target_categories"]
            ):
                continue
            gt_box = (row["left"], row["top"], row["width"], row["height"])
            for canvas, box in (
                (raw, gt_box),
                (stab, transform_box(gt_box, raw_to_proc, stab.shape)),
            ):
                x, y, width, height = map(round, box)
                cv2.rectangle(canvas, (x, y), (x + width, y + height), (0, 255, 0), 1)
            box_count += 1

        suffix = (
            f"GT boxes: {box_count}" if session.gt_rows is not None else "GT unavailable"
        )
        _plot_rgb(axes[2, 0], raw, f"Original coordinates — {suffix}")
        _plot_rgb(axes[2, 1], stab, "Forward-mapped GT overlay (diagnostic only)")

        records = session.records
        frames = [row["source_frame_num"] for row in records]
        axes[2, 2].plot(
            frames, [row["valid_fraction"] for row in records], label="valid fraction"
        )
        axes[2, 2].plot(
            frames,
            [row["inlier_ratio"] for row in records],
            label="inlier ratio",
            alpha=0.7,
        )
        for row in records:
            if row["alignment_status"] in ("cut_reset", "keyframe_reset"):
                axes[2, 2].axvline(row["source_frame_num"], color="red", alpha=0.15)
        axes[2, 2].set_ylim(-0.05, 1.05)
        axes[2, 2].set_title("Alignment quality; red = reference/cut reset")
        axes[2, 2].set_xlabel("Source frame")
        axes[2, 2].legend(fontsize=8)
        fig.tight_layout()

        if (
            save
            and session.out_dir is not None
            and session.options.get("save_diagnostic_figure", True)
        ):
            fig.savefig(session.out_dir / "ingestion_diagnostics.png", dpi=100)
        if show:
            plt.show()
        else:
            plt.close(fig)

        if verbose:
            print(
                f"Ingestion: {session.num_frames} frames | {dict(session.status_counts)} | "
                f"{len(session.samples)} diagnostic samples retained | "
                f"{session.cache_count} frame cache files"
            )
        return fig


class BlobDiagnostics:
    """Streaming foreground diagnostics and visible-GT proposal coverage recall.

    Maintains bounded frame samples and scalar per-frame statistics without
    writing redundant per-frame mask files. Ground truth is strictly diagnostic
    and is never passed to ``BlobDetector`` or ``PersonIdentifier``.
    """

    def __init__(self, cfg, has_ground_truth=False):
        """Initialize bounded sample storage and recall accumulators."""
        self.cfg = cfg
        self.has_gt = has_ground_truth
        self.samples = []
        self.rows = []
        self.total_candidates = 0
        self.warmup_frames = 0
        self.reset_counts = Counter()
        self.visible_all = 0
        self.visible_post = 0
        self.matched_all = 0
        self.matched_post = 0
        self.warmup_targets = 0
        self.motion_counts = Counter()

    def observe(
        self,
        rec,
        frame,
        valid,
        raw_fg,
        clean_mask,
        candidates,
        in_warmup,
        gt_rows=None,
    ):
        """Record per-frame foreground statistics and optional proposal recall."""
        idx = rec["frame_idx"]
        status = rec["alignment_status"]
        if status in ("cut_reset", "keyframe_reset"):
            self.reset_counts[status] += 1
        self.warmup_frames += int(in_warmup)
        self.total_candidates += len(candidates)

        valid_pixels = int(np.count_nonzero(valid))
        fg_fraction = (
            float(np.count_nonzero((clean_mask > 0) & (valid > 0)) / valid_pixels)
            if valid_pixels
            else 0.0
        )

        matched = 0
        visible = 0
        if self.has_gt:
            iou_threshold = self.cfg.get("candidate_iou", 0.3)
            raw_to_proc = np.asarray(rec["raw_to_proc"], dtype=np.float64)
            for row in gt_rows or []:
                if row["score"] != 1 or row["category"] != 1 or row["occlusion"] >= 2:
                    continue
                box = transform_box(
                    (row["left"], row["top"], row["width"], row["height"]),
                    raw_to_proc,
                )
                visible += 1
                # Proposal coverage recall allows multiple GT boxes on a merged blob.
                if any(box_iou(box, cand) >= iou_threshold for cand in candidates):
                    matched += 1
            self.visible_all += visible
            self.matched_all += matched
            if in_warmup:
                self.warmup_targets += visible
            else:
                self.visible_post += visible
                self.matched_post += matched

        row = {
            "frame_idx": idx,
            "source_frame_num": rec["source_frame_num"],
            "in_warmup": bool(in_warmup),
            "alignment_status": status,
            "candidate_count": len(candidates),
            "foreground_fraction": fg_fraction,
            "visible_gt": visible if self.has_gt else None,
            "matched_visible_gt": matched if self.has_gt else None,
        }
        self.rows.append(row)

        max_samples = self.cfg.get("max_diagnostic_samples", 4)
        sample_indices = self.cfg.get("diagnostic_indices", [0, 45, 180, 320])
        if (idx == 0 or idx in sample_indices) and len(self.samples) < max_samples:
            self.samples.append(
                {
                    "frame": frame.copy(),
                    "raw_foreground": raw_fg.copy(),
                    "clean_mask": clean_mask.copy(),
                    "boxes": [list(box) for box in candidates],
                    "statistics": dict(row),
                }
            )
        return row

    def record_motion(self, detections):
        """Accumulate motion-support category counts from enriched person detections."""
        self.motion_counts.update(
            det["motion"]["motion_support"] for det in detections
        )

    def summary(self):
        """Return a JSON-serializable summary of blob counts and proposal recall."""
        num_frames = len(self.rows)
        return {
            "frames": num_frames,
            "candidate_count": self.total_candidates,
            "average_candidates_per_frame": (
                self.total_candidates / num_frames if num_frames else None
            ),
            "warmup_frames": self.warmup_frames,
            "reference_resets": dict(self.reset_counts),
            "candidate_iou_threshold": self.cfg.get("candidate_iou", 0.3),
            "visible_gt_all_frames": self.visible_all if self.has_gt else None,
            "matched_visible_gt_all_frames": self.matched_all if self.has_gt else None,
            "visible_gt_post_warmup": self.visible_post if self.has_gt else None,
            "matched_visible_gt_post_warmup": self.matched_post if self.has_gt else None,
            "visible_gt_excluded_by_warmup": (
                self.warmup_targets if self.has_gt else None
            ),
            "visible_candidate_recall_all_frames": (
                self.matched_all / self.visible_all
                if self.has_gt and self.visible_all
                else None
            ),
            "visible_candidate_recall_post_warmup": (
                self.matched_post / self.visible_post
                if self.has_gt and self.visible_post
                else None
            ),
            "detection_motion_support_counts": dict(self.motion_counts),
            "retained_image_samples": len(self.samples),
        }

    def render(self, out_dir=None, show=True, save=True, *, verbose=True):
        """Render sampled frame/mask triplets and frame-by-frame blob trends."""
        if not self.samples:
            if verbose:
                print("No blob samples: run the pipeline first.")
            return None

        samples = self.samples
        fig, axes = plt.subplots(
            len(samples) + 1,
            3,
            figsize=(15, 3.4 * (len(samples) + 1)),
            squeeze=False,
        )
        for row_idx, sample in enumerate(samples):
            stats = sample["statistics"]
            vis = sample["frame"].copy()
            for x, y, width, height in sample["boxes"]:
                cv2.rectangle(vis, (x, y), (x + width, y + height), (0, 255, 255), 2)
            warmup_tag = " (warmup)" if stats["in_warmup"] else ""
            axes[row_idx, 0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            axes[row_idx, 0].set_title(
                f"Frame {stats['source_frame_num']}: "
                f"{len(sample['boxes'])} blobs{warmup_tag}"
            )
            axes[row_idx, 1].imshow(
                sample["raw_foreground"], cmap="gray", vmin=0, vmax=255
            )
            axes[row_idx, 1].set_title("Raw background subtraction: 127=shadow")
            axes[row_idx, 2].imshow(sample["clean_mask"], cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 2].set_title(
                f"Clean valid mask: {stats['foreground_fraction']:.1%} foreground"
            )
            for ax in axes[row_idx]:
                ax.axis("off")

        frames = [row["source_frame_num"] for row in self.rows]
        axes[-1, 0].plot(frames, [row["candidate_count"] for row in self.rows])
        axes[-1, 0].set_title("Blob candidates per frame")
        axes[-1, 1].plot(frames, [row["foreground_fraction"] for row in self.rows])
        axes[-1, 1].set_title("Foreground / valid image area")
        for row in self.rows:
            if row["alignment_status"] in ("cut_reset", "keyframe_reset"):
                for ax in axes[-1, :2]:
                    ax.axvline(row["source_frame_num"], color="red", alpha=0.25)

        report = self.summary()
        lines = [
            f"Frames: {report['frames']}",
            f"Candidates: {report['candidate_count']}",
            f"Warmup frames: {report['warmup_frames']}",
            f"Reference resets: {sum(report['reference_resets'].values())}",
        ]
        for label_text, key in (
            ("All-frame visible proposal recall", "visible_candidate_recall_all_frames"),
            (
                "Post-warmup visible proposal recall",
                "visible_candidate_recall_post_warmup",
            ),
        ):
            val = report[key]
            lines.append(f"{label_text}: {f'{val:.1%}' if val is not None else 'N/A'}")
        axes[-1, 2].text(0, 1, "\n".join(lines), va="top", fontsize=10)
        axes[-1, 2].axis("off")
        for ax in axes[-1, :2]:
            ax.set_xlabel("Source frame")
        fig.tight_layout()

        if (
            save
            and out_dir is not None
            and self.cfg.get("save_diagnostic_figure", True)
        ):
            fig.savefig(Path(out_dir) / "blob_diagnostics.png", dpi=100)
        if show:
            plt.show()
        else:
            plt.close(fig)
        if verbose:
            print("Blob summary:", json.dumps(report, indent=2))
        return fig
