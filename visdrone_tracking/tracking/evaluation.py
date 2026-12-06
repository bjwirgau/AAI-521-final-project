"""One-to-one detection scoring and diagnostic ID-switch metrics."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_iou, prediction_coverage


def matched_pairs(preds, gts, threshold=0.5):
    """Find a one-to-one Hungarian assignment maximizing match count, then IoU."""
    if not preds or not gts:
        return []
    ious = np.array([[box_iou(pred, gt) for gt in gts] for pred in preds])
    # A bonus > max possible IoU sum guarantees maximum match cardinality first.
    bonus = min(len(preds), len(gts)) + 1.0
    cost = np.where(ious >= threshold, -bonus - ious, 0.0)
    row_indices, col_indices = linear_sum_assignment(cost)
    return [
        (int(row_idx), int(col_idx), float(ious[row_idx, col_idx]))
        for row_idx, col_idx in zip(row_indices, col_indices)
        if ious[row_idx, col_idx] >= threshold
    ]


def detection_counts(preds, rows, visible_only=False):
    """Count TP, FP, and FN detections while respecting VisDrone ignore regions."""
    targets = []
    ignored = []
    for row in rows:
        box = (row["left"], row["top"], row["width"], row["height"])
        if row["score"] == 0 or row["category"] == 0:
            ignored.append(box)
        elif row["category"] == 1:
            if visible_only and row["occlusion"] == 2:
                ignored.append(box)
            else:
                targets.append(box)

    matches = matched_pairs(preds, targets)
    used_preds = {pred_idx for pred_idx, _, _ in matches}
    false_positives = sum(
        pred_idx not in used_preds
        and not any(prediction_coverage(box, region) >= 0.5 for region in ignored)
        for pred_idx, box in enumerate(preds)
    )
    return Counter(
        tp=len(matches),
        fp=false_positives,
        fn=len(targets) - len(matches),
    )


def metric_summary(counts):
    """Compute precision, recall, and F1-ready counts from a ``Counter``."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return {
        **dict(counts),
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
    }


class TrackingEvaluator:
    """Accumulate diagnostic detection metrics and ID-switch counts across a clip."""

    def __init__(self, annotations):
        """Index VisDrone ground-truth rows by 1-based source frame number."""
        self.has_ground_truth = annotations is not None
        self._rows_by_frame = defaultdict(list)
        for row in annotations or []:
            self._rows_by_frame[row["frame"]].append(row)
        self._counts = Counter()
        self._visible_counts = Counter()
        self._last_track = {}
        self.id_switches = 0
        self.id_matches = 0

    def rows_for(self, frame_number):
        """Return all annotation rows associated with 1-based ``frame_number``."""
        return self._rows_by_frame.get(frame_number, [])

    def reset_associations(self):
        """Discard GT-to-track ID history across an abrupt scene cut."""
        self._last_track.clear()

    def observe(self, frame_number, detections, observed_tracks):
        """Score raw-coordinate detections and confirmed observed tracks on one frame."""
        if not self.has_ground_truth:
            return
        rows = self.rows_for(frame_number)
        raw_predictions = [det["raw_bbox"] for det in detections]
        self._counts.update(detection_counts(raw_predictions, rows))
        self._visible_counts.update(
            detection_counts(raw_predictions, rows, visible_only=True)
        )

        targets = [
            row for row in rows if row["score"] == 1 and row["category"] == 1
        ]
        target_boxes = [
            (row["left"], row["top"], row["width"], row["height"]) for row in targets
        ]
        track_boxes = [box for _, box in observed_tracks]
        for pred_idx, gt_idx, _ in matched_pairs(track_boxes, target_boxes):
            gt_id = targets[gt_idx]["gt_id"]
            track_id = observed_tracks[pred_idx][0]
            if gt_id in self._last_track and self._last_track[gt_id] != track_id:
                self.id_switches += 1
            self._last_track[gt_id] = track_id
            self.id_matches += 1

    def summary(self):
        """Return a JSON-serializable summary of diagnostic metrics."""
        return {
            "diagnostic_detection_all": (
                metric_summary(self._counts) if self.has_ground_truth else None
            ),
            "diagnostic_detection_visible": (
                metric_summary(self._visible_counts) if self.has_ground_truth else None
            ),
            "diagnostic_id_switches": (
                self.id_switches if self.has_ground_truth else None
            ),
            "diagnostic_id_matched_observations": self.id_matches,
        }
