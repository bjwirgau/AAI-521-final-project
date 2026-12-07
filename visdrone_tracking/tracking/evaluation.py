"""One-to-one detection scoring and CLEAR MOT / IDF1 diagnostic metrics."""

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


def fp_category_breakdown(preds, rows, threshold=0.5):
    """Split strict Category-1 false positives into Cat-2 (people) vs. background."""
    targets = []
    ignored = []
    cat2_people = []
    for row in rows:
        box = (row["left"], row["top"], row["width"], row["height"])
        if row["score"] == 0 or row["category"] == 0:
            ignored.append(box)
        elif row["category"] == 1:
            targets.append(box)
        elif row["category"] == 2:
            cat2_people.append(box)

    matches = matched_pairs(preds, targets, threshold=threshold)
    used_preds = {pred_idx for pred_idx, _, _ in matches}
    fp_cat2 = 0
    fp_background = 0
    for pred_idx, box in enumerate(preds):
        if pred_idx in used_preds:
            continue
        if any(prediction_coverage(box, region) >= 0.5 for region in ignored):
            continue
        if any(box_iou(box, p2) >= threshold for p2 in cat2_people):
            fp_cat2 += 1
        else:
            fp_background += 1
    return Counter(fp_cat2_people=fp_cat2, fp_background=fp_background)


def metric_summary(counts):
    """Compute precision, recall, and F1 from a ``Counter``."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    if precision is not None and recall is not None:
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
    else:
        f1 = None
    return {
        **dict(counts),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _solve_idtp(cooccurrence):
    """Compute exact global IDTP via Hungarian matching on GT-to-track overlap counts."""
    if not cooccurrence:
        return 0
    gt_ids = sorted({gid for gid, _ in cooccurrence})
    track_ids = sorted({tid for _, tid in cooccurrence})
    gt_index = {gid: idx for idx, gid in enumerate(gt_ids)}
    trk_index = {tid: idx for idx, tid in enumerate(track_ids)}
    matrix = np.zeros((len(gt_ids), len(track_ids)), dtype=np.int64)
    for (gid, tid), count in cooccurrence.items():
        matrix[gt_index[gid], trk_index[tid]] = int(count)
    row_ind, col_ind = linear_sum_assignment(-matrix)
    return int(sum(matrix[r, c] for r, c in zip(row_ind, col_ind)))


class TrackingEvaluator:
    """Accumulate diagnostic detection, CLEAR MOT, IDF1, and Cat-2 FP metrics."""

    def __init__(self, annotations):
        """Index VisDrone ground-truth rows by 1-based source frame number."""
        self.has_ground_truth = annotations is not None
        self._rows_by_frame = defaultdict(list)
        for row in annotations or []:
            self._rows_by_frame[row["frame"]].append(row)
        self._counts = Counter()
        self._visible_counts = Counter()
        self._fp_breakdown = Counter()
        self._last_track = {}
        self.id_switches = 0
        self.id_matches = 0
        self._mot_frames = 0
        self._mot_gt_total = 0
        self._mot_pred_total = 0
        self._mot_tp = 0
        self._mot_fp = 0
        self._mot_fn = 0
        self._cooccurrence = Counter()
        self._gt_seen_frames = Counter()
        self._gt_matched_frames = Counter()
        self._gt_prev_matched = {}
        self._gt_was_ever_matched = set()
        self.fragmentations = 0

    def rows_for(self, frame_number):
        """Return all annotation rows associated with 1-based ``frame_number``."""
        return self._rows_by_frame.get(frame_number, [])

    def reset_associations(self):
        """Discard GT-to-track ID history across an abrupt scene cut."""
        self._last_track.clear()
        self._gt_prev_matched.clear()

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
        self._fp_breakdown.update(fp_category_breakdown(raw_predictions, rows))

        targets = []
        ignored = []
        for row in rows:
            box = (row["left"], row["top"], row["width"], row["height"])
            if row["score"] == 0 or row["category"] == 0:
                ignored.append(box)
            elif row["category"] == 1:
                targets.append(row)

        target_boxes = [
            (row["left"], row["top"], row["width"], row["height"]) for row in targets
        ]
        track_boxes = [box for _, box in observed_tracks]
        matches = matched_pairs(track_boxes, target_boxes)
        used_preds = {pred_idx for pred_idx, _, _ in matches}
        matched_gt_indices = {gt_idx for _, gt_idx, _ in matches}

        track_tp = len(matches)
        track_fp = sum(
            pred_idx not in used_preds
            and not any(prediction_coverage(box, region) >= 0.5 for region in ignored)
            for pred_idx, box in enumerate(track_boxes)
        )
        track_fn = len(targets) - track_tp

        self._mot_frames += 1
        self._mot_gt_total += len(targets)
        self._mot_pred_total += track_tp + track_fp
        self._mot_tp += track_tp
        self._mot_fp += track_fp
        self._mot_fn += track_fn

        for gt_idx, row in enumerate(targets):
            gt_id = row["gt_id"]
            is_matched = gt_idx in matched_gt_indices
            self._gt_seen_frames[gt_id] += 1
            if is_matched:
                self._gt_matched_frames[gt_id] += 1
                if (
                    gt_id in self._gt_was_ever_matched
                    and not self._gt_prev_matched.get(gt_id, False)
                ):
                    self.fragmentations += 1
                self._gt_was_ever_matched.add(gt_id)
            self._gt_prev_matched[gt_id] = is_matched

        for pred_idx, gt_idx, _ in matches:
            gt_id = targets[gt_idx]["gt_id"]
            track_id = observed_tracks[pred_idx][0]
            self._cooccurrence[(gt_id, track_id)] += 1
            if gt_id in self._last_track and self._last_track[gt_id] != track_id:
                self.id_switches += 1
            self._last_track[gt_id] = track_id
            self.id_matches += 1

    def _mot_summary(self):
        """Compute CLEAR MOT (MOTA), global Hungarian IDF1, Frag, and MT/PT/ML."""
        gt_total = self._mot_gt_total
        pred_total = self._mot_pred_total
        idtp = _solve_idtp(self._cooccurrence)
        mota = (
            1.0 - (self._mot_fn + self._mot_fp + self.id_switches) / gt_total
            if gt_total
            else None
        )
        idp = idtp / pred_total if pred_total else None
        idr = idtp / gt_total if gt_total else None
        idf1 = (
            (2.0 * idtp) / (gt_total + pred_total)
            if (gt_total + pred_total)
            else None
        )
        prec = (
            self._mot_tp / (self._mot_tp + self._mot_fp)
            if (self._mot_tp + self._mot_fp)
            else None
        )
        rec = self._mot_tp / gt_total if gt_total else None
        if prec is not None and rec is not None:
            f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0.0 else 0.0
        else:
            f1 = None

        mostly_tracked = 0
        partially_tracked = 0
        mostly_lost = 0
        for gt_id, seen in self._gt_seen_frames.items():
            ratio = self._gt_matched_frames[gt_id] / seen
            if ratio >= 0.80:
                mostly_tracked += 1
            elif ratio >= 0.20:
                partially_tracked += 1
            else:
                mostly_lost += 1

        return {
            "frames_evaluated": self._mot_frames,
            "gt_total": gt_total,
            "pred_total": pred_total,
            "track_tp": self._mot_tp,
            "track_fp": self._mot_fp,
            "track_fn": self._mot_fn,
            "idtp": idtp,
            "id_switches": self.id_switches,
            "frag": self.fragmentations,
            "unique_gt_ids": len(self._gt_seen_frames),
            "mt": mostly_tracked,
            "pt": partially_tracked,
            "ml": mostly_lost,
            "fp_per_frame": (
                self._mot_fp / self._mot_frames if self._mot_frames else None
            ),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "mota": mota,
            "idf1": idf1,
            "idp": idp,
            "idr": idr,
        }

    def summary(self):
        """Return a JSON-serializable summary of diagnostic detection and MOT metrics."""
        fp_cat2 = self._fp_breakdown["fp_cat2_people"]
        fp_bg = self._fp_breakdown["fp_background"]
        fp_total = fp_cat2 + fp_bg
        return {
            "diagnostic_detection_all": (
                metric_summary(self._counts) if self.has_ground_truth else None
            ),
            "diagnostic_detection_visible": (
                metric_summary(self._visible_counts) if self.has_ground_truth else None
            ),
            "diagnostic_fp_breakdown": (
                {
                    "fp_total": fp_total,
                    "fp_cat2_people": fp_cat2,
                    "fp_background": fp_bg,
                    "cat2_share": fp_cat2 / fp_total if fp_total else None,
                }
                if self.has_ground_truth
                else None
            ),
            "diagnostic_tracking_mot": (
                self._mot_summary() if self.has_ground_truth else None
            ),
            "diagnostic_id_switches": (
                self.id_switches if self.has_ground_truth else None
            ),
            "diagnostic_id_matched_observations": self.id_matches,
        }
