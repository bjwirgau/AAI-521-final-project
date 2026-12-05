"""One-to-one detection scoring and diagnostic ID-switch counts."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_iou, prediction_coverage


def matched_pairs(preds,gts,threshold=.5):
    if not preds or not gts: return []
    ious=np.array([[box_iou(p,g) for g in gts] for p in preds])
    # Cost -B per valid edge maximizes valid match COUNT first, then total IoU.
    B=min(len(preds),len(gts))+1
    cost=np.where(ious>=threshold,-B-ious,0.)
    ri,ci=linear_sum_assignment(cost)
    return [(int(i),int(j),float(ious[i,j])) for i,j in zip(ri,ci) if ious[i,j]>=threshold]

def detection_counts(preds,rows,visible_only=False):
    targets=[]; ignored=[]
    for r in rows:
        b=(r["left"],r["top"],r["width"],r["height"])
        if r["score"]==0 or r["category"]==0: ignored.append(b)
        elif r["category"]==1:
            if visible_only and r["occlusion"]==2: ignored.append(b)
            else: targets.append(b)
    matches=matched_pairs(preds,targets); used={i for i,j,v in matches}
    fp=sum(i not in used and not any(prediction_coverage(b,ig)>=.5 for ig in ignored) for i,b in enumerate(preds))
    return Counter(tp=len(matches),fp=fp,fn=len(targets)-len(matches))

def metric_summary(counts):
    tp,fp,fn=(counts[k] for k in ("tp","fp","fn"))
    return {**dict(counts),"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None}


class TrackingEvaluator:
    """Accumulate metrics from labeled frames and observed tracks."""

    def __init__(self, annotations):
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
        return self._rows_by_frame.get(frame_number, [])

    def reset_associations(self):
        """Discard ID continuity across a scene cut."""
        self._last_track.clear()

    def observe(self, frame_number, detections, observed_tracks):
        if not self.has_ground_truth:
            return
        rows = self.rows_for(frame_number)
        raw_predictions = [detection["raw_bbox"] for detection in detections]
        self._counts.update(detection_counts(raw_predictions, rows))
        self._visible_counts.update(detection_counts(raw_predictions, rows, visible_only=True))

        targets = [row for row in rows if row["score"] == 1 and row["category"] == 1]
        boxes = [(row["left"], row["top"], row["width"], row["height"]) for row in targets]
        for pred_idx, gt_idx, _ in matched_pairs([box for _, box in observed_tracks], boxes):
            gt_id = targets[gt_idx]["gt_id"]
            track_id = observed_tracks[pred_idx][0]
            if gt_id in self._last_track and self._last_track[gt_id] != track_id:
                self.id_switches += 1
            self._last_track[gt_id] = track_id
            self.id_matches += 1

    def summary(self):
        return {
            "diagnostic_detection_all": metric_summary(self._counts) if self.has_ground_truth else None,
            "diagnostic_detection_visible": metric_summary(self._visible_counts) if self.has_ground_truth else None,
            "diagnostic_id_switches": self.id_switches if self.has_ground_truth else None,
            "diagnostic_id_matched_observations": self.id_matches,
        }
