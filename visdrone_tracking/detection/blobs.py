"""Foreground blob detection and motion evidence for person boxes."""

import cv2
import numpy as np

from ..geometry import box_iou, clip_box


def foreground_coverage(mask,box,valid_mask):
    """Foreground pixels divided by valid pixels inside a stabilized XYWH box."""
    x,y,w,h=clip_box(box,mask.shape)
    x1,y1=int(np.floor(x)),int(np.floor(y)); x2,y2=int(np.ceil(x+w)),int(np.ceil(y+h))
    if x2<=x1 or y2<=y1: return 0.
    valid=valid_mask[y1:y2,x1:x2]>0
    denominator=int(valid.sum())
    return float(np.count_nonzero((mask[y1:y2,x1:x2]>0)&valid)/denominator) if denominator else 0.


class BlobDetector:
    """MOG2 foreground segmentation with shadow rejection, morphology, and area/aspect filtering."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=int(self.cfg["history"]),
            varThreshold=float(self.cfg["var_threshold"]),
            detectShadows=bool(self.cfg["detect_shadows"]),
        )

    def detect(self, frame_bgr, valid_mask):
        raw_fg = self.bg.apply(frame_bgr)
        # Keep definite foreground (255) inside valid region; reject shadow value (127)
        mask = np.uint8((raw_fg == 255) & (valid_mask == 255)) * 255

        k = int(self.cfg["morph_kernel_size"])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(self.cfg["close_iterations"]))
        mask[valid_mask == 0] = 0

        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = []
        for x, y, w, h, area in stats[1:]:
            aspect = w / max(h, 1)
            if (
                self.cfg["min_area"] <= area <= self.cfg["max_area"]
                and self.cfg["min_aspect"] <= aspect <= self.cfg["max_aspect"]
            ):
                boxes.append([int(x), int(y), int(w), int(h)])
        return boxes, mask, raw_fg

    def add_motion_evidence(self, detections, candidates, clean_mask, valid_mask, in_warmup):
        """Attach descriptive motion evidence to every person detection."""
        cfg = self.cfg
        enriched=[]
        for det in detections:
            d=dict(det)
            if in_warmup:
                motion={"foreground_coverage":None,"blob_iou":None,"motion_support":"unknown_warmup"}
            else:
                coverage=foreground_coverage(clean_mask,d["bbox"],valid_mask)
                overlap=max((box_iou(d["bbox"],b) for b in candidates),default=0.)
                supported=coverage>=cfg.get("support_fraction",.1) or overlap>=cfg.get("support_blob_iou",.1)
                motion={"foreground_coverage":coverage,"blob_iou":overlap,
                        "motion_support":"foreground_supported" if supported else "low_foreground_support"}
            d["motion"]=motion; enriched.append(d)
        return enriched
