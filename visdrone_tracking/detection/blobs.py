"""Foreground blob detection and descriptive motion evidence for person boxes."""

import cv2
import numpy as np

from ..geometry import box_iou, clip_box


def clean_foreground(
    raw_fg,
    valid_mask,
    kernel_size,
    close_iterations,
    *,
    keep_shadows=False,
):
    """Threshold a raw MOG2 mask inside ``valid_mask`` and apply morphology.

    MOG2 encodes background as 0, shadows as 127, and definite foreground as 255.
    By default shadows are rejected; ``keep_shadows=True`` retains both 127 and
    255 for shadow-ablation studies. A ``kernel_size`` of 1 skips morphological
    opening and closing while still applying the validity mask.
    """
    if keep_shadows:
        fg_pixels = (raw_fg > 0) & (valid_mask == 255)
    else:
        fg_pixels = (raw_fg == 255) & (valid_mask == 255)
    mask = np.uint8(fg_pixels) * 255

    k_size = int(kernel_size)
    if k_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(close_iterations),
        )
    mask[valid_mask == 0] = 0
    return mask


def accepted_component_boxes(stats, blob_cfg):
    """Filter OpenCV connected-component statistics by area and aspect ratio.

    Args:
        stats: ``stats`` array returned by ``cv2.connectedComponentsWithStats``.
        blob_cfg: Dictionary with ``min_area``, ``max_area``, ``min_aspect``,
            and ``max_aspect``.

    Returns:
        List of ``[x, y, width, height]`` integer bounding boxes.
    """
    boxes = []
    min_area = blob_cfg["min_area"]
    max_area = blob_cfg["max_area"]
    min_aspect = blob_cfg["min_aspect"]
    max_aspect = blob_cfg["max_aspect"]
    for x, y, width, height, area in stats[1:]:
        aspect = width / max(height, 1)
        if min_area <= area <= max_area and min_aspect <= aspect <= max_aspect:
            boxes.append([int(x), int(y), int(width), int(height)])
    return boxes


def foreground_coverage(mask, box, valid_mask):
    """Compute foreground pixels divided by valid pixels inside an XYWH box."""
    x, y, width, height = clip_box(box, mask.shape)
    x1 = int(np.floor(x))
    y1 = int(np.floor(y))
    x2 = int(np.ceil(x + width))
    y2 = int(np.ceil(y + height))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    valid = valid_mask[y1:y2, x1:x2] > 0
    denominator = int(valid.sum())
    if denominator == 0:
        return 0.0
    foreground_pixels = np.count_nonzero((mask[y1:y2, x1:x2] > 0) & valid)
    return float(foreground_pixels / denominator)


class BlobDetector:
    """MOG2 foreground segmentation with shadow rejection, morphology, and filtering."""

    def __init__(self, cfg):
        """Initialize the MOG2 background subtractor from ``cfg``."""
        self.cfg = cfg
        self.bg = None
        self.reset()

    def reset(self):
        """Re-initialize the MOG2 model (used at start and after scene/keyframe resets)."""
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=int(self.cfg["history"]),
            varThreshold=float(self.cfg["var_threshold"]),
            detectShadows=bool(self.cfg["detect_shadows"]),
        )

    def detect(self, frame_bgr, valid_mask, *, learning_rate=-1):
        """Extract filtered foreground blob boxes and masks for one stabilized frame.

        Returns:
            Tuple ``(boxes, clean_mask, raw_fg)`` where ``boxes`` is a list of
            ``[x, y, w, h]`` candidates in processed-frame coordinates.
        """
        raw_fg = self.bg.apply(frame_bgr, learningRate=learning_rate)
        clean_mask = clean_foreground(
            raw_fg,
            valid_mask,
            self.cfg["morph_kernel_size"],
            self.cfg["close_iterations"],
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
        boxes = accepted_component_boxes(stats, self.cfg)
        return boxes, clean_mask, raw_fg

    def add_motion_evidence(
        self,
        detections,
        candidates,
        clean_mask,
        valid_mask,
        in_warmup,
    ):
        """Attach descriptive foreground-motion metadata to each person detection.

        This enriches detections with ``motion`` statistics without filtering out
        stationary people (which background subtraction naturally absorbs).
        """
        cfg = self.cfg
        enriched = []
        support_fraction = cfg.get("support_fraction", 0.1)
        support_blob_iou = cfg.get("support_blob_iou", 0.1)

        for det in detections:
            item = dict(det)
            if in_warmup:
                motion = {
                    "foreground_coverage": None,
                    "blob_iou": None,
                    "motion_support": "unknown_warmup",
                }
            else:
                coverage = foreground_coverage(clean_mask, item["bbox"], valid_mask)
                overlap = max(
                    (box_iou(item["bbox"], candidate) for candidate in candidates),
                    default=0.0,
                )
                supported = (
                    coverage >= support_fraction or overlap >= support_blob_iou
                )
                motion = {
                    "foreground_coverage": coverage,
                    "blob_iou": overlap,
                    "motion_support": (
                        "foreground_supported"
                        if supported
                        else "low_foreground_support"
                    ),
                }
            item["motion"] = motion
            enriched.append(item)
        return enriched
