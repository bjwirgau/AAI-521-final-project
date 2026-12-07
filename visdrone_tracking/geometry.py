"""Coordinate transforms and XYWH box geometry shared by pipeline stages."""

import cv2
import numpy as np


def scale_matrix(sx, sy):
    """Return a 3x3 homogeneous scaling matrix for horizontal/vertical factors."""
    return np.array(
        [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def affine_2x3_to_3x3(matrix_2x3):
    """Promote an OpenCV 2x3 affine matrix to a 3x3 homogeneous matrix."""
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :] = matrix_2x3
    return matrix


def invert_3x3(matrix):
    """Compute the matrix inverse of a 3x3 homogeneous transform."""
    return np.linalg.inv(np.asarray(matrix, dtype=np.float64))


def box_corners(box_xywh):
    """Return the corners in top-left, top-right, bottom-left, bottom-right order."""
    x, y, width, height = map(float, box_xywh)
    return np.array(
        [[x, y], [x + width, y], [x, y + height], [x + width, y + height]]
    )


def transform_points(points, matrix_3x3):
    """Map XY points through a homogeneous coordinate transform."""
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(matrix_3x3, dtype=np.float64)
    mapped = points @ matrix[:, :2].T + matrix[:, 2]
    return mapped[:, :2] / mapped[:, 2:3]


def enclosing_box(mapped, clip_shape=None):
    """Enclose XY points in an axis-aligned box, optionally clipped to an image."""
    x1 = float(mapped[:, 0].min())
    y1 = float(mapped[:, 1].min())
    x2 = float(mapped[:, 0].max())
    y2 = float(mapped[:, 1].max())
    if clip_shape is not None:
        img_h, img_w = clip_shape[:2]
        x1 = max(0.0, min(float(img_w), x1))
        y1 = max(0.0, min(float(img_h), y1))
        x2 = max(0.0, min(float(img_w), x2))
        y2 = max(0.0, min(float(img_h), y2))
    return (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def transform_box(box_xywh, matrix_3x3, clip_shape=None):
    """Project the corners of an XYWH box and enclose them in the destination."""
    return enclosing_box(transform_points(box_corners(box_xywh), matrix_3x3), clip_shape)


def project_box_array(boxes, matrix_3x3):
    """Vectorized projection of ``(N, 4)`` XYWH boxes through a 3x3 transform.

    Returns an ``(N, 4)`` float64 array of axis-aligned enclosing XYWH boxes.
    """
    arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(arr):
        return arr
    origin = arr[:, :2]
    size = arr[:, 2:]
    corners = np.stack(
        (origin, origin + size * (1, 0), origin + size * (0, 1), origin + size),
        axis=1,
    )
    mapped = cv2.perspectiveTransform(
        corners.reshape(-1, 1, 2),
        np.asarray(matrix_3x3, dtype=np.float64),
    ).reshape(-1, 4, 2)
    lower = mapped.min(axis=1)
    upper = mapped.max(axis=1)
    return np.hstack((lower, upper - lower))


def clip_box(box, shape):
    """Clip an ``(x, y, w, h)`` box to image bounds defined by ``shape``."""
    return tuple(transform_box(box, np.eye(3), clip_shape=shape))


def box_iou(box_a, box_b):
    """Compute Intersection-over-Union (IoU) between two XYWH bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    width = max(0.0, min(box_a[0] + box_a[2], box_b[0] + box_b[2]) - x1)
    height = max(0.0, min(box_a[1] + box_a[3], box_b[1] + box_b[3]) - y1)
    intersection = width * height
    area_a = max(0.0, box_a[2] * box_a[3])
    area_b = max(0.0, box_b[2] * box_b[3])
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def prediction_coverage(pred_box, region_box):
    """Return the fraction of ``pred_box`` area covered by ``region_box``."""
    x1 = max(pred_box[0], region_box[0])
    y1 = max(pred_box[1], region_box[1])
    width = max(0.0, min(pred_box[0] + pred_box[2], region_box[0] + region_box[2]) - x1)
    height = max(
        0.0, min(pred_box[1] + pred_box[3], region_box[1] + region_box[3]) - y1
    )
    return (width * height) / max(pred_box[2] * pred_box[3], 1e-12)


def valid_mask_coverage(valid_mask, box):
    """Return the fraction of valid (> 0) pixels inside an XYWH box."""
    x, y, width, height = clip_box(box, valid_mask.shape)
    x1 = int(np.floor(x))
    y1 = int(np.floor(y))
    x2 = int(np.ceil(x + width))
    y2 = int(np.ceil(y + height))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(np.mean(valid_mask[y1:y2, x1:x2] > 0))


def box_center(box):
    """Return the ``[cx, cy]`` float32 center of an XYWH bounding box."""
    x, y, width, height = box
    return np.array([x + width / 2.0, y + height / 2.0], dtype=np.float32)


def keyframe_canvas_transform(prev_rec, curr_rec):
    """Compose the 3x3 transform mapping previous stabilized canvas to current canvas.

    Chain: previous canvas -> previous raw -> previous resized -> current resized
    -> current raw -> current canvas.
    """
    return (
        np.asarray(curr_rec["raw_to_proc"], dtype=np.float64)
        @ np.asarray(curr_rec["resized_to_raw"], dtype=np.float64)
        @ np.asarray(curr_rec["prev_to_curr"], dtype=np.float64)
        @ np.linalg.inv(np.asarray(prev_rec["resized_to_raw"], dtype=np.float64))
        @ np.asarray(prev_rec["proc_to_raw"], dtype=np.float64)
    )
