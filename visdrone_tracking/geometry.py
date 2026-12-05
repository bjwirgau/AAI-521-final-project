"""Coordinate transforms and XYWH box geometry shared by pipeline stages."""

import numpy as np


def scale_matrix(sx, sy):
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def affine_2x3_to_3x3(M_2x3):
    M = np.eye(3, dtype=np.float64)
    M[:2, :] = M_2x3
    return M


def invert_3x3(M):
    return np.linalg.inv(np.asarray(M, dtype=np.float64))


def transform_box(box_xywh, M_3x3, clip_shape=None):
    """Transform an (x, y, w, h) box by a 3x3 matrix and return enclosing (x, y, w, h)."""
    x, y, w, h = map(float, box_xywh)
    corners = np.array(
        [[x, y, 1.0], [x + w, y, 1.0], [x, y + h, 1.0], [x + w, y + h, 1.0]],
        dtype=np.float64,
    )
    mapped = (np.asarray(M_3x3, dtype=np.float64) @ corners.T).T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    x1, y1 = float(mapped[:, 0].min()), float(mapped[:, 1].min())
    x2, y2 = float(mapped[:, 0].max()), float(mapped[:, 1].max())
    if clip_shape is not None:
        H, W = clip_shape[:2]
        x1 = max(0.0, min(float(W), x1))
        y1 = max(0.0, min(float(H), y1))
        x2 = max(0.0, min(float(W), x2))
        y2 = max(0.0, min(float(H), y2))
    return (x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1))


def clip_box(box,shape):
    return tuple(transform_box(box,np.eye(3),clip_shape=shape))

def box_iou(a,b):
    x=max(a[0],b[0]); y=max(a[1],b[1])
    w=max(0.,min(a[0]+a[2],b[0]+b[2])-x)
    h=max(0.,min(a[1]+a[3],b[1]+b[3])-y)
    inter=w*h; union=max(0.,a[2]*a[3])+max(0.,b[2]*b[3])-inter
    return inter/union if union>0 else 0.

def prediction_coverage(pred,region):
    x=max(pred[0],region[0]); y=max(pred[1],region[1])
    w=max(0.,min(pred[0]+pred[2],region[0]+region[2])-x)
    h=max(0.,min(pred[1]+pred[3],region[1]+region[3])-y)
    return w*h/max(pred[2]*pred[3],1e-12)

def valid_mask_coverage(mask,box):
    x,y,w,h=clip_box(box,mask.shape)
    x1,y1=int(np.floor(x)),int(np.floor(y))
    x2,y2=int(np.ceil(x+w)),int(np.ceil(y+h))
    return float(np.mean(mask[y1:y2,x1:x2]>0)) if x2>x1 and y2>y1 else 0.


def box_center(box):
    x,y,w,h=box
    return np.array([x+w/2,y+h/2],np.float32)

def keyframe_canvas_transform(prev_rec,curr_rec):
    # previous canvas -> previous resized -> current resized -> current canvas
    return (np.asarray(curr_rec["raw_to_proc"]) @ np.asarray(curr_rec["resized_to_raw"])
            @ np.asarray(curr_rec["prev_to_curr"]) @ np.linalg.inv(np.asarray(prev_rec["resized_to_raw"]))
            @ np.asarray(prev_rec["proc_to_raw"]))
