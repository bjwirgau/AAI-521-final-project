"""Aspect-preserving resizing, camera stabilization, and validity masks."""

import cv2
import numpy as np

from ..geometry import affine_2x3_to_3x3, invert_3x3, scale_matrix


class CameraMotionPreprocessor:
    """Resize frames, estimate camera motion, generate stabilized BGR + valid mask, and detect cuts."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.raw_shape = None
        self.proc_shape = None
        self.ref_features = None
        self.prev_features = None

    def _match_affine(self, kp_src, des_src, kp_dst, des_dst):
        if des_src is None or des_dst is None or len(kp_src) < self.cfg["min_matches"] or len(kp_dst) < self.cfg["min_matches"]:
            return None, 0.0, 0
        raw_pairs = self.matcher.knnMatch(des_src, des_dst, k=2)
        good = [p[0] for p in raw_pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < self.cfg["min_matches"]:
            return None, 0.0, len(good)
        pts_src = np.float32([kp_src[m.queryIdx].pt for m in good])
        pts_dst = np.float32([kp_dst[m.trainIdx].pt for m in good])
        M, inliers = cv2.estimateAffinePartial2D(
            pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if M is None or inliers is None:
            return None, 0.0, len(good)
        return M, float(inliers.mean()), len(good)

    def process(self, raw_bgr):
        if raw_bgr is None or raw_bgr.ndim != 3 or raw_bgr.shape[2] != 3:
            raise ValueError("Expected a valid 3-channel BGR image")

        raw_h, raw_w = raw_bgr.shape[:2]
        if self.raw_shape is None:
            self.raw_shape = (raw_h, raw_w)
        elif (raw_h, raw_w) != self.raw_shape:
            raise ValueError(f"Frame dimensions changed mid-clip: {self.raw_shape} -> {(raw_h, raw_w)}")

        target_w = self.cfg.get("target_width")
        if target_w is None or int(target_w) == raw_w:
            resized = raw_bgr.copy()
            sx, sy = 1.0, 1.0
        else:
            nw = int(target_w)
            nh = max(1, round(raw_h * nw / raw_w))
            resized = cv2.resize(raw_bgr, (nw, nh), interpolation=cv2.INTER_AREA if nw < raw_w else cv2.INTER_LINEAR)
            sx, sy = nw / float(raw_w), nh / float(raw_h)

        S = scale_matrix(sx, sy)
        S_inv = invert_3x3(S)
        proc_h, proc_w = resized.shape[:2]
        self.proc_shape = (proc_h, proc_w)
        full_valid = np.full((proc_h, proc_w), 255, dtype=np.uint8)
        identity = np.eye(3, dtype=np.float64)

        if not self.cfg.get("stabilize", True):
            return {
                "stabilized": resized,
                "resized": resized,
                "valid_mask": full_valid,
                "alignment_status": "disabled",
                "inlier_ratio": 1.0,
                "valid_fraction": 1.0,
                "raw_to_proc": S,
                "proc_to_raw": S_inv,
                "resized_to_raw": S_inv,
                "prev_to_curr": identity,
            }

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if self.ref_features is None:
            self.ref_features = (kp, des)
            self.prev_features = (kp, des)
            return {
                "stabilized": resized,
                "resized": resized,
                "valid_mask": full_valid,
                "alignment_status": "reference",
                "inlier_ratio": 1.0,
                "valid_fraction": 1.0,
                "raw_to_proc": S,
                "proc_to_raw": S_inv,
                "resized_to_raw": S_inv,
                "prev_to_curr": identity,
            }

        prev_kp, prev_des = self.prev_features
        M_prev_to_curr, prev_inliers, _ = self._match_affine(prev_kp, prev_des, kp, des)
        is_cut = False
        if M_prev_to_curr is None or prev_inliers < self.cfg["min_inlier_ratio"]:
            is_cut = True
            prev_to_curr_3x3 = identity
        else:
            prev_to_curr_3x3 = affine_2x3_to_3x3(M_prev_to_curr)
            shift_px = float(np.hypot(M_prev_to_curr[0, 2], M_prev_to_curr[1, 2]))
            if shift_px > float(self.cfg["max_frame_jump_px"]):
                is_cut = True

        self.prev_features = (kp, des)

        if is_cut:
            self.ref_features = (kp, des)
            return {
                "stabilized": resized,
                "resized": resized,
                "valid_mask": full_valid,
                "alignment_status": "cut_reset",
                "inlier_ratio": prev_inliers,
                "valid_fraction": 1.0,
                "raw_to_proc": S,
                "proc_to_raw": S_inv,
                "resized_to_raw": S_inv,
                "prev_to_curr": prev_to_curr_3x3,
            }

        ref_kp, ref_des = self.ref_features
        M_to_ref, ref_inliers, _ = self._match_affine(kp, des, ref_kp, ref_des)
        if M_to_ref is None or ref_inliers < self.cfg["min_inlier_ratio"]:
            self.ref_features = (kp, des)
            return {
                "stabilized": resized,
                "resized": resized,
                "valid_mask": full_valid,
                "alignment_status": "keyframe_reset",
                "inlier_ratio": ref_inliers,
                "valid_fraction": 1.0,
                "raw_to_proc": S,
                "proc_to_raw": S_inv,
                "resized_to_raw": S_inv,
                "prev_to_curr": prev_to_curr_3x3,
            }

        stabilized = cv2.warpAffine(resized, M_to_ref, (proc_w, proc_h), flags=cv2.INTER_LINEAR)
        valid_mask = cv2.warpAffine(full_valid, M_to_ref, (proc_w, proc_h), flags=cv2.INTER_NEAREST)
        valid_fraction = float(np.mean(valid_mask > 0))

        if valid_fraction < float(self.cfg["min_valid_fraction"]):
            self.ref_features = (kp, des)
            return {
                "stabilized": resized,
                "resized": resized,
                "valid_mask": full_valid,
                "alignment_status": "keyframe_reset",
                "inlier_ratio": ref_inliers,
                "valid_fraction": 1.0,
                "raw_to_proc": S,
                "proc_to_raw": S_inv,
                "resized_to_raw": S_inv,
                "prev_to_curr": prev_to_curr_3x3,
            }

        W = affine_2x3_to_3x3(M_to_ref)
        raw_to_proc = W @ S
        proc_to_raw = invert_3x3(raw_to_proc)

        return {
            "stabilized": stabilized,
            "resized": resized,
            "valid_mask": valid_mask,
            "alignment_status": "aligned",
            "inlier_ratio": ref_inliers,
            "valid_fraction": valid_fraction,
            "raw_to_proc": raw_to_proc,
            "proc_to_raw": proc_to_raw,
            "resized_to_raw": S_inv,
            "prev_to_curr": prev_to_curr_3x3,
        }
