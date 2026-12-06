"""Aspect-preserving resizing, ORB/RANSAC camera stabilization, and validity masks."""

import cv2
import numpy as np

from ..geometry import affine_2x3_to_3x3, invert_3x3, scale_matrix


class CameraMotionPreprocessor:
    """Resize frames, estimate camera motion, warp to reference, and detect cuts."""

    def __init__(self, cfg):
        """Initialize ORB feature extractor, Hamming matcher, and keyframe state."""
        self.cfg = cfg
        self.orb = cv2.ORB_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.raw_shape = None
        self.proc_shape = None
        self.ref_features = None
        self.prev_features = None

    def _match_affine(self, kp_src, des_src, kp_dst, des_dst):
        """Estimate a similarity (partial affine) transform via Lowe ratio + RANSAC."""
        min_matches = self.cfg["min_matches"]
        if (
            des_src is None
            or des_dst is None
            or len(kp_src) < min_matches
            or len(kp_dst) < min_matches
        ):
            return None, 0.0, 0

        raw_pairs = self.matcher.knnMatch(des_src, des_dst, k=2)
        good = [
            pair[0]
            for pair in raw_pairs
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        ]
        if len(good) < min_matches:
            return None, 0.0, len(good)

        pts_src = np.float32([kp_src[match.queryIdx].pt for match in good])
        pts_dst = np.float32([kp_dst[match.trainIdx].pt for match in good])
        matrix, inliers = cv2.estimateAffinePartial2D(
            pts_src,
            pts_dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if matrix is None or inliers is None:
            return None, 0.0, len(good)
        return matrix, float(inliers.mean()), len(good)

    def _unwarped_packet(
        self,
        resized,
        full_valid,
        status,
        inlier_ratio,
        scale_fwd,
        scale_inv,
        prev_to_curr,
    ):
        """Build a standardized output dict for non-warped or reset frames."""
        return {
            "stabilized": resized,
            "resized": resized,
            "valid_mask": full_valid,
            "alignment_status": status,
            "inlier_ratio": inlier_ratio,
            "valid_fraction": 1.0,
            "raw_to_proc": scale_fwd,
            "proc_to_raw": scale_inv,
            "resized_to_raw": scale_inv,
            "prev_to_curr": prev_to_curr,
        }

    def process(self, raw_bgr):
        """Resize and optionally stabilize a single BGR frame.

        Returns a dictionary containing the resized and stabilized images, a
        binary validity mask (255 = valid image pixel, 0 = warp border), exact
        forward/inverse 3x3 coordinate matrices, and alignment quality metrics.
        """
        if raw_bgr is None or raw_bgr.ndim != 3 or raw_bgr.shape[2] != 3:
            raise ValueError("Expected a valid 3-channel BGR image")

        raw_h, raw_w = raw_bgr.shape[:2]
        if self.raw_shape is None:
            self.raw_shape = (raw_h, raw_w)
        elif (raw_h, raw_w) != self.raw_shape:
            raise ValueError(
                f"Frame dimensions changed mid-clip: {self.raw_shape} -> "
                f"{(raw_h, raw_w)}"
            )

        target_w = self.cfg.get("target_width")
        if target_w is None or int(target_w) == raw_w:
            resized = raw_bgr.copy()
            sx, sy = 1.0, 1.0
        else:
            new_w = int(target_w)
            new_h = max(1, round(raw_h * new_w / raw_w))
            interp = cv2.INTER_AREA if new_w < raw_w else cv2.INTER_LINEAR
            resized = cv2.resize(raw_bgr, (new_w, new_h), interpolation=interp)
            sx = new_w / float(raw_w)
            sy = new_h / float(raw_h)

        scale_fwd = scale_matrix(sx, sy)
        scale_inv = invert_3x3(scale_fwd)
        proc_h, proc_w = resized.shape[:2]
        self.proc_shape = (proc_h, proc_w)
        full_valid = np.full((proc_h, proc_w), 255, dtype=np.uint8)
        identity = np.eye(3, dtype=np.float64)

        if not self.cfg.get("stabilize", True):
            return self._unwarped_packet(
                resized, full_valid, "disabled", 1.0, scale_fwd, scale_inv, identity
            )

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)

        if self.ref_features is None:
            self.ref_features = (keypoints, descriptors)
            self.prev_features = (keypoints, descriptors)
            return self._unwarped_packet(
                resized, full_valid, "reference", 1.0, scale_fwd, scale_inv, identity
            )

        # Estimate frame-to-frame motion first to detect abrupt scene cuts.
        prev_kp, prev_des = self.prev_features
        prev_affine, prev_inliers, _ = self._match_affine(
            prev_kp, prev_des, keypoints, descriptors
        )
        is_cut = False
        if prev_affine is None or prev_inliers < self.cfg["min_inlier_ratio"]:
            is_cut = True
            prev_to_curr = identity
        else:
            prev_to_curr = affine_2x3_to_3x3(prev_affine)
            shift_px = float(np.hypot(prev_affine[0, 2], prev_affine[1, 2]))
            if shift_px > float(self.cfg["max_frame_jump_px"]):
                is_cut = True

        self.prev_features = (keypoints, descriptors)

        if is_cut:
            self.ref_features = (keypoints, descriptors)
            return self._unwarped_packet(
                resized,
                full_valid,
                "cut_reset",
                prev_inliers,
                scale_fwd,
                scale_inv,
                prev_to_curr,
            )

        # Align the current frame to the active reference keyframe.
        ref_kp, ref_des = self.ref_features
        ref_affine, ref_inliers, _ = self._match_affine(
            keypoints, descriptors, ref_kp, ref_des
        )
        if ref_affine is None or ref_inliers < self.cfg["min_inlier_ratio"]:
            self.ref_features = (keypoints, descriptors)
            return self._unwarped_packet(
                resized,
                full_valid,
                "keyframe_reset",
                ref_inliers,
                scale_fwd,
                scale_inv,
                prev_to_curr,
            )

        stabilized = cv2.warpAffine(
            resized, ref_affine, (proc_w, proc_h), flags=cv2.INTER_LINEAR
        )
        valid_mask = cv2.warpAffine(
            full_valid, ref_affine, (proc_w, proc_h), flags=cv2.INTER_NEAREST
        )
        valid_fraction = float(np.mean(valid_mask > 0))

        # Re-anchor when camera travel leaves too little overlap with the keyframe.
        if valid_fraction < float(self.cfg["min_valid_fraction"]):
            self.ref_features = (keypoints, descriptors)
            return self._unwarped_packet(
                resized,
                full_valid,
                "keyframe_reset",
                ref_inliers,
                scale_fwd,
                scale_inv,
                prev_to_curr,
            )

        warp_3x3 = affine_2x3_to_3x3(ref_affine)
        raw_to_proc = warp_3x3 @ scale_fwd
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
            "resized_to_raw": scale_inv,
            "prev_to_curr": prev_to_curr,
        }
