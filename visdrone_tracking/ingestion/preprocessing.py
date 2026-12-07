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
        self.prev_thumbnail = None
        self.last_warp = None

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

        features = (keypoints, descriptors)
        thumbnail = cv2.resize(resized, (32, 32), interpolation=cv2.INTER_AREA)
        if self.ref_features is None:
            self.ref_features = self.prev_features = features
            self.prev_thumbnail = thumbnail
            self.last_warp = identity[:2]
            return self._unwarped_packet(
                resized, full_valid, "reference", 1.0, scale_fwd, scale_inv, identity
            )

        prev_affine, prev_inliers, _ = self._match_affine(*self.prev_features, *features)
        ref_affine, ref_inliers, _ = self._match_affine(*features, *self.ref_features)
        min_inliers = self.cfg["min_inlier_ratio"]
        prev_ok = prev_affine is not None and prev_inliers >= min_inliers
        ref_ok = ref_affine is not None and ref_inliers >= min_inliers
        prev_to_curr = identity
        status = "aligned"

        if prev_ok:
            prev_to_curr = affine_2x3_to_3x3(prev_affine)
        elif ref_ok:
            prev_to_curr = (
                invert_3x3(affine_2x3_to_3x3(ref_affine))
                @ affine_2x3_to_3x3(self.last_warp)
            )
        elif self._scene_changed(self.prev_thumbnail, thumbnail):
            status = "cut_reset"
        elif len(self.prev_features[0]) < self.cfg["min_matches"] <= len(keypoints):
            # An initially featureless reference cannot provide a motion estimate.
            status = "keyframe_reset"
        else:
            # Hold the last known canvas and retry against the last reliable frame.
            status = "alignment_uncertain"

        if prev_ok and (
            not ref_ok
            or np.linalg.norm(prev_affine[:, 2]) > self.cfg["max_frame_jump_px"]
        ):
            status = "keyframe_reset"

        if status == "alignment_uncertain":
            warp = self.last_warp
        elif status == "aligned":
            warp = ref_affine
        else:
            warp = identity[:2]

        valid_mask = cv2.warpAffine(
            full_valid, warp, (proc_w, proc_h), flags=cv2.INTER_NEAREST
        )
        valid_fraction = float(np.mean(valid_mask > 0))
        if status == "aligned" and valid_fraction < self.cfg["min_valid_fraction"]:
            status = "keyframe_reset"

        if status in ("cut_reset", "keyframe_reset"):
            self.ref_features = self.prev_features = features
            self.prev_thumbnail = thumbnail
            self.last_warp = identity[:2]
            return self._unwarped_packet(
                resized, full_valid, status, max(prev_inliers, ref_inliers),
                scale_fwd, scale_inv, prev_to_curr,
            )

        if status == "aligned":
            self.prev_features = features
            self.prev_thumbnail = thumbnail
            self.last_warp = warp

        raw_to_proc = affine_2x3_to_3x3(warp) @ scale_fwd
        return {
            "stabilized": cv2.warpAffine(
                resized, warp, (proc_w, proc_h), flags=cv2.INTER_LINEAR
            ),
            "resized": resized,
            "valid_mask": valid_mask,
            "alignment_status": status,
            "inlier_ratio": (
                ref_inliers if status == "aligned" else max(prev_inliers, ref_inliers)
            ),
            "valid_fraction": valid_fraction,
            "raw_to_proc": raw_to_proc,
            "proc_to_raw": invert_3x3(raw_to_proc),
            "resized_to_raw": scale_inv,
            "prev_to_curr": prev_to_curr,
        }

    @staticmethod
    def _scene_changed(previous, current):
        """Require a large appearance change as evidence in addition to failed matching."""
        if float(cv2.absdiff(previous, current).mean()) < 45:
            return False
        previous_hist = cv2.calcHist([previous], [0, 1, 2], None, [8] * 3, [0, 256] * 3)
        current_hist = cv2.calcHist([current], [0, 1, 2], None, [8] * 3, [0, 256] * 3)
        return cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA) >= 0.7
