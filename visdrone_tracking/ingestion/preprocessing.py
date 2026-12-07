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
        self.prev_warp = np.eye(3, dtype=np.float64)
        self.fallback_streak = 0

    @staticmethod
    def _affine_scale(matrix_2x3):
        """Return the isotropic similarity scale factor of a 2x3 affine matrix."""
        return float(np.hypot(matrix_2x3[0, 0], matrix_2x3[1, 0]))

    @staticmethod
    def _max_corner_drift(warp_3x3, prev_to_curr, prev_warp, proc_w, proc_h):
        """Measure max corner discrepancy (px) between keyframe warp and frame motion."""
        corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [float(proc_w), 0.0, 1.0],
                [0.0, float(proc_h), 1.0],
                [float(proc_w), float(proc_h), 1.0],
            ],
            dtype=np.float64,
        )
        expected = (prev_warp @ corners.T)[:2]
        actual = ((warp_3x3 @ prev_to_curr) @ corners.T)[:2]
        return float(np.max(np.linalg.norm(actual - expected, axis=0)))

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

    def _try_fallback_warp(self, resized, full_valid, prev_to_curr, min_scale, max_scale):
        """Bridge brief keyframe-RANSAC glitches with bounded frame-to-frame chaining."""
        max_fallback = int(self.cfg.get("max_warp_fallback_frames", 8))
        if (
            self.fallback_streak >= max_fallback
            or abs(float(np.linalg.det(prev_to_curr[:2, :2]))) <= 1e-6
        ):
            return None
        fb_warp = self.prev_warp @ invert_3x3(prev_to_curr)
        fb_affine = fb_warp[:2, :]
        fb_scale = self._affine_scale(fb_affine)
        if not min_scale <= fb_scale <= max_scale:
            return None
        proc_h, proc_w = resized.shape[:2]
        fb_valid = cv2.warpAffine(
            full_valid, fb_affine, (proc_w, proc_h), flags=cv2.INTER_NEAREST
        )
        fb_frac = float(np.mean(fb_valid > 0))
        if fb_frac < float(self.cfg["min_valid_fraction"]):
            return None
        fb_stab = cv2.warpAffine(
            resized, fb_affine, (proc_w, proc_h), flags=cv2.INTER_LINEAR
        )
        self.fallback_streak += 1
        return fb_stab, fb_valid, fb_frac, fb_warp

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
            return self._unwarped_packet(
                resized, full_valid, "reference", 1.0, scale_fwd, scale_inv, identity
            )

        min_scale = float(self.cfg.get("min_alignment_scale", 0.85))
        max_scale = float(self.cfg.get("max_alignment_scale", 1.15))
        min_inliers = self.cfg["min_inlier_ratio"]
        prev_affine, prev_inliers, _ = self._match_affine(*self.prev_features, *features)
        ref_affine, ref_inliers, _ = self._match_affine(*features, *self.ref_features)
        prev_ok = (
            prev_affine is not None and prev_inliers >= min_inliers
            and min_scale <= self._affine_scale(prev_affine) <= max_scale
        )
        ref_matched = ref_affine is not None and ref_inliers >= min_inliers
        ref_ok = ref_matched and min_scale <= self._affine_scale(ref_affine) <= max_scale
        warp = self.prev_warp
        prev_to_curr = identity
        status = "aligned"

        if prev_ok:
            prev_to_curr = affine_2x3_to_3x3(prev_affine)
            if np.linalg.norm(prev_affine[:, 2]) > self.cfg["max_frame_jump_px"]:
                status = "keyframe_reset"
        elif ref_ok:
            prev_to_curr = invert_3x3(affine_2x3_to_3x3(ref_affine)) @ self.prev_warp
        elif self._scene_changed(self.prev_thumbnail, thumbnail):
            status = "cut_reset"
        elif len(self.prev_features[0]) < self.cfg["min_matches"] <= len(keypoints):
            # The initial reference was featureless, so there is no usable motion link.
            status = "keyframe_reset"
        else:
            status = "alignment_uncertain"

        fallback = None
        if status == "aligned":
            if ref_matched:
                warp = affine_2x3_to_3x3(ref_affine)
                valid_mask = cv2.warpAffine(
                    full_valid, warp[:2], (proc_w, proc_h), flags=cv2.INTER_NEAREST
                )
                valid_fraction = float(np.mean(valid_mask > 0))
                if valid_fraction < self.cfg["min_valid_fraction"]:
                    status = "keyframe_reset"
                elif ref_ok and self._max_corner_drift(
                    warp, prev_to_curr, self.prev_warp, proc_w, proc_h
                ) <= self.cfg.get("max_warp_drift_px", 45.0):
                    self.fallback_streak = 0
                else:
                    ref_ok = False
            if status == "aligned" and not ref_ok:
                fallback = self._try_fallback_warp(
                    resized, full_valid, prev_to_curr, min_scale, max_scale
                )
                if fallback is None:
                    status = "keyframe_reset"

        if status in ("cut_reset", "keyframe_reset"):
            self.ref_features = self.prev_features = features
            self.prev_thumbnail = thumbnail
            self.prev_warp = identity
            self.fallback_streak = 0
            return self._unwarped_packet(
                resized, full_valid, status, max(prev_inliers, ref_inliers),
                scale_fwd, scale_inv, prev_to_curr,
            )

        if fallback is not None:
            stabilized, valid_mask, valid_fraction, warp = fallback
        else:
            if status == "alignment_uncertain":
                # Preserve the last reliable canvas and retry from its feature set.
                valid_mask = cv2.warpAffine(
                    full_valid, warp[:2], (proc_w, proc_h), flags=cv2.INTER_NEAREST
                )
                valid_fraction = float(np.mean(valid_mask > 0))
            stabilized = cv2.warpAffine(
                resized, warp[:2], (proc_w, proc_h), flags=cv2.INTER_LINEAR
            )

        if status == "aligned":
            self.prev_features = features
            self.prev_thumbnail = thumbnail
            self.prev_warp = warp

        raw_to_proc = warp @ scale_fwd
        return {
            "stabilized": stabilized,
            "resized": resized,
            "valid_mask": valid_mask,
            "alignment_status": status,
            "inlier_ratio": ref_inliers if status == "aligned" else max(prev_inliers, ref_inliers),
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
