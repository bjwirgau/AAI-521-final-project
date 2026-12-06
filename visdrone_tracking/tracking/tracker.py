"""Kalman track state, gated Hungarian assignment, and short-gap recovery."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_center, transform_box


class Track:
    """Single anonymous person track backed by a 4-state constant-velocity Kalman filter."""

    def __init__(self, track_id, det, fps, min_hits=3):
        """Initialize a tentative (or confirmed if ``min_hits <= 1``) track."""
        self.id = track_id
        self.box = tuple(det["bbox"])
        self.size_ema = np.array(self.box[2:], dtype=float)
        self.label = det["label"]
        self.category = det.get("category", 1)
        self.last_score = float(det["score"])
        self.raw_observation = det.get("raw_bbox")
        self.motion = det.get("motion", {})
        descriptor = det.get("descriptor")
        self.descriptor = (
            None if descriptor is None else np.asarray(descriptor, dtype=np.float32)
        )
        self.min_hits = min_hits
        self.hit_streak = 1
        self.hits = 1
        self.age = 1
        self.missed = 0
        self._confirmed = min_hits <= 1

        # Constant-velocity state vector: [cx, cy, vx, vy]^T; measurements: [cx, cy]^T.
        self.kf = cv2.KalmanFilter(4, 2)
        dt = 1.0 / float(fps)
        self.kf.transitionMatrix = np.float32(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        self.kf.measurementMatrix = np.float32([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.kf.processNoiseCov = np.diag([0.05, 0.05, 0.5, 0.5]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 100.0
        self.kf.statePost = np.r_[box_center(self.box), 0.0, 0.0].astype(
            np.float32
        ).reshape(4, 1)

    @property
    def confirmed(self):
        """Return True once the track reaches ``min_hits`` consecutive matches."""
        return self._confirmed

    @property
    def state(self):
        """Return ``'observed'``, ``'predicted'``, or ``'tentative'``."""
        if not self.confirmed:
            return "tentative"
        return "predicted" if self.missed else "observed"

    def remap(self, matrix):
        """Project Kalman state, covariances, size EMA, and box across a keyframe reset.

        Applies the affine Jacobian ``diag(A, A)`` to state and noise covariances
        so tracks remain continuous when stabilization re-anchors to a new keyframe.
        """
        mat = np.asarray(matrix, dtype=float)
        if not np.allclose(mat[2], [0.0, 0.0, 1.0]):
            raise ValueError("Track remapping requires an affine transform")

        linear = mat[:2, :2]
        jacobian = np.zeros((4, 4), dtype=float)
        jacobian[:2, :2] = linear
        jacobian[2:, 2:] = linear

        state = self.kf.statePost.astype(float).reshape(4)
        state[:2] = linear @ state[:2] + mat[:2, 2]
        state[2:] = linear @ state[2:]
        self.kf.statePost = state.astype(np.float32).reshape(4, 1)
        self.kf.statePre = self.kf.statePost.copy()
        self.kf.errorCovPost = (
            jacobian @ self.kf.errorCovPost @ jacobian.T
        ).astype(np.float32)
        self.kf.errorCovPre = self.kf.errorCovPost.copy()
        self.kf.processNoiseCov = (
            jacobian @ self.kf.processNoiseCov @ jacobian.T
        ).astype(np.float32)
        self.kf.measurementNoiseCov = (
            linear @ self.kf.measurementNoiseCov @ linear.T
        ).astype(np.float32)
        self.size_ema = np.abs(linear) @ self.size_ema
        self.box = transform_box(self.box, mat)

    def predict(self):
        """Advance the Kalman filter by one frame and mark the track unmeasured."""
        if self.missed:
            self.hit_streak = 0
        pred = self.kf.predict().reshape(-1)
        width, height = self.size_ema
        self.box = (
            float(pred[0] - width / 2.0),
            float(pred[1] - height / 2.0),
            float(width),
            float(height),
        )
        self.missed += 1
        self.age += 1
        self.raw_observation = None

    def update(self, det):
        """Correct the Kalman filter with a matched detection dictionary."""
        self.kf.correct(box_center(det["bbox"]).reshape(2, 1))
        self.box = tuple(det["bbox"])
        size = np.array(self.box[2:], dtype=float)
        # Ignore sudden partial-crop collapses when updating the smoothed size EMA.
        if np.all(size >= 0.6 * self.size_ema):
            self.size_ema = 0.8 * self.size_ema + 0.2 * size
        self.last_score = float(det["score"])
        self.raw_observation = det.get("raw_bbox")
        self.motion = det.get("motion", {})
        self.hits += 1
        self.hit_streak += 1
        self.missed = 0
        self._confirmed = self._confirmed or self.hit_streak >= self.min_hits
        if det.get("descriptor") is not None:
            self.descriptor = np.asarray(det["descriptor"], dtype=np.float32)


class MultiTracker:
    """Multi-object tracker with motion/appearance gating and Hungarian assignment."""

    def __init__(self, cfg, fps):
        """Configure track lifecycle limits, spatial gate, and appearance weighting."""
        self.cfg = cfg
        self.fps = fps
        self.max_lost_frames = round(fps * cfg["max_lost_seconds"])
        self.tracks = []
        self.next_id = 1

    def reset(self, reset_ids=False):
        """Clear active tracks (e.g., on a scene cut); optionally reset ID counter."""
        self.tracks = []
        if reset_ids:
            self.next_id = 1

    def remap_tracks(self, matrix):
        """Apply an affine keyframe-reset transform to every active track."""
        for track in self.tracks:
            track.remap(matrix)

    def _prune_expired(self):
        """Remove tracks whose consecutive misses exceed their lifecycle budget."""
        max_tentative = self.cfg["max_tentative_misses"]
        self.tracks = [
            track
            for track in self.tracks
            if track.missed <= (self.max_lost_frames if track.confirmed else max_tentative)
        ]

    def update(self, detections):
        """Predict existing tracks, associate new detections, and spawn new tracks."""
        # A track may reappear after at most max_lost_frames absent frames.
        self._prune_expired()
        for track in self.tracks:
            track.predict()

        large_cost = 1e6
        costs = np.full((len(self.tracks), len(detections)), large_cost)
        use_appearance = self.cfg["use_appearance"]
        appearance_gate = self.cfg["appearance_gate"]
        appearance_weight = self.cfg["appearance_weight"]

        for row_idx, track in enumerate(self.tracks):
            # Gradually widen the spatial search gate while a track coasts unseen.
            gate = self.cfg["gate_pixels"] * (1.0 + 0.04 * min(track.missed, 15))
            track_center = box_center(track.box)
            for col_idx, det in enumerate(detections):
                if track.category != det.get("category", 1):
                    continue
                dist = float(np.linalg.norm(track_center - box_center(det["bbox"])))
                if dist > gate:
                    continue
                cost_value = dist / gate
                if (
                    use_appearance
                    and track.descriptor is not None
                    and det.get("descriptor") is not None
                ):
                    app_dist = float(
                        cv2.compareHist(
                            track.descriptor,
                            np.asarray(det["descriptor"], dtype=np.float32),
                            cv2.HISTCMP_BHATTACHARYYA,
                        )
                    )
                    if app_dist > appearance_gate:
                        continue
                    cost_value = (
                        (1.0 - appearance_weight) * cost_value
                        + appearance_weight * app_dist
                    )
                costs[row_idx, col_idx] = cost_value

        matched_dets = set()
        if costs.size:
            row_indices, col_indices = linear_sum_assignment(costs)
            for row_idx, col_idx in zip(row_indices, col_indices):
                if costs[row_idx, col_idx] < large_cost:
                    self.tracks[row_idx].update(detections[col_idx])
                    matched_dets.add(col_idx)

        self._prune_expired()
        for col_idx, det in enumerate(detections):
            if col_idx not in matched_dets:
                self.tracks.append(
                    Track(self.next_id, det, self.fps, self.cfg["min_hits"])
                )
                self.next_id += 1
        return list(self.tracks)
