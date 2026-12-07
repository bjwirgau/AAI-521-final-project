"""Kalman track state, gated Hungarian assignment, and short-gap recovery."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_center, box_corners, box_iou, clip_box, enclosing_box, transform_points


class Track:
    """Single anonymous person track backed by a 4-state constant-velocity Kalman filter."""

    def __init__(self, track_id, det, fps, min_hits=3, descriptor_ema_alpha=0.20):
        """Initialize a tentative (or confirmed if ``min_hits <= 1``) track."""
        self.id = track_id # Save the unique identifier for the track.
        self.box = tuple(det["bbox"])

        # Store the initial bounding box for the track.
        self.corners = self._detection_corners(det)
        self._edges = self.corners[1:3] - self.corners[0]
        self.label = det["label"] # Store the label of the detected object.
        self.category = det.get("category", 1)  # Store the category of the detected object, defaulting to 1 if not provided.
        self.last_score = float(det["score"]) # Store the confidence score of the detection.
        self.raw_observation = det.get("raw_bbox") # Store the raw bounding box observation if available.
        self.motion = det.get("motion", {}) # Store the motion information if available.
        self.descriptor_ema_alpha = float(descriptor_ema_alpha) # Store the EMA alpha for the descriptor.
        descriptor = det.get("descriptor") # Get the descriptor from the detection.
        self.descriptor = self._normalize_descriptor(descriptor) # Normalize and store the descriptor.
        self.min_hits = min_hits

        # Initialize the track state variables for managing hits, misses, and confirmation status.
        self.hit_streak = 1 # Initialize the hit streak counter for consecutive successful matches.
        self.hits = 1   # Initialize the total number of successful matches for the track.
        self.age = 1    # Initialize the age of the track (number of frames since creation).
        self.missed = 0 # Initialize the missed detection counter.
        self._confirmed = min_hits <= 1     # Determine if the track is initially confirmed based on the minimum hits requirement.

        # Constant-velocity state vector: [cx, cy, vx, vy]^T; measurements: [cx, cy]^T.
        self.kf = cv2.KalmanFilter(4, 2)

        # Initialize the Kalman filter for constant-velocity tracking.
        dt = 1.0 / float(fps)
        self.kf.transitionMatrix = np.float32(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        self.kf.measurementMatrix = np.float32([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.kf.processNoiseCov = np.diag([0.05, 0.05, 0.5, 0.5]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 100.0
        self.kf.statePost = np.r_[self.corners.mean(axis=0), 0.0, 0.0].astype(
            np.float32
        ).reshape(4, 1)

    @staticmethod
    def _normalize_descriptor(descriptor):
        """Return an L1-normalized float32 histogram vector (or ``None``)."""
        if descriptor is None:
            return None

        # Convert the descriptor to a float32 array and normalize it to sum to 1.
        vec = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        total = float(vec.sum())
        if total > 0.0:
            vec = (vec / total).astype(np.float32)
        return vec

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

    @staticmethod
    def _detection_corners(det):
        if "corners" in det:
            return np.asarray(det["corners"], dtype=float)
        return box_corners(det["bbox"])

    @property
    def size_ema(self):
        """Return the enclosing width and height of the smoothed track geometry."""
        return np.abs(self._edges).sum(axis=0)

    def box_in_raw_frame(self, proc_to_raw, raw_shape):
        """Use the original observation or project predicted corners into the source."""
        if self.missed == 0 and self.raw_observation is not None:
            return clip_box(self.raw_observation, raw_shape)
        return enclosing_box(transform_points(self.corners, proc_to_raw), raw_shape)

    def remap(self, matrix):
        """Project Kalman state, covariances, size EMA, and box across a keyframe reset.

        Applies the affine Jacobian ``diag(A, A)`` to state and noise covariances
        so tracks remain continuous when stabilization re-anchors to a new keyframe.
        """
        mat = np.asarray(matrix, dtype=float)
        if not np.allclose(mat[2], [0.0, 0.0, 1.0]):
            raise ValueError("Track remapping requires an affine transform")

        # Extract the linear part of the affine transform and construct the Jacobian for the Kalman filter.
        linear = mat[:2, :2]
        jacobian = np.zeros((4, 4), dtype=float)
        jacobian[:2, :2] = linear
        jacobian[2:, 2:] = linear

        # Apply the affine transform to the Kalman filter state and covariances.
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

        # Apply the affine transform to the track's edges, corners, and bounding box.
        self._edges = self._edges @ linear.T
        self.corners = transform_points(self.corners, mat)
        self.box = enclosing_box(self.corners)

    def predict(self):
        """Advance the Kalman filter by one frame and mark the track unmeasured."""
        if self.missed:
            self.hit_streak = 0

        # Predict the next state using the Kalman filter.
        pred = self.kf.predict().reshape(-1)
        horizontal, vertical = self._edges / 2
        self.corners = pred[:2] + np.array([
            -horizontal - vertical, horizontal - vertical,
            -horizontal + vertical, horizontal + vertical,
        ])

        # Update the track's bounding box based on the predicted corners.
        self.box = enclosing_box(self.corners)
        self.missed += 1
        self.age += 1
        self.raw_observation = None # Clear the raw observation since the track was not updated this frame.

    def update(self, det):
        """Correct the Kalman filter with a matched detection dictionary."""

        # Extract the corners from the detection and correct the Kalman filter with the observed centroid.
        self.corners = self._detection_corners(det)
        self.kf.correct(self.corners.mean(axis=0).astype(np.float32).reshape(2, 1))
        self.box = tuple(det["bbox"]) # Update the track's bounding box with the detection's bbox.
        edges = self.corners[1:3] - self.corners[0] # Compute the edges of the detected corners.
        size = np.linalg.norm(edges, axis=1) # Compute the size of the detected edges.
        prior_size = np.linalg.norm(self._edges, axis=1) # Compute the size of the prior edges.
        # Ignore sudden partial-crop collapses when updating the smoothed size EMA.
        size_stable = bool(np.all((size > 0) & (size >= 0.6 * prior_size)))
        if size_stable:
            self._edges = edges * ((0.8 * prior_size + 0.2 * size) / size)[:, None] # Update the smoothed edges if size is stable.
        self.last_score = float(det["score"])
        self.raw_observation = det.get("raw_bbox")
        self.motion = det.get("motion", {})

        # Update the track's motion information and raw observation.
        self.hits += 1
        self.hit_streak += 1
        self.missed = 0
        self._confirmed = self._confirmed or self.hit_streak >= self.min_hits

        # Update the track's appearance descriptor using an exponential moving average if available.
        new_desc = self._normalize_descriptor(det.get("descriptor"))
        if new_desc is not None:
            if self.descriptor is None or self.descriptor.shape != new_desc.shape:
                self.descriptor = new_desc
            elif size_stable:
                alpha = self.descriptor_ema_alpha
                blended = (1.0 - alpha) * self.descriptor + alpha * new_desc
                self.descriptor = self._normalize_descriptor(blended)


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

    def _assign_stage(
        self, track_indices, det_indices, detections, *, local_only=False
    ):
        """Run gated Hungarian assignment for one priority tier of tracks."""
        if not track_indices or not det_indices:
            return set()

        large_cost = 1e6
        costs = np.full((len(track_indices), len(det_indices)), large_cost)
        use_appearance = self.cfg["use_appearance"]
        appearance_gate = self.cfg["appearance_gate"]
        appearance_weight = self.cfg["appearance_weight"]
        detection_centers = [
            Track._detection_corners(det).mean(axis=0) for det in detections
        ]

        iou_weight = float(self.cfg.get("iou_weight", 0.35))
        local_gate = 0.45 * float(self.cfg["gate_pixels"])

        # Iterate over each track and detection pair to compute the assignment cost matrix.
        for local_r, track_idx in enumerate(track_indices):

            # Retrieve the current track object for this row in the cost matrix.
            track = self.tracks[track_idx]

            # Gradually widen the spatial search gate while a track coasts unseen to allow for more flexibility in matching.
            gate = self.cfg["gate_pixels"] * (1.0 + 0.04 * min(track.missed, 15))
            track_center = box_center(track.box)
            
            # Blend IoU only in Stage 1 (local overlap tier); Stage 2 scores
            # unmatched active and coasting tracks on the same symmetric scale to maintain consistency.
            active_iou_w = iou_weight if local_only else 0.0

            # Iterate over each detection for the current track to compute the cost.
            for local_c, det_idx in enumerate(det_indices):

                # Retrieve the current detection object for this column in the cost matrix.
                det = detections[det_idx]
                if track.category != det.get("category", 1):
                    continue

                # Skip detections that do not match the track's category.
                dist = float(np.linalg.norm(track_center - detection_centers[det_idx]))
                if dist > gate:
                    continue

                # Compute the spatial distance between the track and detection centers.
                iou = box_iou(track.box, det["bbox"]) if (local_only or active_iou_w > 0.0) else 0.0

                # Compute the IoU between the track and detection boxes if applicable.
                if local_only and iou <= 0.0 and dist > local_gate:
                    continue

                dist_cost = dist / gate
                if active_iou_w > 0.0:
                    cost_value = (1.0 - active_iou_w) * dist_cost + active_iou_w * (
                        1.0 - iou
                    )
                else:
                    cost_value = dist_cost

                # Incorporate appearance information into the cost if available and applicable.
                if (
                    use_appearance
                    and track.descriptor is not None
                    and det.get("descriptor") is not None
                ):
                    # Normalize the detection descriptor and compute the appearance distance if valid.
                    det_desc = Track._normalize_descriptor(det["descriptor"])

                    # Ensure the detection descriptor is valid and matches the track descriptor shape before computing appearance distance.
                    if det_desc is not None and det_desc.shape == track.descriptor.shape:
                        app_dist = float(
                            cv2.compareHist(
                                track.descriptor,
                                det_desc,
                                cv2.HISTCMP_BHATTACHARYYA,
                            )
                        )
                        if app_dist > appearance_gate:
                            continue
                        cost_value = (
                            (1.0 - appearance_weight) * cost_value
                            + appearance_weight * app_dist
                        )

                # Assign the computed cost value to the corresponding position in the cost matrix.
                costs[local_r, local_c] = cost_value

        # Perform the linear sum assignment to find the optimal matching between tracks and detections.
        matched_dets = set()
        row_indices, col_indices = linear_sum_assignment(costs)
        for local_r, local_c in zip(row_indices, col_indices):

            # Only consider matches with a cost below the large_cost threshold.
            if costs[local_r, local_c] < large_cost:

                # Retrieve the global track and detection indices corresponding to the local cost matrix indices.
                track_idx = track_indices[local_r]
                det_idx = det_indices[local_c]
                self.tracks[track_idx].update(detections[det_idx])

                # Mark the detection as matched to prevent it from being assigned to another track.
                matched_dets.add(det_idx)
        return matched_dets

    def update(self, detections):
        """Predict existing tracks, associate in priority tiers, and spawn new tracks."""
        # A track may reappear after at most max_lost_frames absent frames.
        self._prune_expired()
        for track in self.tracks:
            track.predict()

        # Stage 1: match active confirmed tracks only to local/overlapping boxes
        # so missed tracks cannot steal detections across a crowd.
        # Stage 2: remaining unmatched confirmed tracks (active + coasting)
        # compete jointly on the full spatial gate.
        # Stage 3: tentative tracks match any still-unclaimed detections.
        remaining_dets = list(range(len(detections)))
        matched_dets = set()

        confirmed_active = [
            idx
            for idx, track in enumerate(self.tracks)
            if track.confirmed and track.missed <= 1
        ]

        # Stage 1: match active confirmed tracks only to local/overlapping boxes so missed tracks cannot steal detections across a crowd.
        if remaining_dets and confirmed_active:
            m1 = self._assign_stage(
                confirmed_active, remaining_dets, detections, local_only=True
            )
            matched_dets.update(m1)
            if m1:
                remaining_dets = [d for d in remaining_dets if d not in m1]

        confirmed_remaining = [
            idx
            for idx, track in enumerate(self.tracks)
            if track.confirmed and track.missed > 0
        ]

        # Stage 2: remaining unmatched confirmed tracks (active + coasting) compete jointly on the full spatial gate.
        if remaining_dets and confirmed_remaining:
            m2 = self._assign_stage(
                confirmed_remaining, remaining_dets, detections, local_only=False
            )
            matched_dets.update(m2)
            if m2:
                remaining_dets = [d for d in remaining_dets if d not in m2]

        tentative = [
            idx for idx, track in enumerate(self.tracks) if not track.confirmed
        ]
        if remaining_dets and tentative:
            # Stage 3: tentative tracks match any still-unclaimed detections.
            m3 = self._assign_stage(
                tentative, remaining_dets, detections, local_only=False
            )
            matched_dets.update(m3)

        # At this point, all detections have been either matched to existing tracks or are still unmatched.
        # Unmatched detections will be used to initialize new tracks below.
        self._prune_expired()
        ema_alpha = float(self.cfg.get("descriptor_ema_alpha", 0.20))
        for col_idx, det in enumerate(detections):
            if col_idx not in matched_dets:

                # Initialize a new track for the unmatched detection.
                self.tracks.append(
                    Track(
                        self.next_id,
                        det,
                        self.fps,
                        self.cfg["min_hits"],
                        descriptor_ema_alpha=ema_alpha,
                    )
                )
                self.next_id += 1
        return list(self.tracks)
