import unittest
from unittest.mock import patch

import cv2
import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.geometry import keyframe_canvas_transform
from visdrone_tracking.pipeline import project_detections
from visdrone_tracking.tracking import MultiTracker, Track, TrackingEvaluator
from visdrone_tracking.tracking.evaluation import (
    detection_counts,
    fp_category_breakdown,
    matched_pairs,
)

from .fixtures import detection, label


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {**default_config(".")["tracking"], "use_appearance": False,
                    "min_hits": 2, "max_lost_seconds": 0.2}

    def test_confirmation_short_occlusion_and_expiry(self):
        tracker = MultiTracker(self.cfg, fps=10)
        track = tracker.update([detection()])[0]
        self.assertEqual(track.state, "tentative")
        track = tracker.update([detection((13, 12, 20, 32))])[0]
        self.assertEqual(track.state, "observed")
        track_id = track.id
        self.assertEqual(tracker.update([])[0].state, "predicted")
        self.assertEqual(tracker.update([detection((14, 12, 20, 32))])[0].id, track_id)
        for _ in range(3):
            tracker.update([])
        self.assertNotEqual(tracker.update([detection()])[0].id, track_id)

    def test_scattered_hits_do_not_confirm_a_track(self):
        tracker = MultiTracker({**self.cfg, "min_hits": 3, "max_tentative_misses": 2}, fps=10)
        tracker.update([detection()])
        tracker.update([])
        for _ in range(2):
            self.assertFalse(tracker.update([detection()])[0].confirmed)
        self.assertTrue(tracker.update([detection()])[0].confirmed)

    def test_appearance_gate_rejects_a_different_person(self):
        tracker = MultiTracker({**self.cfg, "use_appearance": True}, fps=10)
        original = tracker.update([detection(descriptor=[1.0, 0.0])])[0]
        tracks = tracker.update([detection(descriptor=[0.0, 1.0])])
        self.assertEqual(len(tracks), 2)
        self.assertEqual(original.missed, 1)
        self.assertNotEqual(tracks[-1].id, original.id)

    def test_scene_cut_clears_tracks_but_preserves_id_sequence(self):
        tracker = MultiTracker(self.cfg, fps=10)
        original = tracker.update([detection()])[0]
        tracker.reset()
        self.assertEqual(tracker.tracks, [])
        following = tracker.update([detection()])[0]
        self.assertGreater(following.id, original.id)

    def test_keyframe_remap_updates_covariance_velocity_and_size(self):
        track = Track(1, detection(), fps=10, min_hits=1)
        track.kf.statePost[2:] = np.float32([[3], [4]])
        original_cov = track.kf.errorCovPost.copy()
        original_size = track.size_ema.copy()
        remap = np.array([[0.0, -2, 100], [2, 0, 5], [0, 0, 1]])
        prev = {"proc_to_raw": np.eye(3), "resized_to_raw": np.eye(3)}
        curr = {"raw_to_proc": np.eye(3), "resized_to_raw": np.eye(3), "prev_to_curr": remap}
        matrix = keyframe_canvas_transform(prev, curr)
        np.testing.assert_allclose(matrix, remap)
        track.remap(matrix)
        jacobian = np.zeros((4, 4))
        jacobian[:2, :2] = jacobian[2:, 2:] = remap[:2, :2]
        np.testing.assert_allclose(track.kf.errorCovPost, jacobian @ original_cov @ jacobian.T)
        np.testing.assert_allclose(track.kf.statePost[2:, 0], remap[:2, :2] @ [3, 4])
        track.predict()
        np.testing.assert_allclose(track.box[2:], np.abs(remap[:2, :2]) @ original_size)

    def test_rotated_prediction_and_inverse_keyframe_remap_preserve_box(self):
        matrix = np.eye(3)
        matrix[:2] = cv2.getRotationMatrix2D((50, 50), 15, 1)
        shape = (100, 100)
        original = detection((35, 30, 10, 30))
        det, = project_detections([original], {
            "raw_to_proc": matrix,
            "stabilized": np.zeros(shape),
            "valid_mask": np.full(shape, 255, dtype=np.uint8),
        }, 0.5)
        track = Track(1, det, fps=10, min_hits=1)
        track.predict()
        np.testing.assert_allclose(
            track.box_in_raw_frame(np.linalg.inv(matrix), shape), original["bbox"], atol=1e-5,
        )
        track.remap(np.linalg.inv(matrix))
        track.remap(matrix)
        track.predict()
        np.testing.assert_allclose(
            track.box_in_raw_frame(np.linalg.inv(matrix), shape), original["bbox"], atol=1e-5,
        )

    def test_descriptor_ema_blends_and_skips_collapsed_boxes(self):
        track = Track(
            1,
            detection((10, 10, 20, 40), descriptor=[1.0, 0.0]),
            fps=10,
            min_hits=1,
            descriptor_ema_alpha=0.2,
        )
        track.predict()
        track.update(detection((10, 10, 20, 40), descriptor=[0.0, 1.0]))
        np.testing.assert_allclose(track.descriptor, [0.8, 0.2], atol=1e-6)
        self.assertAlmostEqual(float(track.descriptor.sum()), 1.0, places=6)
        # Collapsed box (< 0.6 * size_ema) should not corrupt appearance memory.
        track.predict()
        track.update(detection((10, 10, 5, 10), descriptor=[0.0, 1.0]))
        np.testing.assert_allclose(track.descriptor, [0.8, 0.2], atol=1e-6)

    def test_staged_priority_gives_confirmed_track_first_choice(self):
        cfg = {**self.cfg, "min_hits": 2, "gate_pixels": 80.0, "iou_weight": 0.35}
        tracker = MultiTracker(cfg, fps=10)
        tracker.update([detection((10, 10, 20, 30))])
        confirmed = tracker.update([detection((10, 10, 20, 30))])[0]
        self.assertTrue(confirmed.confirmed)
        # Spawn a tentative track nearby, then supply only one detection.
        tracks = tracker.update([detection((10, 10, 20, 30)), detection((25, 10, 20, 30))])
        self.assertEqual(len(tracks), 2)
        after = tracker.update([detection((16, 10, 20, 30))])
        obs_ids = [t.id for t in after if t.state == "observed"]
        self.assertEqual(obs_ids, [confirmed.id])


class EvaluationTests(unittest.TestCase):
    def test_matching_maximizes_number_of_valid_pairs(self):
        with patch("visdrone_tracking.tracking.evaluation.box_iou", side_effect=[0.9, 0.51, 0.5, 0.49]):
            pairs = matched_pairs(["prediction A", "prediction B"], ["target A", "target B"])
        self.assertEqual(pairs, [(0, 1, 0.51), (1, 0, 0.5)])
        self.assertEqual(matched_pairs([], ["target"]), [])

    def test_ignore_and_visibility_rules(self):
        rows = [
            label(box=(10, 10, 10, 10)),
            label(box=(30, 30, 10, 10), occlusion=2),
            label(box=(100, 100, 200, 200), score=0, category=0),
            label(box=(340, 340, 10, 10), category=2),
        ]
        boxes = [(10, 10, 10, 10), (30, 30, 10, 10), (120, 120, 10, 10), (340, 340, 10, 10)]
        self.assertEqual(detection_counts(boxes, rows), {"tp": 2, "fp": 1, "fn": 0})
        self.assertEqual(detection_counts(boxes, rows, visible_only=True), {"tp": 1, "fp": 1, "fn": 0})

    def test_id_switches_and_scene_cut_reset(self):
        person = detection()
        evaluator = TrackingEvaluator([label(frame=i) for i in (1, 2, 3)])
        evaluator.observe(1, [person], [(1, person["bbox"])])
        evaluator.observe(2, [person], [(2, person["bbox"])])
        evaluator.reset_associations()
        evaluator.observe(3, [person], [(3, person["bbox"])])
        self.assertEqual(evaluator.summary()["diagnostic_id_switches"], 1)
        self.assertEqual(evaluator.summary()["diagnostic_id_matched_observations"], 3)
        self.assertEqual(evaluator.summary()["diagnostic_detection_all"]["recall"], 1.0)
        self.assertIsNone(TrackingEvaluator(None).summary()["diagnostic_detection_all"])

    def test_clear_mot_global_idf1_frag_mt_pt_ml_and_cat2_fp(self):
        # 2 GT trajectories across 4 frames:
        # GT 1: matched on frames 1, 3, 4 (missed on frame 2 -> 1 fragmentation, 75% -> PT)
        # GT 2: matched on frames 1, 2, 3, 4 (100% -> MT), with a track swap on frame 4.
        b1 = (10, 10, 20, 40)
        b2 = (100, 10, 20, 40)
        b_cat2 = (200, 10, 20, 40)
        b_bg = (300, 10, 20, 40)
        b_ign = (400, 10, 40, 40)
        annotations = []
        for f in (1, 2, 3, 4):
            annotations.append(label(frame=f, gt_id=1, box=b1))
            annotations.append(label(frame=f, gt_id=2, box=b2))
            annotations.append(label(frame=f, gt_id=90, box=b_cat2, category=2))
            annotations.append(label(frame=f, gt_id=0, box=b_ign, score=0, category=0))

        ev = TrackingEvaluator(annotations)
        ev.observe(1, [detection(b1), detection(b2), detection(b_cat2), detection(b_bg), detection(b_ign)],
                   [(10, b1), (20, b2), (99, b_ign)])
        ev.observe(2, [detection(b2)], [(20, b2)])
        ev.observe(3, [detection(b1), detection(b2)], [(10, b1), (20, b2)])
        ev.observe(4, [detection(b1), detection(b2)], [(10, b1), (30, b2), (40, b_bg)])

        summary = ev.summary()
        mot = summary["diagnostic_tracking_mot"]
        # GT=8, TP=7, FN=1, non-ignored FP=1 (ignored b_ign excluded!), IDSW=1
        self.assertEqual((mot["gt_total"], mot["track_tp"], mot["track_fn"], mot["track_fp"]), (8, 7, 1, 1))
        self.assertEqual(mot["id_switches"], 1)
        self.assertAlmostEqual(mot["mota"], 1.0 - (1 + 1 + 1) / 8.0)
        # Global Hungarian IDTP: GT1<->T10 (3) + GT2<->T20 (3) = 6; pred_total=8; IDF1=12/16=0.75
        self.assertEqual(mot["idtp"], 6)
        self.assertAlmostEqual(mot["idf1"], 0.75)
        self.assertEqual(mot["frag"], 1)
        self.assertEqual((mot["mt"], mot["pt"], mot["ml"]), (1, 1, 0))
        # Cat-2 FP breakdown on frame 1 raw detections (1 Cat-2 FP + 1 background FP).
        brk = summary["diagnostic_fp_breakdown"]
        self.assertEqual((brk["fp_cat2_people"], brk["fp_background"]), (1, 1))
        self.assertEqual(brk["fp_cat2_people"] + brk["fp_background"], summary["diagnostic_detection_all"]["fp"])
        self.assertEqual(fp_category_breakdown([b_cat2, b_bg], [r for r in annotations if r["frame"] == 1]),
                         {"fp_cat2_people": 1, "fp_background": 1})

    def test_mota_allows_negative_and_handles_zero_gt(self):
        ev_zero = TrackingEvaluator([])
        ev_zero.observe(1, [detection()], [(1, detection()["bbox"])])
        self.assertIsNone(ev_zero.summary()["diagnostic_tracking_mot"]["mota"])

        ev_neg = TrackingEvaluator([label(frame=1, gt_id=1, box=(10, 10, 20, 40))])
        ev_neg.observe(1, [], [(1, (100, 10, 20, 40)), (2, (200, 10, 20, 40))])
        self.assertLess(ev_neg.summary()["diagnostic_tracking_mot"]["mota"], 0.0)
