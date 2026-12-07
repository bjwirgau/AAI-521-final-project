import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from visdrone_tracking.config import (
    default_config,
    portable_path,
    sanitize_config_paths,
    validate_config,
)
from visdrone_tracking.diagnostics import IngestionDiagnostics
from visdrone_tracking.geometry import transform_box
from visdrone_tracking.ingestion import CameraMotionPreprocessor, FrameSource, IngestionSession, VisDroneDataset
from visdrone_tracking.ingestion.sources import list_sorted_jpgs

from .fixtures import image_config, write_images


class ConfigTests(unittest.TestCase):
    def test_defaults_can_be_validated_and_serialized(self):
        cfg = default_config("project")
        self.assertIs(validate_config(cfg), cfg)
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        cfg["blob"]["min_area"] = 999
        self.assertEqual(default_config("project")["blob"]["min_area"], 30)

    def test_invalid_settings_are_rejected(self):
        for override in ({"jpg_fps": 0}, {"max_frames": -1}, {"target_width": 0},
                         {"max_frames": True}, {"mode": "unknown"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate_config({**default_config("."), **override})
        cfg = default_config(".")
        cfg["ingestion"]["cache_frames"] = "invalid"
        with self.assertRaisesRegex(ValueError, "cache_frames"):
            validate_config(cfg)

    def test_portable_path_and_config_sanitization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inner = root / "outputs" / "run_a"
            self.assertEqual(portable_path(inner, root=root), "outputs/run_a")
            self.assertTrue(portable_path(root / "x", root=Path.cwd()).startswith("<temp>"))
            cfg = default_config(root)
            orig_root = cfg["visdrone_root"]
            sanitized = sanitize_config_paths(cfg, root=root)
            self.assertEqual(cfg["visdrone_root"], orig_root)
            self.assertEqual(sanitized["visdrone_root"], "data/raw/VisDrone2019-MOT-val")
            self.assertEqual(sanitized["detector"]["weights"], "models/yolov8s.pt")
            self.assertNotIn("\\", sanitized["output_root"])


class FrameSourceTests(unittest.TestCase):
    def test_natural_order_respects_frame_limit_and_timestamps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = image_config(root)
            images = write_images(
                root / "shuffled", (100, 70, 40), names=("frame_10.jpg", "frame_2.jpg", "frame_1.JPG"),
            )
            stream, rows, meta = FrameSource({**cfg, "source": str(images), "max_frames": 2}).open()
            frames = list(stream)
            self.assertIsNone(rows)
            self.assertTrue(meta["fps_is_assumed"])
            self.assertEqual([frame[4] for frame in frames], ["frame_1.JPG", "frame_2.jpg"])
            self.assertEqual([int(frame[5][0, 0, 0]) for frame in frames], [40, 70])
            self.assertEqual([frame[:3] for frame in frames], [(0, 1, 0.0), (1, 2, 0.1)])

    def test_visdrone_selects_sequence_and_bounds_labels_to_frame_cap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = default_config(root)
            train = root / "MOT"
            write_images(train / "sequences" / "sequence10")
            selected = write_images(train / "sequences" / "sequence2")
            annotation = train / "annotations" / "sequence2.txt"
            annotation.parent.mkdir()
            annotation.write_text("1,7,12,12,20,32,1,1,0,0\n3,8,12,12,20,32,1,1,0,2\n", encoding="utf-8")
            dataset = VisDroneDataset(train)
            self.assertEqual(dataset.resolve()[0], selected)
            inventory = dataset.audit()
            self.assertEqual([entry["sequence"] for entry in inventory], ["sequence2", "sequence10"])
            self.assertEqual(inventory[0]["heavy_occlusion_rows"], 1)
            cfg.update(visdrone_root=str(train), visdrone_sequence=None, max_frames=2)
            frames, gt, metadata = FrameSource(cfg).open()
            self.assertEqual([entry[1] for entry in frames], [1, 2])
            self.assertEqual([row["gt_id"] for row in gt], [7])
            self.assertEqual(metadata["sequence_name"], "sequence2")

    def test_visdrone_rejects_missing_frames_and_malformed_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_images(root / "sequences" / "gap", (40, 70), names=("000001.jpg", "000003.jpg"))
            with self.assertRaisesRegex(ValueError, "contiguous 1-based"):
                VisDroneDataset(root).resolve()
            path = root / "bad.txt"
            for row in ("1,2", "1,7,0,0,0,10,1,1,0,0", "1,7,NaN,0,4,10,1,1,0,0"):
                with self.subTest(row=row):
                    path.write_text(row, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        VisDroneDataset.load_annotations(path)

    def test_missing_and_corrupt_inputs_fail_clearly(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = image_config(root)
            with self.assertRaises(FileNotFoundError):
                list_sorted_jpgs(root / "missing")
            with self.assertRaises(FileNotFoundError):
                FrameSource({**cfg, "mode": "video", "source": str(root / "missing.mp4")}).open()
            bad = root / "corrupt"
            bad.mkdir()
            (bad / "1.jpg").write_bytes(b"not a JPEG")
            frames, _, _ = FrameSource({**cfg, "source": str(bad)}).open()
            with self.assertRaisesRegex(ValueError, "Unreadable image"):
                next(frames)

    def test_video_matches_image_timing_and_frame_content(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = image_config(root)
            path = root / "fixture.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
            if not writer.isOpened():
                writer.release()
                self.skipTest("OpenCV's mp4v encoder is unavailable")
            try:
                for image in list_sorted_jpgs(cfg["source"]):
                    writer.write(cv2.imread(str(image)))
            finally:
                writer.release()
            jpg, _, _ = FrameSource(cfg).open()
            video, _, meta = FrameSource({**cfg, "mode": "video", "source": str(path)}).open()
            jpg_frames, video_frames = list(jpg), list(video)
            self.assertEqual(len(video_frames), 3)
            self.assertFalse(meta["fps_is_assumed"])
            for a, b in zip(jpg_frames, video_frames, strict=True):
                self.assertEqual(a[:3], b[:3])
                self.assertEqual(a[5].shape, b[5].shape)
                self.assertAlmostEqual(float(a[5].mean()), float(b[5].mean()), delta=5)


class PreprocessingTests(unittest.TestCase):
    def test_resize_emits_inverse_transform_and_binary_mask(self):
        cfg = {**default_config("."), "target_width": 80, "stabilize": False}
        prep = CameraMotionPreprocessor(cfg)
        result = prep.process(np.zeros((120, 160, 3), np.uint8))
        self.assertEqual(result["stabilized"].shape, (60, 80, 3))
        self.assertEqual(result["alignment_status"], "disabled")
        self.assertTrue((result["valid_mask"] == 255).all())
        np.testing.assert_allclose(result["proc_to_raw"] @ result["raw_to_proc"], np.eye(3))
        self.assertEqual(transform_box((20, 30, 40, 10), result["raw_to_proc"]), (10, 15, 20, 5))
        with self.assertRaisesRegex(ValueError, "dimensions changed"):
            prep.process(np.zeros((100, 160, 3), np.uint8))

    def test_orb_aligns_real_translation_and_resets_on_featureless_cut(self):
        prep = CameraMotionPreprocessor({**default_config("."), "target_width": None})
        rng = np.random.default_rng(9)
        original = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
        moved = cv2.warpAffine(original, np.float32([[1, 0, 8], [0, 1, 5]]), (300, 200))
        self.assertEqual(prep.process(original)["alignment_status"], "reference")
        aligned = prep.process(moved)
        self.assertEqual(aligned["alignment_status"], "aligned")
        np.testing.assert_allclose(aligned["prev_to_curr"][:2, 2], [8, 5], atol=1)
        self.assertLess(aligned["valid_fraction"], 1.0)
        cut = prep.process(np.zeros_like(original))
        self.assertEqual(cut["alignment_status"], "cut_reset")
        self.assertTrue((cut["valid_mask"] == 255).all())

    def test_low_reference_overlap_resets_keyframe(self):
        prep = CameraMotionPreprocessor({**default_config("."), "target_width": None})
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        prep.process(image)
        unit = np.float32([[1, 0, 0], [0, 1, 0]])
        shifted = np.float32([[1, 0, 100], [0, 1, 0]])
        with patch.object(prep, "_match_affine", side_effect=[(unit, 1.0, 20), (shifted, 1.0, 20)]):
            result = prep.process(image)
        self.assertEqual(result["alignment_status"], "keyframe_reset")
        self.assertEqual(result["valid_fraction"], 1.0)

    def test_warp_consistency_guard_uses_bounded_fallback_then_resets(self):
        cfg = {
            **default_config("."),
            "target_width": None,
            "max_warp_drift_px": 15.0,
            "max_warp_fallback_frames": 1,
        }
        prep = CameraMotionPreprocessor(cfg)
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        prep.process(image)
        unit = np.float32([[1, 0, 0], [0, 1, 0]])
        snap = np.float32([[1, 0, 40], [0, 1, 0]])  # valid_fraction=0.90 >= 0.70, drift=40 > 15
        with patch.object(prep, "_match_affine", side_effect=[(unit, 1.0, 20), (snap, 1.0, 20)]):
            fb = prep.process(image)
        self.assertEqual(fb["alignment_status"], "aligned")
        np.testing.assert_allclose(fb["raw_to_proc"][:2, 2], [0.0, 0.0], atol=1e-6)
        with patch.object(prep, "_match_affine", side_effect=[(unit, 1.0, 20), (snap, 1.0, 20)]):
            reset = prep.process(image)
        self.assertEqual(reset["alignment_status"], "keyframe_reset")


class IngestionTests(unittest.TestCase):
    def test_cache_policies_metadata_and_mask_aware_means(self):
        with TemporaryDirectory() as tmp:
            cfg = image_config(tmp)
            for policy, expected in (("none", 0), ("sampled", 2), ("all", 3)):
                with self.subTest(policy=policy):
                    cfg["ingestion"]["cache_frames"] = policy
                    with IngestionSession(cfg) as session:
                        for packet in session:
                            packet["record"]["test_enrichment"] = "present"
                    self.assertTrue(session.manifest["complete"])
                    self.assertEqual((session.num_frames, session.seg_count), (3, 2))
                    self.assertEqual((session.cache_count, len(session.samples)), (expected, 2))
                    rows = [json.loads(s) for s in (session.out_dir / "frames.jsonl").read_text().splitlines()]
                    self.assertTrue(all(row["test_enrichment"] == "present" for row in rows))
                    self.assertEqual(sum(row["cache_file"] is not None for row in rows), expected)
                    if expected:
                        cache_path = session.out_dir / next(row["cache_file"] for row in rows if row["cache_file"])
                        with np.load(cache_path, allow_pickle=False) as arrays:
                            self.assertEqual(set(arrays.files), {"resized", "stabilized", "valid_mask"})
                    self.assertEqual(IngestionDiagnostics(session).verify()["metadata_rows"], 3)
            session.seg_stab_sum = np.array([[[100.0] * 3, [0.0] * 3]])
            session.seg_valid_count = np.array([[1.0, 0.0]])
            session.seg_raw_sum = np.zeros((1, 2, 3))
            _, mean = session.temporal_means()
            np.testing.assert_array_equal(mean, [[[100, 100, 100], [0, 0, 0]]])

    def test_partial_ingestion_writes_incomplete_manifest_and_last_yielded_row(self):
        with TemporaryDirectory() as tmp:
            with IngestionSession(image_config(tmp)) as session:
                next(session)
            self.assertFalse(session.manifest["complete"])
            self.assertTrue((session.out_dir / "INCOMPLETE.txt").is_file())
            self.assertEqual(len((session.out_dir / "frames.jsonl").read_text().splitlines()), 1)
