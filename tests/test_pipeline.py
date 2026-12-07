import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.diagnostics import render_person_detections
from visdrone_tracking.pipeline import TrackingPipeline
from visdrone_tracking.tracking import Track, TrackingExporter
from visdrone_tracking.tracking.viewer import annotated_playback_path

from .fixtures import detection, image_config, write_images


class FixtureIdentifier:
    """Controlled detections with a one-frame gap or an optional failure."""

    def __init__(self, fail_on=None):
        self.frame_count = 0
        self.fail_on = fail_on
        self.stats = {}

    def detect(self, raw):
        self.frame_count += 1
        if self.frame_count == self.fail_on:
            raise RuntimeError("fixture detector failure")
        if self.frame_count == 2:
            self.stats = {"max_person_score": 0.0}
            return []
        self.stats = {"max_person_score": 0.8}
        return [detection()]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TrackingExporterTests(unittest.TestCase):
    def test_pad_odd_frames_and_export_predicted_rows_with_placeholder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = Mock()
            source = np.zeros((61, 81, 3), dtype=np.uint8)
            packet = {
                "raw": source, "frame_idx": 0, "source_frame_num": 1, "time_s": 0.0, "fps": 10.0,
                "processed": {"proc_to_raw": np.eye(3), "alignment_status": "reference"},
            }
            track = Track(1, detection(), fps=10, min_hits=1)
            with patch("visdrone_tracking.tracking.export.cv2.VideoWriter", return_value=writer) as open_video:
                with TrackingExporter(root, "sample", export_predicted=True, preview_every=1) as exporter:
                    self.assertEqual(exporter.write_frame(packet, [track], 1), [(1, detection()["bbox"])])
                    track.predict()
                    packet.update(frame_idx=1, source_frame_num=2, time_s=0.1)
                    self.assertEqual(exporter.write_frame(packet, [track], 0), [])
            self.assertEqual(open_video.call_args.args[-1], (82, 62))
            self.assertEqual(writer.write.call_args.args[0].shape, (62, 82, 3))
            writer.release.assert_called_once()
            rows = read_csv(root / "tracks.csv")
            self.assertEqual(rows[1]["state"], "predicted")
            self.assertEqual(rows[1]["score"], "")
            predictions = (root / "sample.txt").read_text().splitlines()
            self.assertEqual(predictions[1].split(",")[6], "1.0")


class PipelineTests(unittest.TestCase):
    def require_video_encoder(self, root):
        probe = cv2.VideoWriter(str(root / "probe.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
        ready = probe.isOpened()
        probe.release()
        if not ready:
            self.skipTest("OpenCV's mp4v encoder is unavailable")

    def test_uncertain_registration_coasts_and_recovers_same_track(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.require_video_encoder(root)
            cfg = image_config(root, frames=(0, 0, 0, 0))
            cfg["stabilize"] = True
            cfg["tracking"]["min_hits"] = 1
            rng = np.random.default_rng(9)
            original = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
            moved = cv2.warpAffine(original, np.float32([[1, 0, 8], [0, 1, 5]]), (300, 200))
            blurred = cv2.GaussianBlur(moved, (41, 41), 0)
            for i, image in enumerate((original, moved, blurred, moved), 1):
                cv2.imwrite(str(Path(cfg["source"]) / f"{i:06d}.jpg"), image)
            identifier = Mock(model_path=None, stats={"max_person_score": 0.8})
            identifier.detect.return_value = [detection()]
            result = TrackingPipeline(cfg, identifier=identifier).run()
            out = result["output_dir"]
            counts = result["summary"]["crowd_counts"]
            self.assertEqual(counts["unique_confirmed_track_ids"], 1)
            self.assertIsNone(counts["unique_gt_pedestrian_ids"])
            self.assertIsNone(counts["per_frame_detection_count_mae"])
            rows = read_csv(out / "tracks.csv")
            self.assertEqual([r["alignment_status"] for r in rows],
                             ["reference", "aligned", "alignment_uncertain", "aligned"])
            self.assertEqual([r["state"] for r in rows],
                             ["observed", "observed", "predicted", "observed"])
            self.assertEqual({r["track_id"] for r in rows}, {"1"})
            frames = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(frames[1]["raw_to_proc"], frames[2]["raw_to_proc"])

    def test_labeled_clip_exports_in_original_coordinates_and_keeps_short_gap_id(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.require_video_encoder(root)
            cfg = default_config(root)
            dataset = root / "test_dataset"
            write_images(dataset / "sequences" / "fixture")
            annotation = dataset / "annotations" / "fixture.txt"
            annotation.parent.mkdir()
            annotation.write_text(
                "".join(f"{i},7,12,12,20,32,1,1,0,0\n" for i in range(1, 4)), encoding="utf-8",
            )
            cfg.update(visdrone_root=str(dataset), visdrone_sequence="fixture",
                       jpg_fps=10.0, target_width=80, stabilize=False)
            cfg["tracking"]["min_hits"] = 1
            cfg["ingestion"]["export_ground_truth_csv"] = True
            result = TrackingPipeline(cfg, identifier=FixtureIdentifier()).run()
            out, summary = result["output_dir"], result["summary"]
            self.assertEqual((summary["frames"], summary["detections"], summary["track_rows"]), (3, 2, 3))
            self.assertEqual(summary["diagnostic_detection_all"]["fn"], 1)
            self.assertEqual(summary["diagnostic_id_matched_observations"], 2)
            self.assertEqual(summary["diagnostic_id_switches"], 0)
            counts = summary["crowd_counts"]
            self.assertEqual(counts["unique_confirmed_track_ids"], 1)
            self.assertEqual(counts["unique_gt_pedestrian_ids"], 1)
            self.assertEqual(counts["unique_count_signed_error"], 0)
            self.assertEqual(counts["unique_count_absolute_error"], 0)
            self.assertEqual(counts["frames_with_ground_truth"], 3)
            self.assertAlmostEqual(counts["per_frame_detection_count_mae"], 1 / 3)
            self.assertAlmostEqual(counts["per_frame_detection_count_rmse"], (1 / 3) ** 0.5)
            rows = read_csv(out / "tracks.csv")
            self.assertEqual([r["state"] for r in rows], ["observed", "predicted", "observed"])
            self.assertEqual({r["track_id"] for r in rows}, {"1"})
            self.assertEqual(rows[0]["x"], "6.0")
            self.assertEqual(rows[0]["raw_x"], "12.0")
            self.assertEqual(rows[1]["score"], "")
            mot = (out / "fixture.txt").read_text().splitlines()
            self.assertEqual([line.split(",")[0] for line in mot], ["1", "3"])
            self.assertEqual(read_csv(out / "ground_truth.csv")[0]["gt_id"], "7")
            frame_rows = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(len(frame_rows), 3)
            self.assertEqual(frame_rows[0]["detector_stats"]["after_valid_mask"], 1)
            self.assertNotIn("descriptor", frame_rows[0]["detections"][0])
            chart = render_person_detections(out, show=False, save=False)
            count_line, truth_line = chart.axes[0].lines
            self.assertEqual(list(count_line.get_xdata()), [1, 2, 3])
            self.assertEqual(list(count_line.get_ydata()), [1, 0, 1])
            self.assertEqual(list(truth_line.get_ydata()), [1, 1, 1])
            for name in ("annotated.mp4", "ingestion_diagnostics.png", "blob_diagnostics.png",
                         "summary.json", "run_config.json", "person_detections_per_frame.png"):
                self.assertGreater((out / name).stat().st_size, 0)

    def test_detector_error_marks_partial_run_and_closes_manifest_and_frames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.require_video_encoder(root)
            cfg = image_config(root)
            with self.assertRaisesRegex(RuntimeError, "fixture detector failure"):
                TrackingPipeline(cfg, identifier=FixtureIdentifier(fail_on=2)).run()
            out, = Path(cfg["output_root"]).iterdir()
            self.assertIn("Run failed", (out / "INCOMPLETE.txt").read_text())
            self.assertFalse(json.loads((out / "manifest.json").read_text())["complete"])
            self.assertEqual(len((out / "frames.jsonl").read_text().splitlines()), 2)
            self.assertFalse((out / "summary.json").exists())

    def test_playback_preserves_all_frames_and_fps(self):
        with TemporaryDirectory() as tmp:
            self.require_video_encoder(Path(tmp))
            levels = (40, 70, 100, 130, 160)
            cfg = image_config(tmp, frames=levels)
            result = TrackingPipeline(cfg, identifier=FixtureIdentifier()).run()
            playback = annotated_playback_path(result["output_dir"])
            capture = cv2.VideoCapture(str(playback))
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), result["summary"]["fps"])
                for level in levels:
                    valid, frame = capture.read()
                    self.assertTrue(valid)
                    self.assertAlmostEqual(np.median(frame[-20:, -20:]), level, delta=5)
                self.assertFalse(capture.read()[0])
            finally:
                capture.release()

    def test_missing_source_is_detected_before_model_preparation(self):
        with TemporaryDirectory() as tmp:
            cfg = image_config(tmp)
            cfg["source"] = str(Path(tmp) / "missing")
            with patch("visdrone_tracking.pipeline.ModelPreparer") as prepare:
                with self.assertRaises(FileNotFoundError):
                    TrackingPipeline(cfg).run()
            prepare.assert_not_called()
