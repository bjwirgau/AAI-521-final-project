"""Unit tests for reusable evaluation, ablation, and batch helpers."""

import io
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.experiments import (
    evaluate_blob_stabilization_sweep,
    evaluate_end_to_end_occlusion,
    evaluate_motion_support_ablation,
    evaluate_occlusion_recovery,
    evaluate_watershed_trial,
    format_markdown_table,
    plot_visdrone_eda,
    run_sequence_batch,
    run_tracking_ablations,
    summarize_visdrone_dataset,
)
from visdrone_tracking.ingestion import VisDroneDataset
from visdrone_tracking.pipeline import TrackingPipeline

from .fixtures import detection, write_images


class ConstantIdentifier:
    """Deterministic mock person detector returning one stationary person."""

    def __init__(self):
        self.stats = {"max_person_score": 0.9}

    def detect(self, raw):
        return [detection((20.0, 20.0, 20.0, 32.0), descriptor=[0.5, 0.5])]


def _write_synthetic_visdrone(root, seq_name="seq_a", num_frames=12, with_occ=True):
    """Create a tiny valid VisDrone-MOT dataset with an optional heavy occlusion."""
    dataset = Path(root) / "VisDrone_fixture"
    levels = tuple(40 + i * 5 for i in range(num_frames))
    write_images(dataset / "sequences" / seq_name, levels=levels)
    ann_path = dataset / "annotations" / f"{seq_name}.txt"
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for frame_num in range(1, num_frames + 1):
        occ = 2 if (with_occ and 5 <= frame_num <= 6) else 0
        lines.append(f"{frame_num},1,20,20,20,32,1,1,0,{occ}\n")
    ann_path.write_text("".join(lines), encoding="utf-8")
    return dataset


class ExperimentsTests(unittest.TestCase):
    """Verify tracking, blob, EDA, and batch evaluation helpers on fixtures."""

    def test_format_markdown_table(self):
        md = format_markdown_table(["Col A", "Col B"], [["x", 1], ["y", 2]])
        self.assertEqual(
            md.splitlines(),
            ["| Col A | Col B |", "| --- | --- |", "| x | 1 |", "| y | 2 |"],
        )

    def test_occlusion_recovery_recovers_synthetic_heavy_occlusion(self):
        with TemporaryDirectory() as tmp:
            dataset = _write_synthetic_visdrone(tmp, num_frames=10, with_occ=True)
            cfg = default_config(tmp)
            cfg.update(
                visdrone_root=str(dataset),
                visdrone_sequence="seq_a",
                jpg_fps=10.0,
                target_width=None,
                stabilize=False,
            )
            cfg["tracking"]["min_hits"] = 2
            cfg["tracking"]["max_lost_seconds"] = 1.0
            report = evaluate_occlusion_recovery(cfg, capture_storyboard=True)
            self.assertEqual(report["evaluable_events"], 1)
            self.assertEqual(report["recovered_events"], 1)
            self.assertEqual(report["recovery_rate"], 1.0)
            self.assertTrue(report["predicted_score_clean"])
            self.assertGreaterEqual(report["mean_inverse_iou"], 0.99)
            self.assertIsNotNone(report["storyboard"])
            self.assertEqual(len(report["storyboard"]["panels"]), 3)

    def test_tracking_ablations_returns_all_three_tables(self):
        with TemporaryDirectory() as tmp:
            dataset = _write_synthetic_visdrone(tmp, num_frames=6, with_occ=False)
            cfg = default_config(tmp)
            cfg.update(
                visdrone_root=str(dataset),
                visdrone_sequence="seq_a",
                jpg_fps=10.0,
                target_width=None,
            )
            cfg["tracking"]["min_hits"] = 2
            report = run_tracking_ablations(
                cfg,
                concealment_seconds=(0.5, 1.0),
                identifier=ConstantIdentifier(),
            )
            self.assertEqual(len(report["stabilization_ablation"]), 2)
            self.assertEqual(len(report["appearance_ablation"]), 2)
            self.assertEqual(len(report["concealment_sweep"]), 2)
            self.assertEqual(report["frames"], 6)

    def test_blob_stabilization_sweep_and_watershed_trial(self):
        with TemporaryDirectory() as tmp:
            dataset = _write_synthetic_visdrone(tmp, num_frames=6, with_occ=False)
            # Use textured frames so ORB stabilization aligns instead of cut-resetting.
            rng = np.random.default_rng(42)
            base_frame = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
            seq_dir = dataset / "sequences" / "seq_a"
            for idx in range(6):
                shifted = cv2.warpAffine(
                    base_frame,
                    np.float32([[1, 0, idx], [0, 1, 0]]),
                    (160, 120),
                )
                cv2.imwrite(str(seq_dir / f"{idx + 1:06d}.jpg"), shifted)
            cfg = default_config(tmp)
            cfg.update(
                visdrone_root=str(dataset),
                visdrone_sequence="seq_a",
                jpg_fps=10.0,
                target_width=None,
            )
            cfg["blob"]["warmup_frames"] = 2
            sweep = evaluate_blob_stabilization_sweep(
                cfg, kernels=(1, 3), min_areas=(15, 30)
            )
            self.assertEqual(sweep["scored_frames"], 4)
            self.assertEqual(len(sweep["sweep_rows"]), 8)
            self.assertIn("Stabilized", sweep["shadow_ablation"])

        # Synthetic merged dumbbell mask for watershed splitting check.
        mask = np.zeros((80, 120), dtype=np.uint8)
        cv2.circle(mask, (35, 40), 16, 255, -1)
        cv2.circle(mask, (72, 40), 16, 255, -1)
        cv2.rectangle(mask, (45, 36), (62, 44), 255, -1)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        merged_box = tuple(int(v) for v in stats[1, :4])
        gt_boxes = [(19, 24, 33, 33), (56, 24, 33, 33)]
        blob_cfg = {**default_config(".")["blob"], "min_area": 50, "max_area": 5000}
        trial = evaluate_watershed_trial(
            mask,
            [merged_box],
            gt_boxes,
            blob_cfg,
            core_fractions=(0.45, 0.65),
        )
        self.assertEqual(len(trial), 3)
        self.assertEqual(trial[0]["boxes"], 1)
        self.assertEqual(trial[1]["boxes"], 2)
        self.assertEqual(trial[1]["matched_gt"], 2)

    def test_sequence_batch_writes_csv_and_json_summaries(self):
        with TemporaryDirectory() as tmp:
            probe = cv2.VideoWriter(
                str(Path(tmp) / "probe.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 64),
            )
            ready = probe.isOpened()
            probe.release()
            if not ready:
                self.skipTest("OpenCV's mp4v encoder is unavailable")

            dataset = _write_synthetic_visdrone(tmp, seq_name="seq_a", num_frames=4)
            _write_synthetic_visdrone(tmp, seq_name="seq_b", num_frames=4)
            cfg = default_config(tmp)
            cfg.update(
                visdrone_root=str(dataset),
                jpg_fps=10.0,
                target_width=None,
                stabilize=False,
            )
            batch = run_sequence_batch(
                cfg,
                sequences=["seq_a", "seq_b"],
                identifier=ConstantIdentifier(),
                verbose=False,
            )
            self.assertEqual(batch["aggregate"]["sequences_run"], 2)
            self.assertEqual(batch["aggregate"]["total_frames"], 8)
            self.assertIn("pooled_mot", batch["aggregate"])
            self.assertNotIn(":\\", batch["rows"][0]["output_dir"])
            self.assertTrue(batch["csv_path"].is_file())
            self.assertTrue(batch["json_path"].is_file())

    def test_eda_summary_and_plot(self):
        with TemporaryDirectory() as tmp:
            dataset = _write_synthetic_visdrone(tmp, seq_name="seq_a", num_frames=6, with_occ=True)
            eda = summarize_visdrone_dataset(dataset, dev_sequences=("seq_a",), held_out_sequences=())
            self.assertEqual(eda["total_frames"], 6)
            self.assertEqual(eda["sequences"][0]["split"], "Dev")
            self.assertEqual(eda["sequences"][0]["unique_ped_ids"], 1)
            fig = plot_visdrone_eda(eda, show=False)
            self.assertIsNotNone(fig)

    def test_end_to_end_occlusion_motion_ablation_and_quiet_pipeline(self):
        with TemporaryDirectory() as tmp:
            probe = cv2.VideoWriter(
                str(Path(tmp) / "probe.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 64),
            )
            ready = probe.isOpened()
            probe.release()
            if not ready:
                self.skipTest("OpenCV's mp4v encoder is unavailable")

            dataset = _write_synthetic_visdrone(tmp, seq_name="seq_a", num_frames=8, with_occ=True)
            cfg = default_config(tmp)
            cfg.update(
                visdrone_root=str(dataset),
                visdrone_sequence="seq_a",
                jpg_fps=10.0,
                target_width=None,
                stabilize=False,
            )
            cfg["tracking"]["min_hits"] = 1
            cfg["blob"]["warmup_frames"] = 2

            class GappedIdentifier:
                def __init__(self):
                    self.n = 0
                    self.stats = {}

                def detect(self, raw):
                    self.n += 1
                    if 5 <= self.n <= 6:
                        self.stats = {"max_person_score": 0.0}
                        return []
                    self.stats = {"max_person_score": 0.4}
                    return [detection((20.0, 20.0, 20.0, 32.0), score=0.4, descriptor=[0.5, 0.5])]

            buf = io.StringIO()
            with redirect_stdout(buf):
                res = TrackingPipeline(cfg, identifier=GappedIdentifier()).run(verbose=False)
            self.assertEqual(buf.getvalue(), "")

            gt_rows = VisDroneDataset.load_annotations(dataset / "annotations" / "seq_a.txt")
            e2e = evaluate_end_to_end_occlusion(res["output_dir"], gt_rows, fps=10.0, min_gap_frames=2)
            self.assertEqual(e2e["labeled_heavy_occlusion"]["recovered_same_id"], 1)
            self.assertEqual(e2e["detector_dropout_gaps"]["same_gt_id"], 1)

            ablation = evaluate_motion_support_ablation(
                res["output_dir"], gt_rows, low_support_thresholds=(0.20, 0.60)
            )
            self.assertEqual(len(ablation), 2)
            # First 2 frames are warmup (never dropped even at 0.60).
            self.assertGreaterEqual(ablation[1]["kept_detections"], 2)
