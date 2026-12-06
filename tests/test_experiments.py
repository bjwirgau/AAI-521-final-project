"""Unit tests for reusable evaluation, ablation, and batch helpers."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.experiments import (
    evaluate_blob_stabilization_sweep,
    evaluate_occlusion_recovery,
    evaluate_watershed_trial,
    format_markdown_table,
    run_sequence_batch,
    run_tracking_ablations,
)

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
    """Verify Person 1, Person 2, and batch evaluation helpers on fixtures."""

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
            )
            self.assertEqual(batch["aggregate"]["sequences_run"], 2)
            self.assertEqual(batch["aggregate"]["total_frames"], 8)
            self.assertTrue(batch["csv_path"].is_file())
            self.assertTrue(batch["json_path"].is_file())
