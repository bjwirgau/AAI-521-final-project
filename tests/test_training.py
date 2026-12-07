"""Unit tests for VisDrone-DET conversion, split hygiene, calibration, and comparison."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.experiments import (
    DEFAULT_DEV_SEQUENCES,
    DEFAULT_HELD_OUT_SEQUENCES,
)
from visdrone_tracking.training import (
    assert_no_mot_val_leakage,
    build_finetuned_config,
    build_model_characteristics_rows,
    build_model_comparison_rows,
    convert_visdrone_det_annotation_lines,
    parse_ultralytics_results_csv,
    plot_dev_pr_curve,
    plot_model_comparison,
    plot_training_curves,
    prepare_visdrone_det_dataset,
    sanitize_ultralytics_args_yaml,
    score_confidence_grid_from_cache,
    sweep_dev_confidence_thresholds,
)

from .fixtures import detection, write_images


def _write_synthetic_det_split(root, split="train"):
    """Create a tiny extracted VisDrone2019-DET-{split} directory."""
    raw_dir = Path(root) / f"VisDrone2019-DET-{split}"
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    img = np.full((100, 200, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "0000001_00001_d_0000001.jpg"), img)
    (ann_dir / "0000001_00001_d_0000001.txt").write_text(
        "\n".join(
            [
                "10,20,40,60,1,1,0,0",   # pedestrian -> cls 0
                "50,10,30,40,1,2,0,0",   # people -> cls 1
                "100,20,50,30,1,4,0,0",  # car -> cls 3
                "0,0,20,20,0,1,0,0",     # score=0 -> ignored
                "0,0,20,20,1,0,0,0",     # cat=0 -> ignored region
                "0,0,20,20,1,11,0,0",    # cat=11 -> others
                "-10,90,30,30,1,1,0,0",  # clipped to [0,20] x [90,100]
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return raw_dir


class TrainingPipelineTests(unittest.TestCase):
    """Verify VisDrone-DET conversion, leakage guards, Dev calibration, and plots."""

    def test_convert_visdrone_det_10_class_and_2_class(self):
        lines = [
            "10,20,40,60,1,1,0,0",    # pedestrian -> 0
            "50,10,30,40,1,2,0,0",    # people -> 1
            "100,20,50,30,1,4,0,0",   # car -> 3
            "0,0,10,10,0,1,0,0",      # score=0 -> ignored
            "0,0,10,10,1,0,0,0",      # cat=0 -> ignored
            "0,0,10,10,1,11,0,0",     # cat=11 -> other
            "195,95,20,20,1,1,0,0",   # clipped to 5x5 inside 200x100
            "210,110,10,10,1,1,0,0",  # completely out of bounds -> degenerate
            "bad,line",               # malformed
        ]

        yolo_10, stats_10 = convert_visdrone_det_annotation_lines(
            lines, 200, 100, two_class_only=False
        )
        self.assertEqual(stats_10["kept"], 4)
        self.assertEqual(stats_10["skipped_ignored"], 2)
        self.assertEqual(stats_10["skipped_other_class"], 1)
        self.assertEqual(stats_10["skipped_degenerate"], 1)
        self.assertEqual(stats_10["skipped_malformed"], 1)
        self.assertEqual(stats_10["class_counts"], {0: 2, 1: 1, 3: 1})
        self.assertEqual(yolo_10[0], "0 0.150000 0.500000 0.200000 0.600000")
        self.assertEqual(yolo_10[3], "0 0.987500 0.975000 0.025000 0.050000")

        yolo_2, stats_2 = convert_visdrone_det_annotation_lines(
            lines, 200, 100, two_class_only=True
        )
        self.assertEqual(stats_2["kept"], 3)
        self.assertEqual(stats_2["skipped_other_class"], 2)  # car + cat 11
        self.assertEqual(stats_2["class_counts"], {0: 2, 1: 1})
        self.assertEqual(len(yolo_2), 3)

    def test_assert_no_mot_val_leakage_blocks_overlap(self):
        with TemporaryDirectory() as tmp:
            mot_val = Path(tmp) / "VisDrone2019-MOT-val"
            (mot_val / "sequences" / "uav0000086_00000_v").mkdir(parents=True)
            det_img = Path(tmp) / "VisDrone2019-DET" / "images" / "train" / "0000001_00001_d_0000001.jpg"
            det_img.parent.mkdir(parents=True)
            det_img.write_bytes(b"")

            # Clean DET image passes.
            assert_no_mot_val_leakage([det_img], mot_val)

            # Image inside MOT-val directory fails.
            leaked_dir_img = mot_val / "sequences" / "uav0000086_00000_v" / "0000001.jpg"
            leaked_dir_img.write_bytes(b"")
            with self.assertRaises(ValueError):
                assert_no_mot_val_leakage([leaked_dir_img], mot_val)

            # Image outside MOT-val whose filename references a Held-Out sequence fails.
            leaked_name = det_img.parent / f"{DEFAULT_HELD_OUT_SEQUENCES[0]}_00001.jpg"
            leaked_name.write_bytes(b"")
            with self.assertRaises(ValueError):
                assert_no_mot_val_leakage([leaked_name], mot_val)

    def test_prepare_visdrone_det_dataset_converts_and_reuses(self):
        with TemporaryDirectory() as tmp:
            det_root = Path(tmp) / "VisDrone2019-DET"
            mot_val = Path(tmp) / "VisDrone2019-MOT-val"
            mot_val.mkdir()
            _write_synthetic_det_split(det_root, "train")
            _write_synthetic_det_split(det_root, "val")

            prep = prepare_visdrone_det_dataset(
                det_root,
                splits=("train", "val"),
                download=False,
                mot_val_root=mot_val,
                project_root=tmp,
                verbose=False,
            )
            self.assertEqual(prep["num_classes"], 10)
            self.assertTrue(prep["mot_val_leakage_checked"])
            self.assertEqual(prep["splits"]["train"]["images"], 1)
            self.assertEqual(prep["splits"]["train"]["boxes_kept"], 4)
            self.assertTrue(prep["yaml_path"].is_file())
            self.assertFalse((det_root / "VisDrone2019-DET-train").exists())
            self.assertNotIn(":\\", prep["yaml_portable"])

            # Second call reuses existing converted structure without raw dirs.
            prep_reuse = prepare_visdrone_det_dataset(
                det_root,
                splits=("train", "val"),
                download=False,
                mot_val_root=mot_val,
                project_root=tmp,
                verbose=False,
            )
            self.assertTrue(prep_reuse["splits"]["train"]["reused_existing"])

    def test_build_finetuned_config_validates_custom_classes(self):
        with TemporaryDirectory() as tmp:
            cfg = build_finetuned_config(
                default_config(tmp),
                Path(tmp) / "models" / "yolov8s_visdrone.pt",
                num_classes=10,
                person_class=0,
                confidence=0.30,
            )
            self.assertEqual(cfg["detector"]["num_classes"], 10)
            self.assertEqual(cfg["detector"]["person_class"], 0)
            self.assertEqual(cfg["detector"]["confidence"], 0.30)
            self.assertFalse(cfg["detector"]["prepare_if_missing"])

    def test_dev_confidence_sweep_blocks_held_out_and_selects_optimal_threshold(self):
        # Verify Held-Out sequences cannot enter Dev calibration.
        with TemporaryDirectory() as tmp:
            cfg = default_config(tmp)
            with self.assertRaises(ValueError):
                sweep_dev_confidence_thresholds(
                    cfg,
                    sequences=(DEFAULT_DEV_SEQUENCES[0], DEFAULT_HELD_OUT_SEQUENCES[0]),
                    verbose=False,
                )

        # Verify threshold selection picks 0.35 (removes low-score FP while keeping TP).
        gt_by_key = {
            ("seq_dev", 1): [
                {
                    "frame": 1,
                    "gt_id": 1,
                    "left": 20.0,
                    "top": 20.0,
                    "width": 20.0,
                    "height": 30.0,
                    "score": 1,
                    "category": 1,
                    "truncation": 0,
                    "occlusion": 0,
                }
            ]
        }
        cached_preds = {
            ("seq_dev", 1): [
                ((20.0, 20.0, 20.0, 30.0), 0.70),   # true positive
                ((100.0, 100.0, 20.0, 30.0), 0.25), # low-confidence FP
            ]
        }
        report = score_confidence_grid_from_cache(
            cached_preds, gt_by_key, thresholds=(0.15, 0.35, 0.80)
        )
        self.assertEqual(report["selected_confidence"], 0.35)
        self.assertAlmostEqual(report["best_operating_point"]["f1_visible"], 1.0)

        # End-to-end sweep on tiny synthetic Dev sequence writes sanitized JSON/CSV/PNG.
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "VisDrone_MOT"
            seq_name = DEFAULT_DEV_SEQUENCES[0]
            write_images(dataset / "sequences" / seq_name, levels=(50, 60))
            ann = dataset / "annotations" / f"{seq_name}.txt"
            ann.parent.mkdir(parents=True, exist_ok=True)
            ann.write_text(
                "1,1,20,20,20,30,1,1,0,0\n2,1,20,20,20,30,1,1,0,0\n",
                encoding="utf-8",
            )
            cfg = default_config(tmp)
            cfg["visdrone_root"] = str(dataset)

            class MockDetector:
                def detect(self, frame):
                    return [
                        detection((20.0, 20.0, 20.0, 30.0), score=0.60),
                        detection((100.0, 100.0, 15.0, 25.0), score=0.20),
                    ]

            out_dir = Path(tmp) / "outputs" / "sweep"
            sweep = sweep_dev_confidence_thresholds(
                cfg,
                sequences=(seq_name,),
                thresholds=(0.15, 0.30, 0.70),
                output_dir=out_dir,
                identifier=MockDetector(),
                project_root=tmp,
                verbose=False,
            )
            self.assertEqual(sweep["selected_confidence"], 0.30)
            self.assertTrue((out_dir / "dev_threshold_sweep.json").is_file())
            self.assertTrue((out_dir / "dev_threshold_sweep.csv").is_file())
            self.assertTrue((out_dir / "dev_pr_curve.png").is_file())
            raw_json = (out_dir / "dev_threshold_sweep.json").read_text(encoding="utf-8")
            self.assertNotIn(":\\", raw_json)
            fig = plot_dev_pr_curve(sweep, show=False)
            self.assertIsNotNone(fig)

    def test_results_csv_parsing_training_plot_and_model_comparison(self):
        with TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "results.csv"
            csv_path.write_text(
                "epoch,train/box_loss,train/cls_loss,train/dfl_loss,"
                "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),"
                "metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss\n"
                "1,1.8,2.1,1.3,0.40,0.35,0.32,0.18,1.7,2.0,1.2\n"
                "2,1.5,1.7,1.1,0.52,0.44,0.41,0.24,1.5,1.6,1.1\n",
                encoding="utf-8",
            )
            epochs = parse_ultralytics_results_csv(csv_path)
            self.assertEqual(len(epochs), 2)
            self.assertAlmostEqual(epochs[1]["map50"], 0.41)

            summary = {"epochs": epochs, "best_epoch": epochs[1]}
            curve_path = Path(tmp) / "curves.png"
            plot_training_curves(summary, save_path=curve_path, show=False)
            self.assertTrue(curve_path.is_file())

            def _mock_batch(prec, rec, mota, idf1, idsw, frag, cat2):
                f1 = 2 * prec * rec / (prec + rec)
                bucket = {
                    "total_frames": 100,
                    "overall_processing_fps": 2.5,
                    "pooled_detection_visible": {
                        "precision": prec,
                        "recall": rec,
                        "f1": f1,
                    },
                    "pooled_mot": {
                        "mota": mota,
                        "idf1": idf1,
                        "id_switches": idsw,
                        "frag": frag,
                    },
                    "pooled_fp_breakdown": {"cat2_share": cat2},
                }
                return {
                    "aggregate": {
                        **bucket,
                        "by_split": {"Dev": bucket, "Held-Out": bucket},
                    }
                }

            base = _mock_batch(0.35, 0.55, -0.40, 0.30, 100, 150, 0.29)
            fine = _mock_batch(0.68, 0.72, 0.35, 0.62, 45, 70, 0.08)
            rows = build_model_comparison_rows(base, fine)
            self.assertEqual(len(rows), 9)  # 3 splits x (COCO, Fine-Tuned, Delta)
            self.assertIn("+33.0 pp", rows[2])
            self.assertIn("-21.0 pp", rows[2])

            comp_path = Path(tmp) / "comp.png"
            plot_model_comparison(base, fine, save_path=comp_path, show=False)
            self.assertTrue(comp_path.is_file())

            char_rows = build_model_characteristics_rows(base, fine, finetuned_confidence=0.45)
            self.assertEqual(len(char_rows), 4)
            self.assertIn("HOG", char_rows[1][0])
            self.assertIn("conf=0.45", char_rows[3][5])

            args_yaml = Path(tmp) / "args.yaml"
            args_yaml.write_text(
                f"model: {Path(tmp) / 'models' / 'yolov8s.pt'}\n"
                f"save_dir: {Path(tmp) / 'outputs' / 'training'}\n"
                "epochs: 20\n",
                encoding="utf-8",
            )
            sanitize_ultralytics_args_yaml(args_yaml, project_root=tmp)
            sanitized = args_yaml.read_text(encoding="utf-8")
            self.assertIn("model: models/yolov8s.pt", sanitized)
            self.assertNotIn(":\\", sanitized)


if __name__ == "__main__":
    unittest.main()
