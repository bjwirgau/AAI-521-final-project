import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from visdrone_tracking.config import portable_path
from visdrone_tracking.tracking.blob_baseline import (
    compare_blob_detector,
    evaluate_frozen_blob_detector,
    fit_validated_blob_detector,
)


class BlobBaselineTests(unittest.TestCase):
    def test_saved_run_comparison_uses_raw_coordinates_and_held_out_sequences(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            training = self.make_run(root, "train")
            testing = self.make_run(root, "test")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                compare_blob_detector([training], [training], root / "overlap", dataset_root=root)

            output = root / "baseline"
            report = compare_blob_detector([training], [testing], output, dataset_root=root)
            self.assertEqual(report["training_proposals"]["positive"], 1)
            self.assertEqual(report["all_frames"]["frames"], 2)
            self.assertEqual(report["all_frames"]["blob_hog_svm"]["recall"], 0.5)
            self.assertEqual(report["all_frames"]["yolo"]["recall"], 1)
            self.assertEqual(report["post_warmup"]["blob_hog_svm"]["precision"], 1)
            self.assertEqual(report["post_warmup"]["blob_proposal_recall"], 1)
            self.assertEqual(json.loads((output / "comparison.json").read_text()), report)
            model = cv2.ml.SVM_load(str(output / "blob_person_svm.xml"))
            self.assertTrue(model.isTrained())

    def test_validation_freezes_model_before_disjoint_final_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, validation, test = (
                self.make_run(root, sequence) for sequence in ("train", "validation", "test")
            )
            output = root / "validated"
            protocol = fit_validated_blob_detector([train], [validation], output)
            self.assertEqual(len(protocol["validation_trials"]), 4)
            self.assertEqual(protocol["selected_c"], 0.01)
            self.assertFalse((output / "comparison.json").exists())
            with self.assertRaisesRegex(ValueError, "disjoint"):
                evaluate_frozen_blob_detector([validation], output, dataset_root=root)

            model = output / "blob_person_svm.xml"
            frozen = model.read_bytes()
            report = evaluate_frozen_blob_detector([test], output)
            self.assertEqual(report["test_runs"][0]["sequence"], "test")
            self.assertEqual(report["selected_c"], protocol["selected_c"])
            self.assertEqual(model.read_bytes(), frozen)
            with self.assertRaises(FileExistsError):
                evaluate_frozen_blob_detector([test], output, dataset_root=root)

    def make_run(self, root, sequence):
        images = root / "sequences" / sequence
        images.mkdir(parents=True)
        annotation = root / "annotations" / f"{sequence}.txt"
        annotation.parent.mkdir(exist_ok=True)
        annotation.write_text("1,1,8,8,32,56,1,1,0,0\n2,1,8,8,32,56,1,1,0,0\n")
        frame = np.zeros((72, 112), dtype=np.uint8)
        frame[:, 16:24] = 255
        frame[26:42, 64:104] = 255
        directory = root / sequence
        directory.mkdir()
        records = []
        for frame_num in (1, 2):
            name = f"{frame_num:07d}.jpg"
            self.assertTrue(cv2.imwrite(str(images / name), frame))
            records.append({
                "source_name": name,
                "source_frame_num": frame_num,
                "proc_to_raw": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                "blob_warmup": frame_num == 1,
                "blobs": [] if frame_num == 1 else [[4, 4, 16, 28], [34, 4, 16, 28]],
                "detections": [{"raw_bbox": [8, 8, 32, 56]}],
            })
        (directory / "manifest.json").write_text(json.dumps({
            "clip_name": sequence, "source_mode": "visdrone", "complete": True,
            "source_desc": portable_path(images),
            "source_annotation_file": portable_path(annotation),
            "raw_size": [112, 72], "num_frames": 2,
        }))
        (directory / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        return directory
