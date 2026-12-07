from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from visdrone_tracking.config import default_config
from visdrone_tracking.detection import BlobDetector, ModelPreparer, PersonIdentifier, TorchRuntime
from visdrone_tracking.detection.person import decode_yolov8, letterbox, tile_windows
from visdrone_tracking.diagnostics import BlobDiagnostics

from .fixtures import detection, label


class TorchRuntimeTests(unittest.TestCase):
    def test_auto_device_selection_and_explicit_devices(self):
        cases = ((True, True, "0"), (False, True, "mps"), (False, False, "cpu"))
        for cuda, mps, expected in cases:
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: cuda),
                backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
            )
            with self.subTest(cuda=cuda, mps=mps), patch.object(TorchRuntime, "load", return_value=torch):
                self.assertEqual(TorchRuntime.resolve_device("auto"), expected)
                self.assertEqual(TorchRuntime.resolve_device("cpu"), "cpu")
                if mps:
                    self.assertEqual(TorchRuntime.resolve_device("mps:0"), "mps")
                else:
                    with self.assertRaisesRegex(RuntimeError, "MPS is unavailable"):
                        TorchRuntime.resolve_device("mps")
                if cuda:
                    self.assertEqual(TorchRuntime.resolve_device(0), "0")
                else:
                    with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                        TorchRuntime.resolve_device("0")

    def test_missing_pytorch_is_reported_without_loading_a_model(self):
        with patch.object(TorchRuntime, "load", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Install torch"):
                TorchRuntime.resolve_device("auto")


class BlobDetectorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config(".")["blob"]

    def test_filters_shadow_invalid_area_and_aspect(self):
        detector = BlobDetector({**self.cfg, "morph_kernel_size": 1, "min_area": 12})
        fg = np.zeros((50, 60), dtype=np.uint8)
        fg[5:13, 5:12] = 255   # accepted
        fg[20:22, 5:7] = 255   # too small
        fg[25:27, 5:30] = 255  # too wide
        fg[35:44, 5:14] = 127  # shadow
        fg[35:44, 30:39] = 255
        valid = np.full_like(fg, 255)
        valid[:, 30:] = 0
        detector.bg = Mock()
        detector.bg.apply.return_value = fg
        boxes, mask, raw = detector.detect(np.zeros((50, 60, 3), dtype=np.uint8), valid)
        self.assertEqual(boxes, [[5, 5, 7, 8]])
        self.assertIs(raw, fg)
        self.assertFalse(mask[35:].any())
        self.assertFalse(mask[:, 30:].any())
        self.assertEqual(set(np.unique(mask)), {0, 255})

    def test_real_mog2_detects_foreground_after_background_learning(self):
        detector = BlobDetector(self.cfg)
        dark = np.zeros((80, 80, 3), dtype=np.uint8)
        valid = np.full(dark.shape[:2], 255, dtype=np.uint8)
        for _ in range(6):
            detector.detect(dark, valid)
        moving = dark.copy()
        moving[20:42, 30:44] = 255
        boxes, mask, _ = detector.detect(moving, valid)
        self.assertEqual(boxes, [[30, 20, 14, 22]])
        self.assertGreater(np.count_nonzero(mask), 0)
        detector.reset()
        self.assertIsNotNone(detector.bg)

    def test_motion_evidence_and_recall_keep_warmup_separate(self):
        detector = BlobDetector(self.cfg)
        report = BlobDiagnostics(self.cfg, has_ground_truth=True)
        person = detection()
        box = list(person["bbox"])
        valid = np.full((65, 55), 255, dtype=np.uint8)
        foreground = np.zeros_like(valid)
        foreground[12:44, 12:32] = 255
        frame = np.zeros((*valid.shape, 3), dtype=np.uint8)
        for index in range(2):
            warmup = index == 0
            candidates = [] if warmup else [box]
            rec = {"frame_idx": index, "source_frame_num": index + 1,
                   "alignment_status": "reference" if warmup else "aligned", "raw_to_proc": np.eye(3)}
            report.observe(rec, frame, valid, foreground, foreground, candidates, warmup, [label(index + 1)])
            enriched = detector.add_motion_evidence([person], candidates, foreground, valid, warmup)
            report.record_motion(enriched)
        self.assertNotIn("motion", person)
        self.assertEqual(report.summary()["visible_candidate_recall_all_frames"], 0.5)
        self.assertEqual(report.summary()["visible_candidate_recall_post_warmup"], 1.0)
        self.assertEqual(report.summary()["detection_motion_support_counts"],
                         {"unknown_warmup": 1, "foreground_supported": 1})


def yolo_output():
    output = np.zeros((1, 84, 2), dtype=np.float32)
    output[0, :4, 0], output[0, 4, 0] = [160, 320, 160, 160], 0.9
    output[0, :4, 1], output[0, 6, 1] = [160, 320, 160, 160], 0.99
    output[0, 4, 1] = 0.95  # Person clears the threshold but loses to another class.
    return output


class PersonDetectorTests(unittest.TestCase):
    def test_yolo_layouts_filter_classes_and_unpad_the_box(self):
        cfg = default_config(".")["detector"]
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        _, meta = letterbox(frame, 640)
        output = yolo_output()
        for batch in (output, output.transpose(0, 2, 1)):
            boxes, scores, maximum = decode_yolov8(batch, meta, frame.shape, cfg)
            self.assertEqual(boxes, [(50, 50, 100, 100)])
            self.assertAlmostEqual(maximum, 0.95)
            self.assertEqual(len(scores), 1)
        with self.assertRaisesRegex(ValueError, "Wrong YOLO layout"):
            decode_yolov8(np.zeros((1, 300, 6)), meta, frame.shape, cfg)

    def test_tiles_cover_native_frame_without_duplicates(self):
        windows = tile_windows((901, 1301, 3), 640, 0.25)
        coverage = np.zeros((901, 1301), dtype=bool)
        for x, y, width, height in windows[1:]:
            coverage[y:y + height, x:x + width] = True
        self.assertTrue(coverage.all())
        self.assertEqual(len(windows), len(set(windows)))

    def test_dnn_applies_global_nms_and_calculates_descriptor(self):
        with TemporaryDirectory() as tmp:
            cfg = default_config(tmp)["detector"]
            onnx = Path(tmp) / "fixture.onnx"
            onnx.touch()
            cfg.update(backend="opencv_dnn", onnx=str(onnx))
            net = Mock()
            net.forward.return_value = yolo_output()
            frame = np.zeros((200, 400, 3), dtype=np.uint8)
            with patch("visdrone_tracking.detection.person._validate_onnx_metadata"), \
                    patch("visdrone_tracking.detection.person.cv2.dnn.readNetFromONNX", return_value=net), \
                    patch("visdrone_tracking.detection.person.tile_windows", return_value=[(0, 0, 400, 200)] * 2):
                identifier = PersonIdentifier(cfg)
                predictions = identifier.detect(frame)
            self.assertEqual(identifier.stats["before_global_nms"], 2)
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["bbox"], (50, 50, 100, 100))
            self.assertAlmostEqual(sum(predictions[0]["descriptor"]), 1.0)
            self.assertAlmostEqual(identifier.stats["max_pre_threshold_person_score"], 0.95)
            self.assertAlmostEqual(identifier.stats["max_accepted_person_score"], 0.9)

    def test_ultralytics_receives_resolved_torch_device(self):
        with TemporaryDirectory() as tmp:
            cfg = default_config(tmp)["detector"]
            weights = Path(tmp) / "fixture.pt"
            weights.touch()
            cfg["weights"] = str(weights)
            model = Mock(end2end=False)
            model.to.return_value.float.return_value.eval.return_value = model
            model.return_value = (Mock(), {})
            model.return_value[0].cpu.return_value.numpy.return_value = yolo_output()
            yolo = SimpleNamespace(model=model, task="detect", names=list(range(80)))
            torch = Mock(inference_mode=nullcontext)
            select = Mock(return_value="mps")
            modules = {
                "ultralytics": SimpleNamespace(YOLO=lambda _: yolo),
                "ultralytics.utils.torch_utils": SimpleNamespace(select_device=select),
            }
            with patch.dict(sys.modules, modules), \
                    patch.object(TorchRuntime, "load", return_value=torch), \
                    patch.object(TorchRuntime, "resolve_device", return_value="mps") as resolve:
                identifier = PersonIdentifier(cfg)
                predictions = identifier.detect(np.zeros((200, 400, 3), dtype=np.uint8))
            resolve.assert_called_once_with("auto")
            select.assert_called_once_with("mps")
            model.to.assert_called_once_with("mps")
            torch.from_numpy.return_value.to.assert_called_once_with("mps")
            self.assertEqual([det["bbox"] for det in predictions], [(50, 50, 100, 100)])
            self.assertAlmostEqual(identifier.stats["max_pre_threshold_person_score"], 0.95)
            self.assertAlmostEqual(identifier.stats["max_accepted_person_score"], 0.9)

    def test_model_preparer_uses_local_files_and_respects_offline_setting(self):
        with TemporaryDirectory() as tmp:
            cfg = default_config(tmp)["detector"]
            cfg["prepare_if_missing"] = False
            with self.assertRaisesRegex(FileNotFoundError, "Missing model"):
                ModelPreparer(cfg).prepare()
            local = Path(cfg["weights"])
            local.parent.mkdir()
            local.touch()
            self.assertEqual(ModelPreparer(cfg).prepare(), local)

    def test_onnx_preparation_exports_a_static_head_to_the_requested_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = default_config(root)["detector"]
            weights = Path(cfg["weights"])
            weights.parent.mkdir()
            weights.touch()
            destination = root / "exported" / "fixture.onnx"
            source = weights.with_suffix(".onnx")
            source.write_bytes(b"fixture-onnx")
            cfg.update(backend="opencv_dnn", onnx=str(destination))
            model = Mock()
            model.export.return_value = str(source)
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda _: model)}), \
                    patch.dict("os.environ", {}), \
                    patch("importlib.util.find_spec", return_value=object()), \
                    patch.object(TorchRuntime, "load"):
                self.assertEqual(ModelPreparer(cfg).prepare(), destination)
            model.export.assert_called_once_with(
                format="onnx", imgsz=640, batch=1, opset=12, dynamic=False,
                simplify=True, nms=False, device="cpu",
            )
            self.assertEqual(destination.read_bytes(), source.read_bytes())
