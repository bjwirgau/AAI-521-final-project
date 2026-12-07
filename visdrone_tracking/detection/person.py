"""YOLOv8 model preparation, tiled person detection, and appearance descriptors."""

import importlib.util
import math
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from ..geometry import clip_box
from .devices import TorchRuntime

OFFICIAL_YOLOV8_WEIGHTS = (
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
)


class ModelPreparer:
    """Resolve a local detector model or download/export it when explicitly enabled."""

    def __init__(self, detector_cfg):
        """Store detector configuration dictionary."""
        self.cfg = detector_cfg

    def prepare(self):
        """Prepare model weights or ONNX graph on disk.

        Downloads official YOLOv8 weights only when the target file is absent
        and ``prepare_if_missing`` is True.
        """
        det = self.cfg

        # Determine the target file path based on the backend.
        target = Path(det["onnx"] if det["backend"] == "opencv_dnn" else det["weights"])
        if target.is_file():
            return target
        if not det["prepare_if_missing"]:
            raise FileNotFoundError(
                f"Missing model: {target}. Supply the model or enable "
                "prepare_if_missing."
            )

        # Keep dependency management explicit rather than auto-installing inside YOLO.
        os.environ["YOLO_AUTOINSTALL"] = "false"
        if det["backend"] == "opencv_dnn":
            missing = [
                name
                for name in ("onnx", "onnxslim")
                if importlib.util.find_spec(name) is None
            ]
            if missing:
                raise RuntimeError(
                    "Install missing export dependencies in this kernel, then "
                    "restart: " + ", ".join(missing)
                )
            
        # Load the Torch runtime to ensure PyTorch is available for YOLOv8.
        TorchRuntime.load()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Model preparation requires ultralytics; install it in this kernel "
                "(plus onnx and onnxslim for export), restart, and rerun."
            ) from exc

        # Ensure the weights directory exists and handle official/custom weights.
        weights = Path(det["weights"])
        weights.parent.mkdir(parents=True, exist_ok=True)
        if weights.name not in OFFICIAL_YOLOV8_WEIGHTS and not weights.is_file():
            raise FileNotFoundError(
                "Custom checkpoint missing; only official YOLOv8 filenames are "
                "auto-downloaded"
            )

        # Initialize the YOLO model with the specified weights.
        model = YOLO(str(weights))
        if det["backend"] == "ultralytics":
            return weights

        os.environ["YOLO_AUTOINSTALL"] = "false"
        try:
            # Export the model to ONNX format for the OpenCV DNN backend.
            exported = Path(
                model.export(
                    format="onnx",
                    imgsz=det["input_size"],
                    batch=1,
                    opset=12,
                    dynamic=False,
                    simplify=True,
                    nms=False,
                    device="cpu",
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "ONNX export failed. Install onnx and onnxslim, restart the kernel, "
                "and rerun; or select backend='ultralytics' explicitly."
            ) from exc

        if not exported.is_file():
            raise RuntimeError("Exporter did not produce an ONNX file")

        # Copy the exported ONNX model to the target location if necessary.
        target.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != target.resolve():
            shutil.copy2(exported, target)

        # Return the path to the final ONNX model.
        return target


def compute_hsv_descriptor(frame, box):
    """Compute a normalized 16x16 Hue-Saturation histogram for a BGR crop."""

    # Clip the bounding box to the frame dimensions and extract the crop.
    x, y, width, height = clip_box(box, frame.shape)
    # Ensure the coordinates are integers for slicing.
    crop = frame[int(y) : int(math.ceil(y + height)), int(x) : int(math.ceil(x + width))]
    # Return None if the crop is empty.
    if not crop.size:
        return None

    # Convert the crop to HSV color space for histogram computation.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Compute the 2D histogram for the Hue and Saturation channels.
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])

    # Normalize the histogram to sum to 1 and flatten it into a list.
    total = hist.sum()

    # Avoid division by zero and ensure the histogram is valid.
    if total <= 0:
        return None

    return (hist / total).astype(np.float32).reshape(-1).tolist()


def tile_windows(shape, size, overlap, include_full=True):
    """Generate overlapping ``(x, y, w, h)`` crop windows covering an image.

    Tiling preserves resolution on small aerial pedestrians before resizing each
    crop to the detector's fixed square input size.
    """
    img_h, img_w = shape[:2]
    step = max(1, round(size * (1.0 - overlap)))

    def _starts(length):
        """Compute the starting positions for tiling along one dimension."""
        if length <= size:
            return [0]
        return sorted(set(list(range(0, length - size + 1, step)) + [length - size]))

    # Generate the list of overlapping windows covering the image.
    windows = [
        (x, y, min(size, img_w), min(size, img_h))
        for y in _starts(img_h)
        for x in _starts(img_w)
    ]

    # Optionally include the full image as the first window.
    if include_full:
        windows.insert(0, (0, 0, img_w, img_h))

    # Remove duplicate windows while preserving order.
    return list(dict.fromkeys(windows))


def letterbox(frame, size):
    """Resize ``frame`` into a padded square canvas and return scale/pad metadata."""
    height, width = frame.shape[:2]

    # Compute the scaling factor to fit the frame into the target size while preserving aspect ratio.
    scale = min(size / width, size / height)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)

    # Place the resized frame onto the canvas with padding.
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas, (new_w / width, new_h / height, left, top)


def decode_yolov8(output, meta, crop_shape, cfg):
    """Decode raw batch-1 YOLOv8 head outputs into clipped XYWH person boxes."""
    arr = np.asarray(output)
    channels = 4 + cfg["num_classes"]
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"Expected raw YOLOv8 batch-1 output, got {arr.shape}")

    # Ensure the output array has the expected number of channels for YOLOv8.
    arr = arr[0]
    if arr.shape[0] == channels:
        arr = arr.T
    elif arr.shape[1] != channels:
        raise ValueError(
            f"Wrong YOLO layout {arr.shape}; expected {channels} channels without NMS"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite network output")

    # Extract class scores and validate their range.
    class_scores = arr[:, 4:]
    if class_scores.size and (
        class_scores.min() < -1e-5 or class_scores.max() > 1.00001
    ):
        raise ValueError("Expected class probabilities in [0,1], not logits")

    # Select the scores corresponding to the person class.
    scores = class_scores[:, cfg["person_class"]]
    max_score = float(scores.max()) if scores.size else 0.0

    # Extract the scaling and padding metadata for later use in decoding boxes.
    scale_x, scale_y, left, top = meta
    boxes = []
    kept_scores = []

    # Iterate over the filtered anchors and decode their bounding boxes.
    # Use the highest-scoring class per anchor, as in standard YOLO inference.
    # Only consider anchors where the highest-scoring class is the person class and the score exceeds the confidence threshold.
    mask = (class_scores.argmax(axis=1) == cfg["person_class"]) & (
        scores > cfg["confidence"]
    )

    # Iterate over the anchors that passed the mask and decode their bounding boxes.
    for row, score in zip(arr[mask], scores[mask]):
        cx, cy, width, height = map(float, row[:4])
        unpadded = (
            (cx - width / 2.0 - left) / scale_x,
            (cy - height / 2.0 - top) / scale_y,
            width / scale_x,
            height / scale_y,
        )

        # Clip the decoded box to the crop shape and only keep it if it has positive width and height.
        box = clip_box(unpadded, crop_shape)
        if box[2] > 0 and box[3] > 0:
            # Only keep boxes with positive width and height.
            boxes.append(box)
            kept_scores.append(float(score))

    return boxes, kept_scores, max_score


def _validate_onnx_metadata(path, cfg):
    """Check declared input/output shapes when the optional ONNX reader is installed."""
    if importlib.util.find_spec("onnx") is None:
        return
    import onnx

    # Load the ONNX model and extract the graph for metadata validation.
    graph = onnx.load(path, load_external_data=False).graph
    initializer_names = {initializer.name for initializer in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializer_names]

    # Ensure that the model has exactly one input and one output, as expected for YOLOv8.
    if len(inputs) != 1 or len(graph.output) != 1:
        raise ValueError(f"Expected one input and one raw YOLOv8 output in {path}")
    
    # Validate the input shape against the expected configuration.
    size = cfg["input_size"]
    input_dims = inputs[0].type.tensor_type.shape.dim
    expected = (1, 3, size, size)
    if len(input_dims) != len(expected) or any(
        dim.HasField("dim_value") and dim.dim_value != count
        for dim, count in zip(input_dims, expected)
    ):
        raise ValueError(
            f"ONNX input shape in {path} does not match {expected}. "
            "Set detector.input_size to match the model or export a compatible ONNX."
        )
    
    # Validate the output shape against the expected YOLOv8 head configuration.
    output_dims = graph.output[0].type.tensor_type.shape.dim
    channels = 4 + cfg["num_classes"]

    # The expected output shape is (1, channels, height, width) for a batch-1 YOLOv8 head.
    if (
        len(output_dims) != 3
        or (output_dims[0].HasField("dim_value") and output_dims[0].dim_value != 1)
        or all(
            dim.HasField("dim_value") and dim.dim_value != channels
            for dim in output_dims[1:]
        )
    ):
        raise ValueError(
            f"ONNX output in {path} does not match a batch-1 YOLOv8 head "
            f"with {cfg['num_classes']} classes. Check detector.num_classes and the export."
        )


class PersonIdentifier:
    """Tiled person detector supporting Ultralytics PyTorch and OpenCV DNN ONNX."""

    def __init__(self, cfg):
        """Load the configured detection backend and validate model class count."""
        self.cfg = cfg
        self.stats = {}

        # Validate the ONNX model if using the OpenCV DNN backend.
        self.model_path = Path(
            cfg["onnx"] if cfg["backend"] == "opencv_dnn" else cfg["weights"]
        )
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model missing: {self.model_path}")

        # Load the ONNX model and validate its metadata if using OpenCV DNN.
        if cfg["backend"] == "opencv_dnn":
            _validate_onnx_metadata(self.model_path, cfg)
            self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            # Load the YOLOv8 model using the Ultralytics library and validate its configuration.
            requested = TorchRuntime.resolve_device(cfg["device"])
            try:
                from ultralytics import YOLO
                from ultralytics.utils.torch_utils import select_device
            except ImportError as exc:
                raise RuntimeError(
                    "Install ultralytics in this kernel and restart it before "
                    "running inference."
                ) from exc

            # Initialize the YOLOv8 model and validate its task and class count.
            yolo = YOLO(str(self.model_path))
            if yolo.task != "detect" or getattr(yolo.model, "end2end", False):
                raise ValueError("Expected a YOLOv8 detection checkpoint with a raw head")
            if len(yolo.names) != cfg["num_classes"]:
                raise ValueError("Model class count differs from configuration")

            # Load the Torch runtime and move the model to the selected device.
            self.torch = TorchRuntime.load()
            self.device = select_device(requested)

            # Move the model to the selected device and set it to evaluation mode.
            self.model = yolo.model.to(self.device).float().eval()
            print(f"Ultralytics inference device: {self.device}")

    def detect(self, frame):
        """Run tiled person detection, global NMS, and HSV descriptor extraction."""
        boxes = []
        scores = []
        max_score = 0.0

        # Generate tiled windows for the input frame to handle large images efficiently.
        windows = tile_windows(
            frame.shape,
            self.cfg["tile_size"],
            self.cfg["tile_overlap"],
            self.cfg["include_full_frame"],
        )

        for x, y, width, height in windows:
            crop = frame[y : y + height, x : x + width]

            # Preprocess the cropped tile using letterbox resizing and convert it to a blob for inference.
            canvas, meta = letterbox(crop, self.cfg["input_size"])

            # Convert the preprocessed canvas to a blob suitable for the selected backend.
            blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, swapRB=True)

            # Run inference using the selected backend (OpenCV DNN or Ultralytics YOLOv8).
            if self.cfg["backend"] == "opencv_dnn":

                # Set the input blob for the OpenCV DNN network.
                self.net.setInput(blob)
                try:
                    output = self.net.forward()
                except cv2.error as exc:
                    raise RuntimeError(
                        "OpenCV DNN inference failed. Check detector.input_size, "
                        "the static YOLOv8 ONNX export, and the OpenCV version."
                    ) from exc
            else:

                # Run inference using the Ultralytics YOLOv8 model within a Torch inference context.
                with self.torch.inference_mode():
                    prediction = self.model(self.torch.from_numpy(blob).to(self.device))
                    if isinstance(prediction, (tuple, list)):
                        prediction = prediction[0]

                    # Extract the prediction tensor from the model output.
                    output = prediction.cpu().numpy()

            # Decode the YOLOv8 output to obtain bounding boxes, scores, and the maximum score for the tile.
            tile_boxes, tile_scores, tile_max = decode_yolov8(
                output, meta, crop.shape, self.cfg
            )

            # Update the maximum score across all tiles.
            max_score = max(max_score, tile_max)
            for box, score in zip(tile_boxes, tile_scores):
                boxes.append((box[0] + x, box[1] + y, box[2], box[3]))
                scores.append(score)

        # Apply Non-Maximum Suppression (NMS) to filter overlapping boxes based on confidence and IoU thresholds.
        keep = (
            cv2.dnn.NMSBoxes(
                boxes,
                scores,
                float(self.cfg["confidence"]),
                float(self.cfg["nms_iou"]),
            )
            if boxes
            else []
        )

        # Collect the final detections after applying NMS.
        detections = []
        for idx in np.asarray(keep, dtype=int).reshape(-1):

            # Retrieve the bounding box for the current detection index.
            box = clip_box(boxes[idx], frame.shape)

            # Clip the bounding box coordinates to ensure they lie within the frame boundaries.
            detections.append(
                {
                    "bbox": box,
                    "raw_bbox": box,
                    "score": scores[idx],
                    "label": "person",
                    "category": 1,
                    "descriptor": compute_hsv_descriptor(frame, box),
                }
            )

        # Store statistics about the detection process for the current frame.
        self.stats = {
            "tiles": len(windows),
            "before_global_nms": len(boxes),
            "detections": len(detections),
            "max_pre_threshold_person_score": max_score,
            "max_accepted_person_score": max(
                (det["score"] for det in detections), default=None
            ),
            "max_person_score": max_score,  # Compatibility with existing run summaries.
        }

        # Return the final list of detections for the current frame.
        return detections
