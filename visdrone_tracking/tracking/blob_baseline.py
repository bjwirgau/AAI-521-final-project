"""Train and evaluate a person classifier using proposals from saved VisDrone runs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from ..config import PACKAGE_PROJECT_ROOT
from ..geometry import box_iou, prediction_coverage, transform_box
from ..ingestion.sources import VisDroneDataset, read_checked
from .evaluation import detection_counts, metric_summary


def _manifest_path(value):
    """Resolve a source path recorded by the portable manifest writer."""
    first, _, rest = value.partition("/")
    if first == "<temp>":
        return Path(tempfile.gettempdir()) / rest
    path = Path(value).expanduser()
    return PACKAGE_PROJECT_ROOT / path


@dataclass
class SavedRun:
    directory: Path
    sequence: str
    images: Path
    annotations: dict
    shape: tuple
    frame_count: int
    detector_backend: str | None

    @classmethod
    def load(cls, directory, dataset_root=None):
        directory = Path(directory).resolve()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (
            manifest["source_mode"] != "visdrone"
            or not manifest["complete"]
            or (directory / "INCOMPLETE.txt").exists()
        ):
            raise ValueError(f"Expected a completed VisDrone tracking run in {directory}")

        sequence = manifest["clip_name"]
        if dataset_root is None:
            images = _manifest_path(manifest["source_desc"])
            annotation = manifest.get("source_annotation_file")
            if not annotation:
                raise ValueError(f"Run has no VisDrone ground truth: {directory}")
            annotation_file = _manifest_path(annotation)
        else:
            root = Path(dataset_root)
            images = root / "sequences" / sequence
            annotation_file = root / "annotations" / f"{sequence}.txt"

        if not images.is_dir():
            raise FileNotFoundError(f"Source frames missing: {images}. Supply --dataset-root.")
        annotations = defaultdict(list)
        for row in VisDroneDataset.load_annotations(annotation_file):
            annotations[row["frame"]].append(row)

        return cls(
            directory, sequence, images, annotations, tuple(reversed(manifest["raw_size"])),
            manifest["num_frames"], manifest.get("config", {}).get("detector", {}).get("backend"),
        )

    def frames(self):
        """Yield original image paths, ground truth, and logged frame data."""
        count = 0
        log = self.directory / "frames.jsonl"
        with log.open(encoding="utf-8") as stream:
            for count, line in enumerate(stream, start=1):
                record = json.loads(line)
                required = {"source_name", "source_frame_num", "proc_to_raw",
                            "blob_warmup", "blobs", "detections"}
                if not required.issubset(record) or record["source_frame_num"] != count:
                    raise ValueError(f"Incompatible tracking frame at {log}:{count}")
                yield self.images / record["source_name"], self.annotations[count], record
        if count != self.frame_count:
            raise ValueError(f"Expected {self.frame_count} frame records in {log}, found {count}")

    def proposals(self, record):
        """Map logged stabilized blob boxes to raw XYWH boxes."""
        if record["blob_warmup"]:
            return []
        boxes = [
            transform_box(box, record["proc_to_raw"], self.shape) for box in record["blobs"]
        ]
        return [box for box in boxes if box[2] > 0 and box[3] > 0]


def _training_regions(rows):
    visible = []
    ignored = []
    for row in rows:
        box = (row["left"], row["top"], row["width"], row["height"])
        if row["score"] == 0 or row["category"] in (0, 2):
            ignored.append(box)
        elif row["category"] == 1:
            (ignored if row["occlusion"] == 2 else visible).append(box)
    return visible, ignored


def _features(path, boxes, hog):
    """Read one source frame and describe proposal crops with 10% context per side."""
    gray = read_checked(path, cv2.IMREAD_GRAYSCALE)
    height, width = gray.shape
    features = []
    for x, y, w, h in boxes:
        x1 = max(0, int(np.floor(x - 0.10 * w)))
        y1 = max(0, int(np.floor(y - 0.10 * h)))
        x2 = min(width, int(np.ceil(x + 1.10 * w)))
        y2 = min(height, int(np.ceil(y + 1.10 * h)))
        crop = cv2.resize(gray[y1:y2, x1:x2], hog.winSize)
        features.append(hog.compute(crop).reshape(-1))
    return np.stack(features)


def _training_data(runs, hog):
    samples = {0: [], 1: []}
    for run in runs:
        for path, rows, record in run.frames():
            visible, ignored = _training_regions(rows)
            for proposal in run.proposals(record):
                if any(
                    box_iou(proposal, box) >= 0.2 or prediction_coverage(proposal, box) >= 0.5
                    for box in ignored
                ):
                    continue
                overlap = max((box_iou(proposal, box) for box in visible), default=0)
                if overlap >= 0.5:
                    samples[1].append((path, proposal))
                elif overlap < 0.2:
                    samples[0].append((path, proposal))

    if not all(samples.values()):
        raise ValueError(
            "Training needs both positive and negative post-warmup blob proposals "
            f"(found {len(samples[1])} positive and {len(samples[0])} negative). "
            "Use longer or additional labeled training sequences."
        )

    # Keep the fit small and reproducible without using the held-out frames.
    rng = np.random.default_rng(0)
    negative_indices = rng.choice(
        len(samples[0]), size=min(len(samples[0]), 4 * len(samples[1])), replace=False
    )
    by_image = defaultdict(list)
    for i in negative_indices:
        path, box = samples[0][i]
        by_image[path].append((box, 0))
    for path, box in samples[1]:
        by_image[path].append((box, 1))

    features = []
    labels = []
    for path, examples in by_image.items():
        boxes, targets = zip(*examples)
        features.append(_features(path, boxes, hog))
        labels.extend(targets)

    return np.concatenate(features), np.asarray(labels, np.int32), {
        "positive": len(samples[1]),
        "negative": len(negative_indices),
        "available_negative": len(samples[0]),
    }


def _fit(data, c):
    features, labels, counts = data
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(c)
    svm.setClassWeights(np.array([counts["positive"] / counts["negative"], 1], np.float32))
    svm.train(features, cv2.ml.ROW_SAMPLE, labels)
    return svm


def _evaluate(runs, hog, svm):
    totals = {
        scope: {method: Counter() for method in ("blob_hog_svm", "yolo", "blob_proposals")}
        for scope in ("all_frames", "post_warmup")
    }
    frame_counts = Counter()
    for run in runs:
        for path, rows, record in run.frames():
            proposals = run.proposals(record)
            accepted = []
            if proposals:
                _, labels = svm.predict(_features(path, proposals, hog))
                accepted = [box for box, label in zip(proposals, labels.ravel()) if label == 1]
            yolo = [det["raw_bbox"] for det in record["detections"]]
            box_sets = {"blob_hog_svm": accepted, "yolo": yolo, "blob_proposals": proposals}
            frame_metrics = {
                method: detection_counts(boxes, rows) for method, boxes in box_sets.items()
            }
            scopes = ("all_frames",) if record["blob_warmup"] else totals
            for scope in scopes:
                frame_counts[scope] += 1
                for method, counts in frame_metrics.items():
                    totals[scope][method].update(counts)

    report = {}
    for scope, counts in totals.items():
        report[scope] = {
            "frames": frame_counts[scope],
            "blob_hog_svm": metric_summary(counts["blob_hog_svm"]),
            "yolo": metric_summary(counts["yolo"]),
            "blob_proposal_recall": metric_summary(counts["blob_proposals"])["recall"],
        }
    return report


def _run_info(runs):
    return [
        {"sequence": run.sequence, "path": str(run.directory), "frames": run.frame_count,
         "yolo_backend": run.detector_backend}
        for run in runs
    ]


def _require_disjoint(*groups):
    sequences = [run["sequence"] for group in groups for run in group]
    if not all(groups) or len(sequences) != len(set(sequences)):
        raise ValueError("Supply nonempty, disjoint splits with one run per sequence.")


def _hog():
    return cv2.HOGDescriptor((32, 64), (16, 16), (8, 8), (8, 8), 9)


def _write_json(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def fit_validated_blob_detector(train_runs, validation_runs, output_dir, *, dataset_root=None):
    """Fit candidate SVMs on training runs and freeze the best validation model."""
    training = [SavedRun.load(path, dataset_root) for path in train_runs]
    validation = [SavedRun.load(path, dataset_root) for path in validation_runs]
    training_info, validation_info = _run_info(training), _run_info(validation)
    _require_disjoint(training_info, validation_info)

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new experiment directory: {output_dir}")

    hog = _hog()
    data = _training_data(training, hog)
    candidates = []
    best = None
    for c in (0.01, 0.1, 1.0, 10.0):
        model = _fit(data, c)
        metrics = _evaluate(validation, hog, model)
        counts = metrics["all_frames"]["blob_hog_svm"]
        if not counts["tp"] + counts["fn"]:
            raise ValueError("Validation needs at least one labeled category-1 pedestrian.")
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        score = 2 * counts["tp"] / denominator
        trial = {"c": c, "f1_all_frames": score, **metrics}
        candidates.append(trial)
        if best is None or score > best["f1_all_frames"]:
            best, winner = trial, model

    protocol = {
        "training_runs": training_info,
        "validation_runs": validation_info,
        "training_proposals": data[2],
        "iou_threshold": 0.5,
        "selection_rule": "Highest validation F1 on all frames at IoU 0.50; ties favor smaller C",
        "selected_c": best["c"],
        "validation_trials": candidates,
    }
    output_dir.mkdir(parents=True)
    winner.save(str(output_dir / "blob_person_svm.xml"))
    _write_json(output_dir / "validation.json", protocol)
    return protocol


def evaluate_frozen_blob_detector(test_runs, output_dir, *, dataset_root=None):
    """Evaluate the persisted model on previously unused sequences without refitting."""
    output_dir = Path(output_dir)
    report_path = output_dir / "comparison.json"
    if report_path.exists():
        raise FileExistsError(f"Final comparison already exists: {report_path}")
    protocol = json.loads((output_dir / "validation.json").read_text(encoding="utf-8"))
    testing = [SavedRun.load(path, dataset_root) for path in test_runs]
    test_info = _run_info(testing)
    _require_disjoint(protocol["training_runs"], protocol["validation_runs"], test_info)
    svm = cv2.ml.SVM_load(str(output_dir / "blob_person_svm.xml"))
    report = {**protocol, "test_runs": test_info, **_evaluate(testing, _hog(), svm)}
    _write_json(report_path, report)
    return report


def compare_blob_detector(train_runs, test_runs, output_dir, *, dataset_root=None,
                          validation_runs=None):
    """Write a comparison, optionally selecting the model on distinct validation runs."""
    if validation_runs is not None:
        fit_validated_blob_detector(train_runs, validation_runs, output_dir,
                                    dataset_root=dataset_root)
        return evaluate_frozen_blob_detector(test_runs, output_dir, dataset_root=dataset_root)

    training = [SavedRun.load(path, dataset_root) for path in train_runs]
    testing = [SavedRun.load(path, dataset_root) for path in test_runs]
    _require_disjoint(_run_info(training), _run_info(testing))
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new experiment directory: {output_dir}")
    hog = _hog()
    data = _training_data(training, hog)
    svm = _fit(data, 1.0)
    report = {
        "training_runs": _run_info(training),
        "test_runs": _run_info(testing),
        "training_proposals": data[2],
        "iou_threshold": 0.5,
        **_evaluate(testing, hog, svm),
    }

    output_dir.mkdir(parents=True)
    svm.save(str(output_dir / "blob_person_svm.xml"))
    _write_json(output_dir / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-run", action="append", required=True, help="Repeat for each training sequence.")
    parser.add_argument("--validation-run", action="append", help="Select SVM C on these sequences.")
    parser.add_argument("--test-run", action="append", required=True, help="Repeat for each held-out sequence.")
    parser.add_argument("--output-dir", required=True, help="New directory for the SVM and comparison JSON.")
    parser.add_argument("--dataset-root", help="Override source paths for runs from a moved VisDrone split.")
    args = parser.parse_args()
    report = compare_blob_detector(
        args.train_run, args.test_run, args.output_dir, dataset_root=args.dataset_root,
        validation_runs=args.validation_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
