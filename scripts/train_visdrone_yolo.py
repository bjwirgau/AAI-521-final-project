"""CLI script for reproducible VisDrone2019-DET fine-tuning & Dev/Held-Out eval.

Example usage:
    .venv\\Scripts\\python.exe scripts/train_visdrone_yolo.py --epochs 20 --batch 8
    .venv\\Scripts\\python.exe scripts/train_visdrone_yolo.py --skip-train --skip-eval
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visdrone_tracking.config import default_config, portable_path
from visdrone_tracking.experiments import (
    DEFAULT_DEV_SEQUENCES,
    DEFAULT_HELD_OUT_SEQUENCES,
    run_sequence_batch,
)
from visdrone_tracking.training import (
    DEFAULT_CONF_GRID,
    build_finetuned_config,
    finetune_visdrone_yolov8,
    prepare_visdrone_det_dataset,
    sweep_dev_confidence_thresholds,
)


def parse_args(argv=None):
    """Parse command-line options for dataset prep, training, calibration, and eval."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8s on VisDrone2019-DET and evaluate Dev/Held-Out."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "VisDrone2019-DET",
        help="Directory for VisDrone2019-DET download and YOLO label conversion.",
    )
    parser.add_argument(
        "--mot-val-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "VisDrone2019-MOT-val",
        help="VisDrone2019-MOT-val directory used for strict split-hygiene checks.",
    )
    parser.add_argument(
        "--base-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolov8s.pt",
        help="Starting COCO-pretrained YOLOv8s checkpoint.",
    )
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolov8s_visdrone.pt",
        help="Destination path for the fine-tuned best checkpoint.",
    )
    parser.add_argument(
        "--training-out",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "training" / "yolov8s_visdrone",
        help="Directory for Ultralytics training logs, summary JSON, and curves.",
    )
    parser.add_argument(
        "--eval-out",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "merged_tracking" / "finetuned_eval",
        help="Directory for Dev calibration and full-length MOT-val batch results.",
    )
    parser.add_argument(
        "--two-class",
        action="store_true",
        help="Train on 2 classes only (pedestrian, people) instead of all 10 VisDrone classes.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fallback-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--keep-zips", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Override frozen Dev confidence threshold (only used with --skip-sweep).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap per sequence for smoke testing (default: full length).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Execute dataset preparation, YOLOv8s fine-tuning, Dev calibration, and batch eval."""
    args = parse_args(argv)
    num_classes = 2 if args.two_class else 10

    if not args.skip_train:
        prep = prepare_visdrone_det_dataset(
            args.dataset_dir,
            two_class_only=args.two_class,
            download=not args.no_download,
            delete_zip=not args.keep_zips,
            mot_val_root=args.mot_val_dir,
            project_root=PROJECT_ROOT,
            verbose=True,
        )
        print(
            f"[main] Dataset YAML ready: {prep['yaml_portable']} "
            f"(num_classes={prep['num_classes']})"
        )
        train_summary = finetune_visdrone_yolov8(
            prep["yaml_path"],
            base_weights=args.base_weights,
            output_weights=args.output_weights,
            training_output_dir=args.training_out,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            fallback_batch=args.fallback_batch,
            workers=args.workers,
            amp=True,
            lr0=args.lr0,
            patience=args.patience,
            seed=args.seed,
            project_root=PROJECT_ROOT,
            verbose=True,
        )
        best = train_summary["best_epoch"]
        print(
            f"[main] Saved fine-tuned weights: {train_summary['output_weights']} "
            f"(best epoch {best['epoch']}, mAP50={best['map50']:.3f}, "
            f"mAP50-95={best['map50_95']:.3f})"
        )

    base_cfg = default_config(PROJECT_ROOT)
    base_cfg["visdrone_root"] = str(args.mot_val_dir)
    base_cfg["output_root"] = str(args.eval_out / "runs")

    selected_conf = args.confidence if args.confidence is not None else 0.25
    if not args.skip_sweep:
        sweep_cfg = build_finetuned_config(
            base_cfg,
            args.output_weights,
            num_classes=num_classes,
            person_class=0,
            confidence=min(DEFAULT_CONF_GRID),
        )
        sweep_report = sweep_dev_confidence_thresholds(
            sweep_cfg,
            sequences=DEFAULT_DEV_SEQUENCES,
            held_out_sequences=DEFAULT_HELD_OUT_SEQUENCES,
            thresholds=DEFAULT_CONF_GRID,
            max_frames=args.max_frames,
            output_dir=args.eval_out,
            project_root=PROJECT_ROOT,
            verbose=True,
        )
        selected_conf = sweep_report["selected_confidence"]
        best_op = sweep_report["best_operating_point"]
        print(
            f"[main] Frozen Dev operating point: conf={selected_conf:.2f} "
            f"(Dev Prec={best_op['precision_visible']:.1%}, "
            f"Rec={best_op['recall_visible']:.1%}, "
            f"F1={best_op['f1_visible']:.1%})"
        )

    if not args.skip_eval:
        eval_cfg = build_finetuned_config(
            base_cfg,
            args.output_weights,
            num_classes=num_classes,
            person_class=0,
            confidence=selected_conf,
        )
        batch = run_sequence_batch(
            eval_cfg,
            max_frames=args.max_frames,
            output_dir=args.eval_out,
            dev_sequences=DEFAULT_DEV_SEQUENCES,
            held_out_sequences=DEFAULT_HELD_OUT_SEQUENCES,
            verbose=True,
        )
        print(
            "[main] Saved fine-tuned batch summary:",
            portable_path(batch["json_path"], root=PROJECT_ROOT),
        )


if __name__ == "__main__":
    main()
