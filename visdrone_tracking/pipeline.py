"""Assemble the VisDrone stages as a single-pass streaming tracking pipeline."""

import hashlib
from itertools import chain
import json
from pathlib import Path
import time
import warnings

from .config import portable_path, sanitize_config_paths, validate_config
from .detection import BlobDetector, ModelPreparer, PersonIdentifier
from .diagnostics import BlobDiagnostics, IngestionDiagnostics, render_person_detections
from .geometry import (
    box_corners, enclosing_box, keyframe_canvas_transform, transform_points,
    valid_mask_coverage,
)
from .ingestion import IngestionSession
from .tracking import MultiTracker, TrackingEvaluator, TrackingExporter


def project_detections(detections, processed, min_coverage):
    """Keep oriented measurement corners alongside the clipped canvas box."""
    mapped = []
    for det in detections:
        corners = transform_points(box_corners(det["bbox"]), processed["raw_to_proc"])
        box = enclosing_box(corners, processed["stabilized"].shape)
        if (
            box[2] > 0 and box[3] > 0
            and valid_mask_coverage(processed["valid_mask"], box) >= min_coverage
        ):
            mapped.append({
                **det, "raw_bbox": tuple(det["bbox"]), "bbox": box, "corners": corners,
            })
    return mapped


class TrackingPipeline:
    """Run ingestion, detection, tracking, evaluation, and export for one clip."""

    def __init__(self, cfg, identifier=None):
        """Validate ``cfg`` and optionally accept an injected ``identifier``."""
        self.cfg = validate_config(cfg)
        self.identifier = identifier

    def run(self, *, verbose=True):
        """Execute the full streaming pipeline, marking partial runs on failure."""
        ingestion = IngestionSession(self.cfg)
        try:
            with ingestion:
                return self._run(ingestion, verbose=verbose)
        except BaseException:
            if ingestion.out_dir is not None:
                (ingestion.out_dir / "INCOMPLETE.txt").write_text(
                    "Run failed or was interrupted. These partial outputs are "
                    "not a completed result.",
                    encoding="utf-8",
                )
            raise

    def _run(self, ingestion, *, verbose=True):
        """Stream all frames through blob, person, tracker, and export stages."""
        cfg = self.cfg
        # Verify the input source yields a valid frame before preparing any model.
        first = next(ingestion)
        identifier = self.identifier
        if identifier is None:
            ModelPreparer(cfg["detector"]).prepare()
            identifier = PersonIdentifier(cfg["detector"])

        out_dir = ingestion.out_dir
        source_meta = ingestion.source_meta
        clip_name = source_meta.get("sequence_name") or Path(cfg["source"]).stem
        (out_dir / "run_config.json").write_text(
            json.dumps(sanitize_config_paths(cfg), indent=2), encoding="utf-8"
        )

        blobs = BlobDetector(cfg["blob"])
        evaluator = TrackingEvaluator(ingestion.gt_rows)
        blob_diagnostics = BlobDiagnostics(
            cfg["blob"], has_ground_truth=evaluator.has_ground_truth
        )
        tracker = MultiTracker(cfg["tracking"], source_meta["fps"])
        exporter = TrackingExporter(
            out_dir,
            clip_name,
            export_predicted=cfg["tracking"]["export_predicted_to_visdrone"],
            preview_every=cfg["save_preview_every"],
        )

        previous = None
        frames_since_reset = 0
        total_detections = 0
        max_score = 0.0
        started = time.perf_counter()

        with exporter:
            for packet in chain([first], ingestion):
                processed = packet["processed"]
                record = packet["record"]
                status = processed["alignment_status"]

                if status in ("cut_reset", "keyframe_reset"):
                    blobs.reset()
                    frames_since_reset = 0
                    if status == "cut_reset":
                        tracker.reset(reset_ids=False)
                        evaluator.reset_associations()
                    elif previous is not None:
                        tracker.remap_tracks(
                            keyframe_canvas_transform(previous, record)
                        )

                stabilized = processed["stabilized"]
                valid_mask = processed["valid_mask"]
                uncertain = status == "alignment_uncertain"
                candidates, clean_mask, raw_fg = blobs.detect(
                    stabilized, valid_mask, learning_rate=0 if uncertain else -1,
                )
                warmup = frames_since_reset < cfg["blob"]["warmup_frames"]
                if warmup:
                    candidates = []
                if not uncertain:
                    frames_since_reset += 1

                frame_number = packet["source_frame_num"]
                blob_stats = blob_diagnostics.observe(
                    record,
                    stabilized,
                    valid_mask,
                    raw_fg,
                    clean_mask,
                    candidates,
                    warmup,
                    evaluator.rows_for(frame_number),
                )

                detections = project_detections(
                    identifier.detect(packet["raw"]), processed,
                    cfg["detector"]["min_valid_coverage"],
                )
                detections = blobs.add_motion_evidence(
                    detections, candidates, clean_mask, valid_mask, warmup
                )
                blob_diagnostics.record_motion(detections)
                stats = {**identifier.stats, "after_valid_mask": len(detections)}
                max_score = max(max_score, stats.get("max_person_score", 0.0))
                total_detections += len(detections)

                tracks = tracker.update([] if uncertain else detections)
                observed = exporter.write_frame(packet, tracks, len(detections))
                evaluator.observe(frame_number, detections, observed)
                record.update(
                    blob_warmup=warmup,
                    blobs=candidates,
                    blob_statistics=blob_stats,
                    detector_stats=stats,
                    detections=[
                        {k: v for k, v in det.items() if k not in ("descriptor", "corners")}
                        for det in detections
                    ],
                )
                previous = record
                if verbose and ingestion.num_frames % 50 == 0:
                    print(
                        f"{ingestion.num_frames} frames; {total_detections} person "
                        f"detections; {exporter.track_rows} track rows"
                    )

        ingestion_diagnostics = IngestionDiagnostics(ingestion)
        ingestion_checks = ingestion_diagnostics.verify(verbose=verbose)
        ingestion_diagnostics.render(show=False, save=True, verbose=False)
        blob_diagnostics.render(out_dir=out_dir, show=False, save=True, verbose=False)
        exporter.verify_video(ingestion.num_frames)
        render_person_detections(out_dir, show=False)

        model_path = getattr(identifier, "model_path", None)
        model_hash = (
            hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
            if model_path is not None
            else None
        )
        blob_report = blob_diagnostics.summary()
        summary = {
            "frames": ingestion.num_frames,
            "detections": total_detections,
            "track_rows": exporter.track_rows,
            "blob_candidates": blob_report["candidate_count"],
            "fps": source_meta["fps"],
            "fps_is_assumed": source_meta["fps_is_assumed"],
            "raw_size": ingestion.manifest["raw_size"],
            "alignment_summary": dict(ingestion.status_counts),
            "max_person_score_seen": max_score,
            "detector_backend": cfg["detector"]["backend"],
            "model_sha256": model_hash,
            **evaluator.summary(),
            "blob_visible_recall_post_warmup": blob_report[
                "visible_candidate_recall_post_warmup"
            ],
            "blob_diagnostics": blob_report,
            "elapsed_s": time.perf_counter() - started,
            "official_metrics": False,
            "ingestion_checks": ingestion_checks,
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if total_detections == 0:
            warnings.warn(
                "ZERO person detections. Inspect max_person_score_seen and "
                "frames.jsonl; verify model class/layout, view native frames, "
                "try tile_size=384 and confidence=0.10 on development data. "
                "Do not substitute GT boxes or claim successful person tracking.",
                stacklevel=2,
            )
        if verbose:
            print(json.dumps(summary, indent=2))
            print("Results:", portable_path(out_dir))
        return {
            "output_dir": out_dir,
            "summary": summary,
            "previews": exporter.previews,
            "ingestion": ingestion,
            "manifest": ingestion.manifest,
            "blob_diagnostics": blob_diagnostics,
        }
