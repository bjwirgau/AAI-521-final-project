"""Reusable evaluation, EDA, ablation, and multi-sequence benchmark helpers.

This module centralizes tracking/stabilization ablations, foreground blob
diagnostics, dataset EDA, and multi-sequence dataset benchmarks without
duplicating core pipeline code from ``ingestion``, ``detection``, or ``tracking``.
"""

from collections import Counter, defaultdict
import copy
import csv
import json
from pathlib import Path
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import watershed_ift

from .config import portable_path, validate_config
from .detection import BlobDetector, ModelPreparer, PersonIdentifier
from .detection.blobs import accepted_component_boxes, clean_foreground
from .geometry import (
    box_iou,
    clip_box,
    keyframe_canvas_transform,
    prediction_coverage,
    project_box_array,
    transform_box,
    valid_mask_coverage,
)
from .ingestion import IngestionSession, VisDroneDataset
from .pipeline import TrackingPipeline
from .tracking import MultiTracker, TrackingEvaluator
from .tracking.evaluation import (
    detection_counts,
    fp_category_breakdown,
    matched_pairs,
    metric_summary,
)
from .tracking.export import STATE_COLORS

DEFAULT_DEV_SEQUENCES = (
    "uav0000086_00000_v",
    "uav0000182_00000_v",
    "uav0000339_00001_v",
)
DEFAULT_HELD_OUT_SEQUENCES = (
    "uav0000117_02622_v",
    "uav0000137_00458_v",
    "uav0000268_05773_v",
    "uav0000305_00000_v",
)


def format_markdown_table(headers, rows):
    """Render column headers and row values as a GitHub-flavored Markdown table."""
    lines = [
        "| " + " | ".join(str(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _boxes_on_shared_support(boxes, valid_mask, min_visible_fraction=0.90):
    """Return a boolean mask of XYWH boxes with at least ``min_visible_fraction`` valid."""
    if not len(boxes):
        return np.zeros(0, dtype=bool)
    low = np.floor(boxes[:, :2]).astype(int)
    high = np.ceil(boxes[:, :2] + boxes[:, 2:]).astype(int)
    x0, y0 = np.clip(low, 0, valid_mask.shape[::-1]).T
    x1, y1 = np.clip(high, 0, valid_mask.shape[::-1]).T
    integral = cv2.integral((valid_mask == 255).astype(np.uint8))
    visible = integral[y1, x1] - integral[y1, x0] - integral[y0, x1] + integral[y0, x0]
    area = np.prod(high - low, axis=1)
    return (area > 0) & (visible >= min_visible_fraction * area)


def _find_occlusion_events(gt_timeline, max_lost_frames):
    """Identify contiguous heavy-occlusion spans bounded by visible observations."""
    events = []
    for gt_id, frame_to_occ in gt_timeline.items():
        frames = sorted(frame_to_occ.keys())
        idx = 0
        while idx < len(frames):
            if frame_to_occ[frames[idx]] == 2:
                end_idx = idx
                while end_idx < len(frames) and frame_to_occ[frames[end_idx]] == 2:
                    end_idx += 1
                start_occ = frames[idx]
                end_occ = frames[end_idx - 1]
                duration = end_occ - start_occ + 1
                if (
                    idx > 0
                    and end_idx < len(frames)
                    and 2 <= duration <= max_lost_frames
                ):
                    events.append(
                        (
                            gt_id,
                            frames[idx - 1],
                            start_occ,
                            end_occ,
                            frames[end_idx],
                            duration,
                        )
                    )
                idx = end_idx
            else:
                idx += 1
    return events


def evaluate_occlusion_recovery(cfg, *, min_match_iou=0.30, capture_storyboard=True):
    """Verify tracker continuity across real labeled heavy occlusions (oracle GT inputs).

    Streams the configured VisDrone sequence through ``IngestionSession`` and
    feeds visible ground-truth pedestrian boxes (``occlusion < 2``) into
    ``MultiTracker`` while withholding heavy-occlusion frames (``occlusion == 2``).
    Measures ID retention before/after occlusion, confirms predicted rows carry
    no detection score, and verifies inverse raw-coordinate projection accuracy.
    """
    run_cfg = copy.deepcopy(validate_config(cfg))
    run_cfg["ingestion"]["cache_frames"] = "none"
    run_cfg["ingestion"]["save_diagnostic_figure"] = False

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_cfg["output_root"] = tmp_dir
        with IngestionSession(run_cfg) as session:
            if session.gt_rows is None:
                raise ValueError(
                    "Occlusion-recovery evaluation requires ground-truth annotations."
                )

            fps = float(session.source_meta["fps"])
            target_cats = set(run_cfg["target_categories"])
            gt_visible = defaultdict(list)
            gt_timeline = defaultdict(dict)
            gt_box_lookup = {}

            for row in session.gt_rows:
                if row["score"] != 1 or row["category"] not in target_cats:
                    continue
                frame_num = int(row["frame"])
                gt_id = int(row["gt_id"])
                occ = int(row["occlusion"])
                box = (
                    float(row["left"]),
                    float(row["top"]),
                    float(row["width"]),
                    float(row["height"]),
                )
                gt_timeline[gt_id][frame_num] = occ
                if occ < 2:
                    gt_visible[frame_num].append((gt_id, box))
                    gt_box_lookup[(frame_num, gt_id)] = box

            max_lost_frames = round(fps * run_cfg["tracking"]["max_lost_seconds"])
            occ_events = _find_occlusion_events(gt_timeline, max_lost_frames)
            storyboard_frames = set()
            if capture_storyboard:
                for _, f_before, f_start, f_end, f_after, _ in occ_events:
                    storyboard_frames.update(
                        (f_before, (f_start + f_end) // 2, f_after)
                    )

            iso_cfg = {**run_cfg["tracking"], "use_appearance": False}
            tracker = MultiTracker(iso_cfg, fps=fps)
            tracks_by_frame = defaultdict(list)
            cached_frames = {}
            previous_record = None
            raw_shape = None
            proc_shape = None
            predicted_score_clean = True

            for packet in session:
                processed = packet["processed"]
                record = packet["record"]
                frame_num = packet["source_frame_num"]
                raw_shape = packet["raw"].shape[:2]
                proc_shape = processed["stabilized"].shape[:2]

                status = processed["alignment_status"]
                if status == "cut_reset":
                    tracker.reset(reset_ids=False)
                elif status == "keyframe_reset" and previous_record is not None:
                    tracker.remap_tracks(
                        keyframe_canvas_transform(previous_record, record)
                    )

                fwd = processed["raw_to_proc"]
                inv = processed["proc_to_raw"]
                dets = [
                    {
                        "bbox": transform_box(gt_box, fwd, clip_shape=proc_shape),
                        "score": 1.0,
                        "label": "pedestrian_gt",
                        "category": 1,
                        "descriptor": None,
                    }
                    for _, gt_box in gt_visible.get(frame_num, [])
                ]
                active_tracks = tracker.update(dets)
                for track in active_tracks:
                    state = track.state
                    score = 1.0 if state != "predicted" else ""
                    if state == "predicted" and score != "":
                        predicted_score_clean = False
                    raw_box = transform_box(track.box, inv, clip_shape=raw_shape)
                    tracks_by_frame[frame_num].append(
                        {
                            "frame": frame_num,
                            "track_id": track.id,
                            "state": state,
                            "proc_box": track.box,
                            "raw_box": raw_box,
                            "score": score,
                        }
                    )

                if frame_num in storyboard_frames:
                    cached_frames[frame_num] = processed["stabilized"].copy()
                previous_record = record

    def _match_track_id(frame_num, gt_box):
        best_iou = 0.0
        best_id = None
        for row in tracks_by_frame.get(frame_num, []):
            if row["state"] != "observed":
                continue
            overlap = box_iou(gt_box, row["raw_box"])
            if overlap > best_iou:
                best_iou = overlap
                best_id = row["track_id"]
        return best_id if best_iou >= min_match_iou else None

    evaluable = 0
    recovered = []
    for gt_id, f_before, f_start, f_end, f_after, duration in occ_events:
        tid_before = _match_track_id(f_before, gt_box_lookup[(f_before, gt_id)])
        tid_after = _match_track_id(f_after, gt_box_lookup[(f_after, gt_id)])
        if tid_before is None:
            continue
        evaluable += 1
        f_mid = (f_start + f_end) // 2
        was_predicted = any(
            row["track_id"] == tid_before and row["state"] == "predicted"
            for row in tracks_by_frame.get(f_mid, [])
        )
        if tid_after == tid_before and was_predicted:
            recovered.append(
                {
                    "gt_id": gt_id,
                    "track_id": tid_before,
                    "frame_before": f_before,
                    "frame_mid": f_mid,
                    "frame_after": f_after,
                    "duration_frames": duration,
                }
            )

    # Measure inverse raw-coordinate projection accuracy on a post-confirmation frame.
    observed_frames = [
        f_num
        for f_num in sorted(tracks_by_frame)
        if gt_visible.get(f_num)
        and any(row["state"] == "observed" for row in tracks_by_frame[f_num])
    ]
    check_frame = next(
        (f_num for f_num in observed_frames if f_num >= 25),
        observed_frames[-1] if observed_frames else None,
    )
    round_trip_ious = []
    if check_frame is not None:
        obs_boxes = [
            row["raw_box"]
            for row in tracks_by_frame[check_frame]
            if row["state"] == "observed"
        ]
        for _, gt_box in gt_visible.get(check_frame, []):
            if obs_boxes:
                round_trip_ious.append(max(box_iou(gt_box, box) for box in obs_boxes))

    storyboard = None
    if capture_storyboard and recovered and proc_shape is not None:
        best_event = max(recovered, key=lambda item: item["duration_frames"])
        proc_h, proc_w = proc_shape
        panels = []
        for frame_num, title in (
            (
                best_event["frame_before"],
                f"Before occlusion (Frame {best_event['frame_before']}, OBS)",
            ),
            (
                best_event["frame_mid"],
                f"During occlusion (Frame {best_event['frame_mid']}, PRED)",
            ),
            (
                best_event["frame_after"],
                f"After occlusion (Frame {best_event['frame_after']}, "
                f"Recovered ID {best_event['track_id']})",
            ),
        ):
            frame_img = cached_frames.get(frame_num)
            match_row = next(
                (
                    row
                    for row in tracks_by_frame[frame_num]
                    if row["track_id"] == best_event["track_id"]
                ),
                None,
            )
            if frame_img is None or match_row is None:
                continue
            canvas = frame_img.copy()
            bx, by, bw, bh = match_row["proc_box"]
            color = STATE_COLORS[match_row["state"]]
            cv2.rectangle(
                canvas,
                (int(bx), int(by)),
                (int(bx + bw), int(by + bh)),
                color,
                2,
            )
            cv2.putText(
                canvas,
                f"ID {best_event['track_id']} [{match_row['state'].upper()}]",
                (max(2, int(bx)), max(14, int(by) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
            cx = int(bx + bw / 2.0)
            cy = int(by + bh / 2.0)
            x1, x2 = max(0, cx - 130), min(proc_w, cx + 130)
            y1, y2 = max(0, cy - 90), min(proc_h, cy + 90)
            panels.append((title, canvas[y1:y2, x1:x2]))
        if len(panels) == 3:
            storyboard = {"event": best_event, "panels": panels}

    return {
        "sequence": run_cfg.get("visdrone_sequence"),
        "candidate_events": len(occ_events),
        "evaluable_events": evaluable,
        "recovered_events": len(recovered),
        "recovery_rate": len(recovered) / evaluable if evaluable else None,
        "predicted_score_clean": predicted_score_clean,
        "inverse_check_frame": check_frame,
        "mean_inverse_iou": (
            float(np.mean(round_trip_ious)) if round_trip_ious else None
        ),
        "events": recovered,
        "storyboard": storyboard,
    }


def _replay_tracker_ablation(
    cached_stream,
    gt_rows,
    fps,
    tracking_cfg,
    label_name,
):
    """Replay cached preprocessed frames and detections through ``MultiTracker``."""
    tracker = MultiTracker(tracking_cfg, fps=fps)
    evaluator = TrackingEvaluator(gt_rows)
    previous_record = None
    observed_rows = 0
    predicted_rows = 0
    tentative_rows = 0
    confirmed_ids = set()

    for frame_num, record, raw_shape, detections in cached_stream:
        status = record["alignment_status"]
        if status == "cut_reset":
            tracker.reset(reset_ids=False)
            evaluator.reset_associations()
        elif status == "keyframe_reset" and previous_record is not None:
            tracker.remap_tracks(keyframe_canvas_transform(previous_record, record))

        tracks = tracker.update(detections)
        observed = []
        proc_to_raw = np.asarray(record["proc_to_raw"], dtype=np.float64)
        for track in tracks:
            state = track.state
            if state == "observed":
                observed_rows += 1
                confirmed_ids.add(track.id)
                box = (
                    clip_box(track.raw_observation, raw_shape)
                    if track.raw_observation is not None
                    else transform_box(track.box, proc_to_raw, raw_shape)
                )
                observed.append((track.id, box))
            elif state == "predicted":
                predicted_rows += 1
                confirmed_ids.add(track.id)
            else:
                tentative_rows += 1

        evaluator.observe(frame_num, detections, observed)
        previous_record = record

    ev_summary = evaluator.summary()
    mot = ev_summary["diagnostic_tracking_mot"] or {}
    return {
        "variant": label_name,
        "use_appearance": bool(tracking_cfg["use_appearance"]),
        "max_lost_seconds": float(tracking_cfg["max_lost_seconds"]),
        "unique_confirmed_tracks": len(confirmed_ids),
        "observed_rows": observed_rows,
        "predicted_rows": predicted_rows,
        "tentative_rows": tentative_rows,
        "id_switches": ev_summary["diagnostic_id_switches"],
        "matched_observations": ev_summary["diagnostic_id_matched_observations"],
        "mota": mot.get("mota"),
        "idf1": mot.get("idf1"),
        "frag": mot.get("frag"),
        "mt": mot.get("mt"),
        "pt": mot.get("pt"),
        "ml": mot.get("ml"),
    }


def run_tracking_ablations(
    base_cfg,
    *,
    concealment_seconds=(0.5, 1.0, 2.0),
    max_frames=None,
    identifier=None,
):
    """Run tracking and stabilization ablations without duplicating detection work.

    1. **Stabilization ON vs. OFF**: Compares full ingestion + tracking behavior
       with camera stabilization enabled vs. disabled.
    2. **Association & Concealment Ablations** (on the stabilized stream, reusing
       identical person detections for apples-to-apples comparison):
       - Motion-only (``use_appearance=False``) vs. motion + HSV appearance.
       - Concealment budget sweep across ``concealment_seconds``.
    """
    cfg = copy.deepcopy(validate_config(base_cfg))
    if max_frames is not None:
        cfg["max_frames"] = int(max_frames)
    cfg["ingestion"]["cache_frames"] = "none"
    cfg["ingestion"]["save_diagnostic_figure"] = False

    if identifier is None:
        ModelPreparer(cfg["detector"]).prepare()
        identifier = PersonIdentifier(cfg["detector"])

    # Run the detector once on raw frames and cache raw detections per frame index.
    stabilization_rows = []
    cached_raw_dets = {}
    stabilized_stream = []
    gt_rows_ref = None
    fps_ref = float(cfg["jpg_fps"])

    for stab_enabled in (True, False):
        mode_cfg = copy.deepcopy(cfg)
        mode_cfg["stabilize"] = stab_enabled
        with tempfile.TemporaryDirectory() as tmp_dir:
            mode_cfg["output_root"] = tmp_dir
            with IngestionSession(mode_cfg) as session:
                gt_rows_ref = session.gt_rows
                fps_ref = float(session.source_meta["fps"])
                min_cov = mode_cfg["detector"]["min_valid_coverage"]
                stream_records = []
                for packet in session:
                    f_num = packet["source_frame_num"]
                    if f_num not in cached_raw_dets:
                        cached_raw_dets[f_num] = identifier.detect(packet["raw"])
                    processed = packet["processed"]
                    projected = []
                    for det in cached_raw_dets[f_num]:
                        box = transform_box(
                            det["bbox"],
                            processed["raw_to_proc"],
                            processed["stabilized"].shape,
                        )
                        if (
                            box[2] > 0
                            and box[3] > 0
                            and valid_mask_coverage(processed["valid_mask"], box)
                            >= min_cov
                        ):
                            projected.append(
                                {**det, "raw_bbox": tuple(det["bbox"]), "bbox": box}
                            )
                    stream_records.append(
                        (f_num, dict(packet["record"]), packet["raw"].shape, projected)
                    )

                resets = sum(
                    session.status_counts.get(k, 0)
                    for k in ("cut_reset", "keyframe_reset")
                )

        result = _replay_tracker_ablation(
            stream_records,
            gt_rows_ref,
            fps_ref,
            mode_cfg["tracking"],
            "Stabilized" if stab_enabled else "Unstabilized",
        )
        result["alignment_resets"] = resets
        stabilization_rows.append(result)
        if stab_enabled:
            stabilized_stream = stream_records

    # Motion-only vs. motion + appearance ablation on identical detections.
    appearance_rows = []
    for use_app, name in (
        (False, "Motion only (Kalman)"),
        (True, "Motion + HSV histogram"),
    ):
        trk_cfg = {**cfg["tracking"], "use_appearance": use_app}
        appearance_rows.append(
            _replay_tracker_ablation(
                stabilized_stream, gt_rows_ref, fps_ref, trk_cfg, name
            )
        )

    # Concealment-duration sweep on identical detections.
    concealment_rows = []
    for seconds in concealment_seconds:
        trk_cfg = {**cfg["tracking"], "max_lost_seconds": float(seconds)}
        concealment_rows.append(
            _replay_tracker_ablation(
                stabilized_stream,
                gt_rows_ref,
                fps_ref,
                trk_cfg,
                f"max_lost={seconds:.1f}s",
            )
        )

    return {
        "sequence": cfg.get("visdrone_sequence"),
        "frames": len(stabilized_stream),
        "stabilization_ablation": stabilization_rows,
        "appearance_ablation": appearance_rows,
        "concealment_sweep": concealment_rows,
    }


def split_component_watershed(box, component_mask, core_fraction, blob_cfg):
    """Attempt marker-controlled watershed splitting on a single connected component.

    Returns accepted child ``(box, region_mask)`` tuples when at least two
    children pass ``blob_cfg`` area/aspect constraints; otherwise returns the
    original parent.
    """
    padded = np.pad(component_mask.astype(bool), 1)
    distance = cv2.distanceTransform(padded.astype(np.uint8), cv2.DIST_L2, 5)
    peak = float(distance.max())
    if peak <= 0.0:
        return [(box, component_mask)]

    normalized = distance / peak
    cores = ((normalized >= core_fraction) & padded).astype(np.uint8)
    label_count, markers = cv2.connectedComponents(cores)
    if label_count <= 2:
        return [(box, component_mask)]

    markers[~padded] = -1
    terrain = np.round(255.0 * (1.0 - normalized)).astype(np.uint8)
    labels = watershed_ift(
        terrain, markers, structure=np.ones((3, 3), dtype=np.uint8)
    )

    origin_x, origin_y, _, _ = box
    pieces = []
    for label_id in range(1, label_count):
        region = ((labels == label_id) & padded)[1:-1, 1:-1]
        area = int(region.sum())
        if not blob_cfg["min_area"] <= area <= blob_cfg["max_area"]:
            continue
        left, top, width, height = cv2.boundingRect(region.astype(np.uint8))
        if blob_cfg["min_aspect"] <= width / max(height, 1) <= blob_cfg["max_aspect"]:
            child_box = (origin_x + left, origin_y + top, width, height)
            pieces.append((child_box, region[top : top + height, left : left + width]))
    return pieces if len(pieces) >= 2 else [(box, component_mask)]


def evaluate_watershed_trial(
    clean_mask,
    boxes,
    gt_boxes,
    blob_cfg,
    *,
    core_fractions=(0.45, 0.55, 0.65),
    min_iou=0.30,
):
    """Compare baseline connected components vs. watershed across ``core_fractions``."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean_mask)
    components = []
    for box in boxes:
        x, y, width, height = map(int, box)
        matches = np.flatnonzero(
            np.all(stats[1:, :4] == np.array([x, y, width, height]), axis=1)
        )
        if matches.size:
            comp_id = int(matches[0]) + 1
            region = labels[y : y + height, x : x + width] == comp_id
            components.append(((x, y, width, height), region))

    def _score(pieces):
        pred_boxes = [item[0] for item in pieces]
        return len(pred_boxes), len(matched_pairs(pred_boxes, gt_boxes, threshold=min_iou))

    base_count, base_matches = _score(components)
    rows = [
        {
            "setting": "Connected components (baseline)",
            "boxes": base_count,
            "matched_gt": base_matches,
            "gt_count": len(gt_boxes),
        }
    ]
    for fraction in core_fractions:
        split_pieces = [
            child
            for box, region in components
            for child in split_component_watershed(box, region, fraction, blob_cfg)
        ]
        count, matched = _score(split_pieces)
        rows.append(
            {
                "setting": f"Watershed ({fraction:.2f} core)",
                "boxes": count,
                "matched_gt": matched,
                "gt_count": len(gt_boxes),
            }
        )
    return rows


def evaluate_blob_stabilization_sweep(
    cfg,
    *,
    kernels=(1, 3, 5),
    min_areas=(15, 30, 60),
    size_edges=(500, 1500),
    min_iou=0.30,
    max_frames=None,
):
    """Run the paired stabilized vs. unstabilized blob & shadow ablation.

    Streams frames directly through ``IngestionSession`` (no intermediate frame
    dumping needed), evaluates every ``(mode, kernel, min_area)`` combination on
    shared valid support in unstabilized resized coordinates, and quantifies
    MOG2 shadow-pixel impact on ground-truth pedestrians.
    """
    run_cfg = copy.deepcopy(validate_config(cfg))
    run_cfg["stabilize"] = True
    if max_frames is not None:
        run_cfg["max_frames"] = int(max_frames)
    run_cfg["ingestion"]["cache_frames"] = "none"
    run_cfg["ingestion"]["save_diagnostic_figure"] = False

    blob_cfg = run_cfg["blob"]
    input_modes = ("Stabilized", "Unstabilized")
    detectors = {mode: BlobDetector(blob_cfg) for mode in input_modes}
    area_cfgs = {area: {**blob_cfg, "min_area": area} for area in min_areas}
    grid = {
        (mode, kernel, area): {"hits": np.zeros(3, dtype=int), "candidates": 0}
        for mode in input_modes
        for kernel in kernels
        for area in min_areas
    }
    totals = np.zeros(3, dtype=int)
    scored_frames = 0
    age = 0
    shadow_stats = {
        mode: {"gt_valid_px": 0, "gt_shadow_px": 0, "reject_fg_px": 0, "keep_fg_px": 0}
        for mode in input_modes
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        run_cfg["output_root"] = tmp_dir
        with IngestionSession(run_cfg) as session:
            gt_by_frame = defaultdict(list)
            for row in session.gt_rows or []:
                if row["score"] == 1 and row["category"] == 1 and row["occlusion"] < 2:
                    gt_by_frame[row["frame"]].append(
                        (row["left"], row["top"], row["width"], row["height"])
                    )

            for packet in session:
                processed = packet["processed"]
                status = processed["alignment_status"]
                if status in ("cut_reset", "keyframe_reset"):
                    for detector in detectors.values():
                        detector.reset()
                    age = 0

                frames = {
                    "Stabilized": processed["stabilized"],
                    "Unstabilized": processed["resized"],
                }
                stab_valid = processed["valid_mask"]
                raw_to_resized = np.linalg.inv(processed["resized_to_raw"])
                stab_to_resized = raw_to_resized @ processed["proc_to_raw"]
                shared_valid = cv2.warpPerspective(
                    stab_valid,
                    stab_to_resized,
                    frames["Unstabilized"].shape[1::-1],
                    flags=cv2.INTER_NEAREST,
                )
                valid_masks = {"Stabilized": stab_valid, "Unstabilized": shared_valid}
                raw_fg = {
                    mode: detectors[mode].bg.apply(frames[mode])
                    for mode in input_modes
                }

                age += 1
                if age <= blob_cfg["warmup_frames"]:
                    continue

                scored_frames += 1
                gt_raw = gt_by_frame.get(packet["source_frame_num"], [])
                targets = project_box_array(gt_raw, raw_to_resized)
                if len(targets):
                    targets = targets[_boxes_on_shared_support(targets, shared_valid)]
                bins = (
                    np.digitize(targets[:, 2:].prod(axis=1), size_edges)
                    if len(targets)
                    else np.empty(0, dtype=int)
                )
                totals += np.bincount(bins, minlength=3)
                target_list = [tuple(box) for box in targets]

                for mode in input_modes:
                    # Shadow-rejection statistics on the default 3x3 kernel.
                    raw_to_mode = (
                        processed["raw_to_proc"]
                        if mode == "Stabilized"
                        else raw_to_resized
                    )
                    mode_gt = project_box_array(gt_raw, raw_to_mode)
                    rejected_default = clean_foreground(
                        raw_fg[mode],
                        valid_masks[mode],
                        blob_cfg["morph_kernel_size"],
                        blob_cfg["close_iterations"],
                        keep_shadows=False,
                    )
                    kept_default = clean_foreground(
                        raw_fg[mode],
                        valid_masks[mode],
                        blob_cfg["morph_kernel_size"],
                        blob_cfg["close_iterations"],
                        keep_shadows=True,
                    )
                    shadow_stats[mode]["reject_fg_px"] += int(
                        np.count_nonzero(rejected_default)
                    )
                    shadow_stats[mode]["keep_fg_px"] += int(
                        np.count_nonzero(kept_default)
                    )
                    img_h, img_w = raw_fg[mode].shape[:2]
                    for box in mode_gt:
                        x0 = max(0, int(np.floor(box[0])))
                        y0 = max(0, int(np.floor(box[1])))
                        x1 = min(img_w, int(np.ceil(box[0] + box[2])))
                        y1 = min(img_h, int(np.ceil(box[1] + box[3])))
                        if x1 > x0 and y1 > y0:
                            val_box = valid_masks[mode][y0:y1, x0:x1] == 255
                            shadow_stats[mode]["gt_valid_px"] += int(val_box.sum())
                            shadow_stats[mode]["gt_shadow_px"] += int(
                                ((raw_fg[mode][y0:y1, x0:x1] == 127) & val_box).sum()
                            )

                    for kernel in kernels:
                        cleaned = clean_foreground(
                            raw_fg[mode],
                            valid_masks[mode],
                            kernel,
                            blob_cfg["close_iterations"],
                        )
                        _, _, stats, _ = cv2.connectedComponentsWithStats(cleaned)
                        for area, area_cfg in area_cfgs.items():
                            boxes = accepted_component_boxes(stats, area_cfg)
                            cell = grid[(mode, kernel, area)]
                            cell["candidates"] += len(boxes)
                            if not boxes or not target_list:
                                continue
                            if mode == "Stabilized":
                                mapped = project_box_array(boxes, stab_to_resized)
                                pred_list = [tuple(box) for box in mapped]
                            else:
                                pred_list = [tuple(map(float, box)) for box in boxes]
                            pairs = matched_pairs(
                                pred_list, target_list, threshold=min_iou
                            )
                            matched_gt = [gt_idx for _, gt_idx, _ in pairs]
                            if matched_gt:
                                cell["hits"] += np.bincount(
                                    bins[matched_gt], minlength=3
                                )

    summary_rows = []
    for kernel in kernels:
        for area in min_areas:
            for mode in input_modes:
                cell = grid[(mode, kernel, area)]
                hits = cell["hits"]
                summary_rows.append(
                    {
                        "mode": mode,
                        "kernel": f"{kernel}x{kernel}",
                        "min_area": area,
                        "small_recall": (
                            float(hits[0] / totals[0]) if totals[0] else None
                        ),
                        "medium_recall": (
                            float(hits[1] / totals[1]) if totals[1] else None
                        ),
                        "large_recall": (
                            float(hits[2] / totals[2]) if totals[2] else None
                        ),
                        "pooled_recall": (
                            float(hits.sum() / totals.sum()) if totals.sum() else None
                        ),
                        "candidates_per_frame": cell["candidates"] / max(scored_frames, 1),
                    }
                )

    for mode, stats_dict in shadow_stats.items():
        valid_px = stats_dict["gt_valid_px"]
        stats_dict["gt_shadow_fraction"] = (
            stats_dict["gt_shadow_px"] / valid_px if valid_px else None
        )

    return {
        "sequence": run_cfg.get("visdrone_sequence"),
        "scored_frames": scored_frames,
        "size_bin_totals": {
            "small": int(totals[0]),
            "medium": int(totals[1]),
            "large": int(totals[2]),
        },
        "sweep_rows": summary_rows,
        "shadow_ablation": shadow_stats,
    }


def summarize_visdrone_dataset(
    visdrone_root,
    *,
    dev_sequences=DEFAULT_DEV_SEQUENCES,
    held_out_sequences=DEFAULT_HELD_OUT_SEQUENCES,
    detector_input_size=640,
):
    """Collect sequence-level EDA tables and distributions for a VisDrone-MOT split."""
    dataset = VisDroneDataset(visdrone_root)
    seq_names = dataset.list_sequences()
    dev_set = set(dev_sequences or ())
    held_out_set = set(held_out_sequences or ())

    seq_rows = []
    all_ped_areas = []
    native_short_sides = []
    downscaled_short_sides = []
    occ_counts = Counter()
    trunc_counts = Counter()
    per_frame_counts = {}

    for seq_name in seq_names:
        seq_dir, jpgs, ann_path = dataset.resolve(seq_name)
        first = cv2.imread(str(jpgs[0]))
        if first is None:
            raise ValueError(f"Unreadable first frame: {jpgs[0]}")
        height, width = first.shape[:2]
        rows = dataset.load_annotations(ann_path) if ann_path is not None else []

        ped_rows = [r for r in rows if r["score"] == 1 and r["category"] == 1]
        ppl_rows = [r for r in rows if r["score"] == 1 and r["category"] == 2]
        other_rows = [r for r in rows if r["score"] == 1 and r["category"] >= 3]
        ign_rows = [r for r in rows if r["score"] == 0 or r["category"] == 0]

        areas = [r["width"] * r["height"] for r in ped_rows]
        widths = [r["width"] for r in ped_rows]
        heights = [r["height"] for r in ped_rows]
        all_ped_areas.extend(areas)

        # Measure native pedestrian shorter side vs. full-frame 640px letterboxing.
        scale_full = min(detector_input_size / width, detector_input_size / height)
        seq_native_short = [min(r["width"], r["height"]) for r in ped_rows]
        seq_down_short = [s * scale_full for s in seq_native_short]
        native_short_sides.extend(seq_native_short)
        downscaled_short_sides.extend(seq_down_short)

        tiny_untiled = sum(s < 16.0 for s in seq_down_short)
        small_native = sum(area < 500.0 for area in areas)
        heavy_occ = sum(r["occlusion"] == 2 for r in ped_rows)
        partial_occ = sum(r["occlusion"] == 1 for r in ped_rows)
        for row in ped_rows:
            occ_counts[row["occlusion"]] += 1
            trunc_counts[row["truncation"]] += 1

        frame_ped_counter = Counter(r["frame"] for r in ped_rows)
        counts_series = [frame_ped_counter.get(f, 0) for f in range(1, len(jpgs) + 1)]
        per_frame_counts[seq_name] = counts_series
        active_frames = sorted(frame_ped_counter)

        split_label = (
            "Dev"
            if seq_name in dev_set
            else ("Held-Out" if seq_name in held_out_set else "Other")
        )
        med_w = float(np.median(widths)) if widths else 0.0
        med_h = float(np.median(heights)) if heights else 0.0
        seq_rows.append(
            {
                "sequence": seq_name,
                "split": split_label,
                "frames": len(jpgs),
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "pedestrian_rows": len(ped_rows),
                "people_rows": len(ppl_rows),
                "other_object_rows": len(other_rows),
                "ignored_rows": len(ign_rows),
                "unique_ped_ids": len({r["gt_id"] for r in ped_rows}),
                "heavy_occlusion_rows": heavy_occ,
                "partial_occlusion_rows": partial_occ,
                "heavy_occlusion_pct": heavy_occ / len(ped_rows) if ped_rows else 0.0,
                "median_ped_w": med_w,
                "median_ped_h": med_h,
                "median_box_wh": f"{med_w:.0f}x{med_h:.0f} px" if ped_rows else "—",
                "median_ped_area_px2": float(np.median(areas)) if areas else 0.0,
                "median_short_side_640": (
                    float(np.median(seq_down_short)) if seq_down_short else 0.0
                ),
                "small_ped_pct": small_native / len(ped_rows) if ped_rows else 0.0,
                "tiny_untiled_pct": tiny_untiled / len(ped_rows) if ped_rows else 0.0,
                "active_ped_frames": len(active_frames),
                "first_ped_frame": active_frames[0] if active_frames else None,
                "last_ped_frame": active_frames[-1] if active_frames else None,
                "mean_peds_per_frame": float(np.mean(counts_series))
                if counts_series
                else 0.0,
            }
        )

    return {
        "sequences": seq_rows,
        "total_frames": sum(r["frames"] for r in seq_rows),
        "total_ped_rows": sum(r["pedestrian_rows"] for r in seq_rows),
        "total_people_rows": sum(r["people_rows"] for r in seq_rows),
        "total_unique_ped_ids": sum(r["unique_ped_ids"] for r in seq_rows),
        "ped_areas": all_ped_areas,
        "native_short_sides": native_short_sides,
        "downscaled_short_sides": downscaled_short_sides,
        "occlusion_counts": dict(occ_counts),
        "truncation_counts": dict(trunc_counts),
        "per_frame_counts": per_frame_counts,
        "detector_input_size": detector_input_size,
    }


def plot_visdrone_eda(eda_summary, *, show=True):
    """Render a compact 4-panel EDA figure covering box scale, classes, occlusion, density."""
    rows = eda_summary["sequences"]
    short_names = [
        f"{r['sequence'].replace('uav0000', '')} ({r['split'][0]})" for r in rows
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=95)

    # Panel 1: Native vs. full-frame 640px downscaled pedestrian shorter side (px).
    nat = np.asarray(eda_summary["native_short_sides"], dtype=float)
    down = np.asarray(eda_summary["downscaled_short_sides"], dtype=float)
    if nat.size:
        upper = float(np.percentile(nat, 99))
        bins = np.linspace(0.0, max(upper, 32.0), 36)
        axes[0, 0].hist(
            nat, bins=bins, color="#3b7ddd", alpha=0.65, edgecolor="white", label=f"Native frame (median {np.median(nat):.0f} px)"
        )
        axes[0, 0].hist(
            down, bins=bins, color="#ff7f0e", alpha=0.70, edgecolor="white", label=f"Full-frame @ 640px (median {np.median(down):.0f} px)"
        )
        axes[0, 0].axvline(16.0, color="#d62728", linestyle="--", linewidth=1.6, label="16 px small-object threshold")
        axes[0, 0].set_title("Pedestrian Shorter Side: Native vs. Untiled 640px")
        axes[0, 0].set_xlabel("Pedestrian box shorter side (pixels)")
        axes[0, 0].set_ylabel("Annotation count")
        axes[0, 0].legend(fontsize=8)

    # Panel 2: Class composition across sequences (Cat 1 vs Cat 2 vs Vehicles vs Ignore).
    x_pos = np.arange(len(rows))
    ped_vals = np.array([r["pedestrian_rows"] for r in rows])
    ppl_vals = np.array([r["people_rows"] for r in rows])
    oth_vals = np.array([r["other_object_rows"] for r in rows])
    ign_vals = np.array([r["ignored_rows"] for r in rows])
    axes[0, 1].bar(x_pos, ped_vals, label="Cat 1: pedestrian", color="#2ca02c")
    axes[0, 1].bar(x_pos, ppl_vals, bottom=ped_vals, label="Cat 2: people", color="#ff7f0e")
    axes[0, 1].bar(
        x_pos, oth_vals, bottom=ped_vals + ppl_vals, label="Cat 3-10: vehicles/other", color="#7f7f7f"
    )
    axes[0, 1].bar(
        x_pos,
        ign_vals,
        bottom=ped_vals + ppl_vals + oth_vals,
        label="Cat 0 / score=0: ignore",
        color="#d62728",
    )
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(short_names, rotation=22, ha="right", fontsize=8)
    axes[0, 1].set_ylabel("Annotation boxes")
    axes[0, 1].set_title("VisDrone Annotation Breakdown (D=Dev, H=Held-Out)")
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Pedestrian occlusion & truncation breakdown.
    occ = eda_summary["occlusion_counts"]
    trunc = eda_summary["truncation_counts"]
    occ_labels = ["No occ (0)", "Partial (1)", "Heavy (2)"]
    occ_vals = [occ.get(0, 0), occ.get(1, 0), occ.get(2, 0)]
    axes[1, 0].bar(occ_labels, occ_vals, color=["#2ca02c", "#f0ad4e", "#d9534f"])
    axes[1, 0].set_ylim(0, max(occ_vals, default=1) * 1.20)
    total_occ = max(sum(occ_vals), 1)
    for idx, val in enumerate(occ_vals):
        axes[1, 0].text(
            idx,
            val + max(occ_vals) * 0.02,
            f"{val:,}\n({val / total_occ:.1%})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    trunc_pos = sum(v for k, v in trunc.items() if k > 0)
    axes[1, 0].set_title(
        f"Pedestrian Occlusion Severity (truncated={trunc_pos / total_occ:.1%})"
    )
    axes[1, 0].set_ylabel("Pedestrian boxes")

    # Panel 4: Per-frame pedestrian density distribution per sequence.
    density_series = [eda_summary["per_frame_counts"][r["sequence"]] for r in rows]
    axes[1, 1].boxplot(density_series, tick_labels=short_names, showfliers=False)
    axes[1, 1].tick_params(axis="x", rotation=22, labelsize=8)
    axes[1, 1].set_ylabel("Pedestrians per frame (Cat 1)")
    axes[1, 1].set_title("Per-Frame Pedestrian Density (D=Dev, H=Held-Out)")

    fig.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def evaluate_end_to_end_occlusion(
    run_dir,
    gt_rows,
    *,
    fps=30.0,
    max_lost_seconds=1.5,
    min_gap_frames=3,
    match_iou=0.30,
    boundary_tolerance=3,
):
    """Evaluate real end-to-end continuity on actual exported tracks in ``tracks.csv``.

    Measures two complementary real-detector continuity regimes without re-running
    YOLO:
      1. Labeled VisDrone heavy-occlusion spans (``occlusion == 2``) with a small
         frame tolerance around re-entry.
      2. Real detector-dropout coasting gaps (confirmed tracks transitioning
         ``observed -> predicted (>= min_gap_frames) -> observed``), stratified by
         gap length and checked against ground-truth ``gt_id``.
    """
    tracks_csv = Path(run_dir) / "tracks.csv"
    if not tracks_csv.is_file():
        raise FileNotFoundError(f"Expected tracks.csv in {run_dir}")

    obs_by_frame = defaultdict(list)
    track_history = defaultdict(list)
    with tracks_csv.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            f_num = int(row["source_frame_num"])
            tid = int(row["track_id"])
            state = row["state"]
            raw_box = (
                float(row["raw_x"]),
                float(row["raw_y"]),
                float(row["raw_width"]),
                float(row["raw_height"]),
            )
            track_history[tid].append((f_num, state, raw_box))
            if state == "observed":
                obs_by_frame[f_num].append((tid, raw_box))

    gt_by_frame = defaultdict(list)
    gt_timeline = defaultdict(dict)
    gt_box_lookup = {}
    for row in gt_rows or []:
        if row["score"] != 1 or row["category"] != 1:
            continue
        f_num = int(row["frame"])
        gid = int(row["gt_id"])
        box = (
            float(row["left"]),
            float(row["top"]),
            float(row["width"]),
            float(row["height"]),
        )
        gt_by_frame[f_num].append((gid, box))
        gt_timeline[gid][f_num] = int(row["occlusion"])
        gt_box_lookup[(f_num, gid)] = box

    def _match_track_near(target_frame, gid, direction):
        offsets = [0] + [direction * step for step in range(1, boundary_tolerance + 1)]
        for offset in offsets:
            frame_num = target_frame + offset
            gt_box = gt_box_lookup.get((frame_num, gid))
            if gt_box is None:
                continue
            best_iou = 0.0
            best_tid = None
            for tid, box in obs_by_frame.get(frame_num, []):
                ov = box_iou(gt_box, box)
                if ov > best_iou:
                    best_iou = ov
                    best_tid = tid
            if best_iou >= match_iou:
                return best_tid
        return None

    max_lost_frames = round(float(fps) * float(max_lost_seconds))
    occ_events = _find_occlusion_events(gt_timeline, max_lost_frames)
    labeled_eval = 0
    labeled_recovered = 0
    labeled_switched = 0
    labeled_lost = 0
    labeled_coasted = 0
    track_states = {
        tid: {f_num: state for f_num, state, _ in hist}
        for tid, hist in track_history.items()
    }

    for gid, f_before, f_start, f_end, f_after, _ in occ_events:
        tid_before = _match_track_near(f_before, gid, direction=-1)
        if tid_before is None:
            continue
        labeled_eval += 1
        tid_after = _match_track_near(f_after, gid, direction=1)
        coasted = any(
            track_states.get(tid_before, {}).get(f) == "predicted"
            for f in range(f_start, f_end + 1)
        )
        if coasted:
            labeled_coasted += 1
        if tid_after == tid_before:
            labeled_recovered += 1
        elif tid_after is None:
            labeled_lost += 1
        else:
            labeled_switched += 1

    def _match_gt_id(frame_num, raw_box):
        best_iou = 0.0
        best_gid = None
        for gid, gt_box in gt_by_frame.get(frame_num, []):
            ov = box_iou(raw_box, gt_box)
            if ov > best_iou:
                best_iou = ov
                best_gid = gid
        return best_gid if best_iou >= match_iou else None

    bins = {
        "short (3-14f)": {"total": 0, "same_id": 0, "switched": 0},
        "medium (15-30f)": {"total": 0, "same_id": 0, "switched": 0},
        "long (>30f)": {"total": 0, "same_id": 0, "switched": 0},
    }
    for tid, history in track_history.items():
        history.sort(key=lambda item: item[0])
        idx = 0
        while idx < len(history):
            if history[idx][1] == "predicted":
                start = idx
                while idx < len(history) and history[idx][1] == "predicted":
                    idx += 1
                gap_len = idx - start
                if (
                    gap_len >= min_gap_frames
                    and start > 0
                    and idx < len(history)
                    and history[start - 1][1] == "observed"
                    and history[idx][1] == "observed"
                ):
                    gid_before = _match_gt_id(history[start - 1][0], history[start - 1][2])
                    gid_after = _match_gt_id(history[idx][0], history[idx][2])
                    if gid_before is not None and gid_after is not None:
                        bucket = (
                            "short (3-14f)"
                            if gap_len <= 14
                            else ("medium (15-30f)" if gap_len <= 30 else "long (>30f)")
                        )
                        bins[bucket]["total"] += 1
                        if gid_before == gid_after:
                            bins[bucket]["same_id"] += 1
                        else:
                            bins[bucket]["switched"] += 1
            else:
                idx += 1

    total_gaps = sum(b["total"] for b in bins.values())
    total_same = sum(b["same_id"] for b in bins.values())
    return {
        "labeled_heavy_occlusion": {
            "candidate_events": len(occ_events),
            "evaluable": labeled_eval,
            "recovered_same_id": labeled_recovered,
            "switched_id": labeled_switched,
            "lost_after": labeled_lost,
            "coasted_during_gap": labeled_coasted,
            "recovery_rate": (
                labeled_recovered / labeled_eval if labeled_eval else None
            ),
        },
        "detector_dropout_gaps": {
            "min_gap_frames": min_gap_frames,
            "evaluable_gaps": total_gaps,
            "same_gt_id": total_same,
            "retention_rate": total_same / total_gaps if total_gaps else None,
            "by_duration": bins,
        },
    }


def evaluate_motion_support_ablation(
    run_dir,
    gt_rows,
    *,
    low_support_thresholds=(0.20, 0.35, 0.50, 0.65),
):
    """Test using the ``BlobDetector`` ``motion_support`` tag to gate low-support detections.

    Replays ``frames.jsonl`` directly without altering ``BlobDetector`` or
    re-running YOLO. Detections tagged ``unknown_warmup`` or
    ``foreground_supported`` are always kept; detections tagged
    ``low_foreground_support`` must clear ``low_support_threshold`` to survive.
    """
    frames_path = Path(run_dir) / "frames.jsonl"
    if not frames_path.is_file():
        raise FileNotFoundError(f"Expected frames.jsonl in {run_dir}")

    gt_by_frame = defaultdict(list)
    for row in gt_rows or []:
        gt_by_frame[row["frame"]].append(row)

    frame_records = [
        json.loads(line)
        for line in frames_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results = []
    for thr in low_support_thresholds:
        counts_vis = Counter()
        fp_split = Counter()
        kept_total = 0
        dropped_total = 0

        for rec in frame_records:
            f_num = rec["source_frame_num"]
            kept_boxes = []
            for det in rec.get("detections", []):
                support = (det.get("motion") or {}).get("motion_support", "unknown_warmup")
                score = float(det.get("score", 0.0))
                if support == "low_foreground_support" and score < float(thr):
                    dropped_total += 1
                    continue
                kept_total += 1
                kept_boxes.append(tuple(det["raw_bbox"]))

            rows = gt_by_frame.get(f_num, [])
            counts_vis.update(detection_counts(kept_boxes, rows, visible_only=True))
            fp_split.update(fp_category_breakdown(kept_boxes, rows))

        summary = metric_summary(counts_vis)
        results.append(
            {
                "low_support_min_conf": float(thr),
                "kept_detections": kept_total,
                "dropped_detections": dropped_total,
                "precision_visible": summary["precision"],
                "recall_visible": summary["recall"],
                "f1_visible": summary["f1"],
                "fp_visible": summary["fp"],
                "fp_cat2_people": fp_split["fp_cat2_people"],
                "fp_background": fp_split["fp_background"],
            }
        )
    return results


def build_failure_gallery(run_dir, cfg, gt_rows, *, crop_half_w=135, crop_half_h=95):
    """Programmatically extract 3 representative error crops from a completed run.

    Selects (1) a missed small/visible GT pedestrian (FN), (2) a strict Cat-1 FP
    that actually overlaps a VisDrone Cat-2 ``people`` box, and (3) a high-score
    true background FP — without hardcoding sequence-specific frame numbers.
    """
    frames_path = Path(run_dir) / "frames.jsonl"
    if not frames_path.is_file() or not gt_rows:
        return []

    dataset = VisDroneDataset(cfg["visdrone_root"])
    _, jpgs, _ = dataset.resolve(cfg.get("visdrone_sequence"))
    gt_by_frame = defaultdict(list)
    for row in gt_rows:
        gt_by_frame[row["frame"]].append(row)

    best_fn = None
    best_cat2_fp = None
    best_bg_fp = None

    with frames_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            f_num = int(rec["source_frame_num"])
            if f_num > len(jpgs):
                continue
            rows = gt_by_frame.get(f_num, [])
            if not rows:
                continue

            preds = [
                (tuple(d["raw_bbox"]), float(d["score"])) for d in rec.get("detections", [])
            ]
            pred_boxes = [b for b, _ in preds]
            targets = []
            cat1_all = []
            cat2 = []
            ignored = []
            for r in rows:
                box = (r["left"], r["top"], r["width"], r["height"])
                if r["score"] == 0 or r["category"] == 0:
                    ignored.append(box)
                elif r["category"] == 1:
                    cat1_all.append(box)
                    if r["occlusion"] == 2:
                        ignored.append(box)
                    else:
                        targets.append(box)
                elif r["category"] == 2:
                    cat2.append(box)

            all_humans = cat1_all + cat2
            matches = matched_pairs(pred_boxes, targets)
            used_preds = {p for p, _, _ in matches}
            matched_gts = {g for _, g, _ in matches}

            for gt_idx, box in enumerate(targets):
                if gt_idx not in matched_gts:
                    area = box[2] * box[3]
                    if area >= 150.0 and (best_fn is None or area < best_fn[0]):
                        best_fn = (area, f_num, box)

            for pred_idx, (box, score) in enumerate(preds):
                if pred_idx in used_preds:
                    continue
                if any(prediction_coverage(box, reg) >= 0.5 for reg in ignored):
                    continue
                if any(box_iou(box, c2) >= 0.5 for c2 in cat2):
                    if best_cat2_fp is None or score > best_cat2_fp[0]:
                        best_cat2_fp = (score, f_num, box)
                elif all(box_iou(box, hb) < 0.10 for hb in all_humans):
                    if best_bg_fp is None or score > best_bg_fp[0]:
                        best_bg_fp = (score, f_num, box)

    panels = []
    selections = [
        (best_fn, "Missed small pedestrian (FN)", (0, 220, 255)),
        (best_cat2_fp, "Cat-2 'people' overlap (scored as Cat-1 FP)", (0, 140, 255)),
        (best_bg_fp, "Unmatched non-GT detection (FP)", (0, 0, 255)),
    ]
    for item, label_title, color in selections:
        if item is None:
            continue
        metric_val, f_num, box = item
        img = cv2.imread(str(jpgs[f_num - 1]))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        x, y, w, h = map(float, box)
        cv2.rectangle(
            img, (round(x), round(y)), (round(x + w), round(y + h)), color, 2
        )
        cx, cy = round(x + w / 2.0), round(y + h / 2.0)
        x1, x2 = max(0, cx - crop_half_w), min(img_w, cx + crop_half_w)
        y1, y2 = max(0, cy - crop_half_h), min(img_h, cy + crop_half_h)
        detail = (
            f"area={metric_val:.0f}px²"
            if "FN" in label_title
            else f"conf={metric_val:.2f}"
        )
        panels.append((f"{label_title}\nFrame {f_num} ({detail})", img[y1:y2, x1:x2]))
    return panels


def run_sequence_batch(
    base_cfg,
    *,
    sequences=None,
    max_frames=None,
    output_dir=None,
    identifier=None,
    dev_sequences=DEFAULT_DEV_SEQUENCES,
    held_out_sequences=DEFAULT_HELD_OUT_SEQUENCES,
    verbose=True,
):
    """Run ``TrackingPipeline`` across multiple VisDrone sequences and save summaries.

    Reuses a single ``PersonIdentifier`` instance across sequences so detector
    weights are loaded only once. Writes ``batch_summary.csv`` and
    ``batch_summary.json`` into ``output_dir`` (defaults to ``base_cfg["output_root"]``),
    with properly count-pooled MOTA/IDF1 totals overall and by Dev / Held-Out split.
    """
    cfg = copy.deepcopy(validate_config(base_cfg))
    if cfg["mode"] != "visdrone":
        raise ValueError("run_sequence_batch requires mode='visdrone'")

    dataset = VisDroneDataset(cfg["visdrone_root"])
    seq_names = list(sequences) if sequences is not None else dataset.list_sequences()
    if not seq_names:
        raise ValueError("No VisDrone sequences found to benchmark.")

    if identifier is None:
        ModelPreparer(cfg["detector"]).prepare()
        identifier = PersonIdentifier(cfg["detector"])

    summary_root = Path(output_dir or cfg["output_root"])
    summary_root.mkdir(parents=True, exist_ok=True)
    dev_set = set(dev_sequences or ())
    held_out_set = set(held_out_sequences or ())

    rows = []
    raw_accumulators = []

    for idx, seq_name in enumerate(seq_names, start=1):
        seq_cfg = copy.deepcopy(cfg)
        seq_cfg["visdrone_sequence"] = seq_name
        if max_frames is not None:
            seq_cfg["max_frames"] = int(max_frames)
        result = TrackingPipeline(seq_cfg, identifier=identifier).run(verbose=False)
        summary = result["summary"]
        det_all = summary["diagnostic_detection_all"] or {}
        det_vis = summary["diagnostic_detection_visible"] or {}
        fp_brk = summary.get("diagnostic_fp_breakdown") or {}
        mot = summary.get("diagnostic_tracking_mot") or {}

        frames = int(summary["frames"])
        elapsed = float(summary["elapsed_s"])
        split_label = (
            "Dev"
            if seq_name in dev_set
            else ("Held-Out" if seq_name in held_out_set else "Other")
        )
        rel_out = portable_path(result["output_dir"])
        row = {
            "sequence": seq_name,
            "split": split_label,
            "frames": frames,
            "raw_size": f"{summary['raw_size'][0]}x{summary['raw_size'][1]}",
            "detections": summary["detections"],
            "track_rows": summary["track_rows"],
            "precision_all": det_all.get("precision"),
            "recall_all": det_all.get("recall"),
            "f1_all": det_all.get("f1"),
            "precision_visible": det_vis.get("precision"),
            "recall_visible": det_vis.get("recall"),
            "f1_visible": det_vis.get("f1"),
            "fp_cat2_people": fp_brk.get("fp_cat2_people"),
            "fp_background": fp_brk.get("fp_background"),
            "mota": mot.get("mota"),
            "idf1": mot.get("idf1"),
            "id_switches": summary["diagnostic_id_switches"],
            "frag": mot.get("frag"),
            "mt": mot.get("mt"),
            "pt": mot.get("pt"),
            "ml": mot.get("ml"),
            "id_matched_observations": summary["diagnostic_id_matched_observations"] or 0,
            "blob_recall_post_warmup": summary["blob_visible_recall_post_warmup"],
            "elapsed_s": elapsed,
            "processing_fps": frames / elapsed if elapsed > 0 else None,
            "output_dir": rel_out,
        }
        rows.append(row)
        raw_accumulators.append((split_label, frames, elapsed, det_all, det_vis, fp_brk, mot))
        if verbose:
            mota_s = f"{row['mota']:.3f}" if row["mota"] is not None else "—"
            idf1_s = f"{row['idf1']:.3f}" if row["idf1"] is not None else "—"
            print(
                f"[{idx}/{len(seq_names)}] {seq_name} ({split_label}): "
                f"{frames}f | MOTA={mota_s} | IDF1={idf1_s} | "
                f"IDSW={row['id_switches']} | {row['processing_fps']:.2f} FPS"
            )

    def _pool(subset):
        p_all = Counter()
        p_vis = Counter()
        fp_cat2 = 0
        fp_bg = 0
        tot_frames = 0
        tot_elapsed = 0.0
        gt_tot = pred_tot = trk_tp = trk_fp = trk_fn = idtp = idsw = frag = 0
        mt = pt = ml = 0
        for _, frames, elapsed, det_all, det_vis, fp_brk, mot in subset:
            tot_frames += frames
            tot_elapsed += elapsed
            for k in ("tp", "fp", "fn"):
                p_all[k] += int(det_all.get(k, 0))
                p_vis[k] += int(det_vis.get(k, 0))
            fp_cat2 += int(fp_brk.get("fp_cat2_people", 0) or 0)
            fp_bg += int(fp_brk.get("fp_background", 0) or 0)
            gt_tot += int(mot.get("gt_total", 0) or 0)
            pred_tot += int(mot.get("pred_total", 0) or 0)
            trk_tp += int(mot.get("track_tp", 0) or 0)
            trk_fp += int(mot.get("track_fp", 0) or 0)
            trk_fn += int(mot.get("track_fn", 0) or 0)
            idtp += int(mot.get("idtp", 0) or 0)
            idsw += int(mot.get("id_switches", 0) or 0)
            frag += int(mot.get("frag", 0) or 0)
            mt += int(mot.get("mt", 0) or 0)
            pt += int(mot.get("pt", 0) or 0)
            ml += int(mot.get("ml", 0) or 0)

        mota = 1.0 - (trk_fn + trk_fp + idsw) / gt_tot if gt_tot else None
        idf1 = (2.0 * idtp) / (gt_tot + pred_tot) if (gt_tot + pred_tot) else None
        fp_tot = fp_cat2 + fp_bg
        return {
            "sequences_run": len(subset),
            "total_frames": tot_frames,
            "total_elapsed_s": tot_elapsed,
            "overall_processing_fps": (
                tot_frames / tot_elapsed if tot_elapsed > 0 else None
            ),
            "pooled_detection_all": metric_summary(p_all),
            "pooled_detection_visible": metric_summary(p_vis),
            "pooled_fp_breakdown": {
                "fp_total": fp_tot,
                "fp_cat2_people": fp_cat2,
                "fp_background": fp_bg,
                "cat2_share": fp_cat2 / fp_tot if fp_tot else None,
            },
            "pooled_mot": {
                "gt_total": gt_tot,
                "pred_total": pred_tot,
                "track_tp": trk_tp,
                "track_fp": trk_fp,
                "track_fn": trk_fn,
                "idtp": idtp,
                "id_switches": idsw,
                "frag": frag,
                "mt": mt,
                "pt": pt,
                "ml": ml,
                "mota": mota,
                "idf1": idf1,
            },
            "total_id_switches": idsw,
            "total_id_matched_observations": trk_tp,
        }

    aggregate = _pool(raw_accumulators)
    by_split = {}
    for split_name in ("Dev", "Held-Out", "Other"):
        part = [item for item in raw_accumulators if item[0] == split_name]
        if part:
            by_split[split_name] = _pool(part)
    aggregate["by_split"] = by_split

    csv_path = summary_root / "batch_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = summary_root / "batch_summary.json"
    json_path.write_text(
        json.dumps({"aggregate": aggregate, "sequences": rows}, indent=2),
        encoding="utf-8",
    )
    return {
        "rows": rows,
        "aggregate": aggregate,
        "csv_path": csv_path,
        "json_path": json_path,
    }
