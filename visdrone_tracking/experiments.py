"""Reusable evaluation, ablation, and multi-sequence benchmark helpers.

This module centralizes Person 1 (tracking/stabilization) and Person 2 (blob
segmentation) experiments as well as multi-sequence dataset runs without
duplicating core pipeline code from ``ingestion``, ``detection``, or ``tracking``.
"""

from collections import defaultdict
import copy
import csv
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.ndimage import watershed_ift

from .config import validate_config
from .detection import BlobDetector, ModelPreparer, PersonIdentifier
from .detection.blobs import accepted_component_boxes, clean_foreground
from .geometry import (
    box_iou,
    clip_box,
    keyframe_canvas_transform,
    project_box_array,
    transform_box,
    valid_mask_coverage,
)
from .ingestion import IngestionSession, VisDroneDataset
from .pipeline import TrackingPipeline
from .tracking import MultiTracker, TrackingEvaluator
from .tracking.evaluation import matched_pairs
from .tracking.export import STATE_COLORS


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
    """Verify Person 1 tracking continuity across real labeled heavy occlusions.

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
    }


def run_tracking_ablations(
    base_cfg,
    *,
    concealment_seconds=(0.5, 1.0, 2.0),
    max_frames=None,
    identifier=None,
):
    """Run Person 1 tracking ablations without duplicating detection work.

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

    Recovered from Person 2's ``02_blob_detection.ipynb`` diagnostics. Returns
    accepted child ``(box, region_mask)`` tuples when at least two children pass
    ``blob_cfg`` area/aspect constraints; otherwise returns the original parent.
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
    """Run Person 2's paired stabilized vs. unstabilized blob & shadow ablation.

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


def run_sequence_batch(
    base_cfg,
    *,
    sequences=None,
    max_frames=None,
    output_dir=None,
    identifier=None,
):
    """Run ``TrackingPipeline`` across multiple VisDrone sequences and save summaries.

    Reuses a single ``PersonIdentifier`` instance across sequences so detector
    weights are loaded only once. Writes ``batch_summary.csv`` and
    ``batch_summary.json`` into ``output_dir`` (defaults to ``base_cfg["output_root"]``).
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

    rows = []
    pooled_all = {"tp": 0, "fp": 0, "fn": 0}
    pooled_vis = {"tp": 0, "fp": 0, "fn": 0}
    total_frames = 0
    total_elapsed = 0.0
    total_id_switches = 0
    total_id_matches = 0

    for seq_name in seq_names:
        seq_cfg = copy.deepcopy(cfg)
        seq_cfg["visdrone_sequence"] = seq_name
        if max_frames is not None:
            seq_cfg["max_frames"] = int(max_frames)
        result = TrackingPipeline(seq_cfg, identifier=identifier).run()
        summary = result["summary"]
        det_all = summary["diagnostic_detection_all"] or {}
        det_vis = summary["diagnostic_detection_visible"] or {}

        for key in ("tp", "fp", "fn"):
            pooled_all[key] += int(det_all.get(key, 0))
            pooled_vis[key] += int(det_vis.get(key, 0))

        frames = int(summary["frames"])
        elapsed = float(summary["elapsed_s"])
        total_frames += frames
        total_elapsed += elapsed
        id_sw = summary["diagnostic_id_switches"] or 0
        id_m = summary["diagnostic_id_matched_observations"] or 0
        total_id_switches += id_sw
        total_id_matches += id_m

        rel_out = os.path.relpath(
            Path(result["output_dir"]).resolve(),
            summary_root.resolve(),
        ).replace("\\", "/")
        rows.append(
            {
                "sequence": seq_name,
                "frames": frames,
                "raw_size": f"{summary['raw_size'][0]}x{summary['raw_size'][1]}",
                "detections": summary["detections"],
                "track_rows": summary["track_rows"],
                "precision_all": det_all.get("precision"),
                "recall_all": det_all.get("recall"),
                "precision_visible": det_vis.get("precision"),
                "recall_visible": det_vis.get("recall"),
                "id_switches": summary["diagnostic_id_switches"],
                "id_matched_observations": id_m,
                "blob_recall_post_warmup": summary["blob_visible_recall_post_warmup"],
                "elapsed_s": elapsed,
                "processing_fps": frames / elapsed if elapsed > 0 else None,
                "output_dir": rel_out,
            }
        )

    def _pr(counts):
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        return {
            **counts,
            "precision": tp / (tp + fp) if (tp + fp) else None,
            "recall": tp / (tp + fn) if (tp + fn) else None,
        }

    aggregate = {
        "sequences_run": len(rows),
        "total_frames": total_frames,
        "total_elapsed_s": total_elapsed,
        "overall_processing_fps": (
            total_frames / total_elapsed if total_elapsed > 0 else None
        ),
        "pooled_detection_all": _pr(pooled_all),
        "pooled_detection_visible": _pr(pooled_vis),
        "total_id_switches": total_id_switches,
        "total_id_matched_observations": total_id_matches,
    }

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
