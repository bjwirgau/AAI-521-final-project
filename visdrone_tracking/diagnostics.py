"""Bounded ingestion and blob inspection, plotting, and checks."""

from collections import Counter
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .geometry import box_iou, transform_box


class IngestionDiagnostics:
    """Verify and visualize a completed ingestion session."""

    def __init__(self, session):
        self.session = session

    def verify(self):
        session = self.session
        if not session.complete: raise AssertionError("Ingestion did not finish")
        if session.num_frames<1: raise AssertionError("Empty source")
        if session.num_frames!=len(session.records): raise AssertionError("Frame count mismatch")
        max_error=0.
        for sample in session.samples:
            rec=sample["record"]; M=np.array(rec["raw_to_proc"]); inv=np.array(rec["proc_to_raw"])
            H,W=sample["raw"].shape[:2]
            points=np.array([[0.,0.,1.],[W/2,H/2,1.],[W,H,1.]])
            mapped=(inv@(M@points.T)).T; mapped=mapped[:,:2]/mapped[:,2:]
            max_error=max(max_error,float(np.abs(mapped-points[:,:2]).max()))
            if not np.isin(sample["valid_mask"],[0,255]).all(): raise AssertionError("Validity mask must be binary")
        if max_error>=1e-6: raise AssertionError(f"Point inverse error: {max_error}")
        with (session.out_dir/"frames.jsonl").open(encoding="utf-8") as f:
            lines=sum(1 for _ in f)
        if lines!=session.num_frames: raise AssertionError("Metadata log frame count mismatch")
        print(f"PASS: Person 1 ingestion count, mask and sampled point inverse checks (max error={max_error:.2e}px)")
        return {"frames":session.num_frames,"max_sampled_point_inverse_error":max_error,"metadata_rows":lines}

    def render(self, show=True, save=True):
        """Show stabilization, validity, annotation overlays, and alignment quality."""
        session = self.session
        if not session.samples:
            print("No ingestion samples available; process at least one frame first.")
            return None
        sample=min(session.samples,key=lambda s:s["record"]["valid_fraction"])
        rec=sample["record"]; mean_raw,mean_stab=session.temporal_means()
        fig,axes=plt.subplots(3,3,figsize=(17,13))
        def rgb(ax,im,title):
            ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis("off")
        rgb(axes[0,0],sample["resized"],f"Frame {rec['source_frame_num']}: unwarped resized")
        rgb(axes[0,1],sample["stabilized"],f"Stabilized: {rec['alignment_status']}, inliers={rec['inlier_ratio']:.0%}")
        axes[0,2].imshow(sample["valid_mask"],cmap="gray",vmin=0,vmax=255)
        axes[0,2].set_title(f"Validity mask: {rec['valid_fraction']:.1%} valid"); axes[0,2].axis("off")
        rgb(axes[1,0],mean_raw,f"Temporal mean, unwarped ({session.seg_count} frames)")
        rgb(axes[1,1],mean_stab,"Temporal mean, aligned (valid pixels only)")
        axes[1,2].imshow(session.seg_valid_count,cmap="viridis"); axes[1,2].set_title("Valid observations per mean pixel"); axes[1,2].axis("off")
        raw=sample["raw"].copy(); stab=sample["stabilized"].copy(); box_count=0
        M=np.asarray(rec["raw_to_proc"])
        for r in session.gt_rows or []:
            if r["frame"]!=rec["source_frame_num"] or r["score"]!=1 or r["category"] not in session.cfg["target_categories"]: continue
            b=(r["left"],r["top"],r["width"],r["height"])
            for im,box in ((raw,b),(stab,transform_box(b,M,stab.shape))):
                x,y,w,h=map(round,box)
                cv2.rectangle(im,(x,y),(x+w,y+h),(0,255,0),1)
            box_count+=1
        suffix=f"GT boxes: {box_count}" if session.gt_rows is not None else "GT unavailable"
        rgb(axes[2,0],raw,f"Original coordinates — {suffix}")
        rgb(axes[2,1],stab,"Forward-mapped GT overlay (diagnostic only)")
        records=session.records; x=[r["source_frame_num"] for r in records]
        axes[2,2].plot(x,[r["valid_fraction"] for r in records],label="valid fraction")
        axes[2,2].plot(x,[r["inlier_ratio"] for r in records],label="inlier ratio",alpha=.7)
        for r in records:
            if r["alignment_status"] in ("cut_reset","keyframe_reset"):
                axes[2,2].axvline(r["source_frame_num"],color="red",alpha=.15)
        axes[2,2].set_ylim(-.05,1.05); axes[2,2].set_title("Alignment quality; red = reference/cut reset")
        axes[2,2].set_xlabel("Source frame"); axes[2,2].legend(fontsize=8)
        fig.tight_layout()
        if save and session.out_dir is not None and session.options.get("save_diagnostic_figure",True):
            fig.savefig(session.out_dir/"ingestion_diagnostics.png",dpi=100)
        if show: plt.show()
        else: plt.close(fig)
        print(f"Ingestion: {session.num_frames} frames | {dict(session.status_counts)} | "
              f"{len(session.samples)} diagnostic samples retained | {session.cache_count} frame cache files")
        return fig


class BlobDiagnostics:
    """Streaming restoration of notebook 02 diagnostics and visible-GT candidate recall.

    Bounded image samples; scalar frame statistics; no duplicate blobs.json.
    GT is used only by this evaluator and never passed to BlobDetector or YOLO.
    """
    def __init__(self,cfg,has_ground_truth=False):
        self.cfg=cfg; self.has_gt=has_ground_truth; self.samples=[]; self.rows=[]
        self.total_candidates=0; self.warmup_frames=0; self.reset_counts=Counter()
        self.visible_all=0; self.visible_post=0; self.matched_all=0; self.matched_post=0
        self.warmup_targets=0; self.motion_counts=Counter()
    def observe(self,rec,frame,valid,raw_fg,clean_mask,candidates,in_warmup,gt_rows=None):
        idx=rec["frame_idx"]; status=rec["alignment_status"]
        if status in ("cut_reset","keyframe_reset"): self.reset_counts[status]+=1
        self.warmup_frames+=int(in_warmup); self.total_candidates+=len(candidates)
        valid_pixels=int(np.count_nonzero(valid))
        fraction=float(np.count_nonzero((clean_mask>0)&(valid>0))/valid_pixels) if valid_pixels else 0.
        matched=visible=0
        if self.has_gt:
            for r in gt_rows or []:
                if r["score"]!=1 or r["category"]!=1 or r["occlusion"]>=2: continue
                box=transform_box((r["left"],r["top"],r["width"],r["height"]),np.asarray(rec["raw_to_proc"]))
                visible+=1
                # Proposal COVERAGE recall: more than one GT may overlap a merged blob.
                matched+=int(any(box_iou(box,b)>=self.cfg.get("candidate_iou",.3) for b in candidates))
            self.visible_all+=visible; self.matched_all+=matched
            if in_warmup: self.warmup_targets+=visible
            else: self.visible_post+=visible; self.matched_post+=matched
        row={"frame_idx":idx,"source_frame_num":rec["source_frame_num"],"in_warmup":bool(in_warmup),
             "alignment_status":status,"candidate_count":len(candidates),"foreground_fraction":fraction,
             "visible_gt":visible if self.has_gt else None,"matched_visible_gt":matched if self.has_gt else None}
        self.rows.append(row)
        limit=self.cfg.get("max_diagnostic_samples",4)
        if (idx==0 or idx in self.cfg.get("diagnostic_indices",[0,45,180,320])) and len(self.samples)<limit:
            self.samples.append({"frame":frame.copy(),"raw_foreground":raw_fg.copy(),"clean_mask":clean_mask.copy(),
                                 "boxes":[list(b) for b in candidates],"statistics":dict(row)})
        return row
    def record_motion(self,detections):
        self.motion_counts.update(d["motion"]["motion_support"] for d in detections)
    def summary(self):
        n=len(self.rows)
        return {"frames":n,"candidate_count":self.total_candidates,
                "average_candidates_per_frame":self.total_candidates/n if n else None,
                "warmup_frames":self.warmup_frames,"reference_resets":dict(self.reset_counts),
                "candidate_iou_threshold":self.cfg.get("candidate_iou",.3),
                "visible_gt_all_frames":self.visible_all if self.has_gt else None,
                "matched_visible_gt_all_frames":self.matched_all if self.has_gt else None,
                "visible_gt_post_warmup":self.visible_post if self.has_gt else None,
                "matched_visible_gt_post_warmup":self.matched_post if self.has_gt else None,
                "visible_gt_excluded_by_warmup":self.warmup_targets if self.has_gt else None,
                "visible_candidate_recall_all_frames":self.matched_all/self.visible_all if self.has_gt and self.visible_all else None,
                "visible_candidate_recall_post_warmup":self.matched_post/self.visible_post if self.has_gt and self.visible_post else None,
                "detection_motion_support_counts":dict(self.motion_counts),"retained_image_samples":len(self.samples)}

    def render(self, out_dir=None, show=True, save=True):
        """Notebook 02's three-column inspection plus a frame-by-frame count/foreground plot."""
        if not self.samples:
            print("No blob samples: run the pipeline first."); return None
        samples=self.samples
        fig,axes=plt.subplots(len(samples)+1,3,figsize=(15,3.4*(len(samples)+1)),squeeze=False)
        for i,sample in enumerate(samples):
            row=sample["statistics"]; vis=sample["frame"].copy()
            for x,y,w,h in sample["boxes"]: cv2.rectangle(vis,(x,y),(x+w,y+h),(0,255,255),2)
            axes[i,0].imshow(cv2.cvtColor(vis,cv2.COLOR_BGR2RGB))
            axes[i,0].set_title(f"Frame {row['source_frame_num']}: {len(sample['boxes'])} blobs"+(" (warmup)" if row['in_warmup'] else ""))
            axes[i,1].imshow(sample["raw_foreground"],cmap="gray",vmin=0,vmax=255)
            axes[i,1].set_title("Raw background subtraction: 127=shadow")
            axes[i,2].imshow(sample["clean_mask"],cmap="gray",vmin=0,vmax=255)
            axes[i,2].set_title(f"Clean valid mask: {row['foreground_fraction']:.1%} foreground")
            for ax in axes[i]: ax.axis("off")
        x=[r["source_frame_num"] for r in self.rows]
        axes[-1,0].plot(x,[r["candidate_count"] for r in self.rows]);axes[-1,0].set_title("Blob candidates per frame")
        axes[-1,1].plot(x,[r["foreground_fraction"] for r in self.rows]);axes[-1,1].set_title("Foreground / valid image area")
        for r in self.rows:
            if r["alignment_status"] in ("cut_reset","keyframe_reset"):
                for ax in axes[-1,:2]: ax.axvline(r["source_frame_num"],color="red",alpha=.25)
        report=self.summary()
        lines=[f"Frames: {report['frames']}",f"Candidates: {report['candidate_count']}",f"Warmup frames: {report['warmup_frames']}",
               f"Reference resets: {sum(report['reference_resets'].values())}"]
        for label,key in (("All-frame visible proposal recall","visible_candidate_recall_all_frames"),("Post-warmup visible proposal recall","visible_candidate_recall_post_warmup")):
            value=report[key]; lines.append(f"{label}: "+(f"{value:.1%}" if value is not None else "N/A"))
        axes[-1,2].text(0,1,"\n".join(lines),va="top",fontsize=10);axes[-1,2].axis("off")
        for ax in axes[-1,:2]: ax.set_xlabel("Source frame")
        fig.tight_layout()
        if save and out_dir is not None and self.cfg.get("save_diagnostic_figure",True):
            fig.savefig(Path(out_dir)/"blob_diagnostics.png",dpi=100)
        if show: plt.show()
        else: plt.close(fig)
        print("Person 2 blob summary:",json.dumps(report,indent=2))
        return fig
