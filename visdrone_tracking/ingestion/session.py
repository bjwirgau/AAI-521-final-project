"""A preprocessing session with shared frame metadata and optional caches."""

from collections import Counter
import csv
import json
from pathlib import Path
import re
import tempfile
import time

import numpy as np

from .preprocessing import CameraMotionPreprocessor
from .sources import FrameSource


class IngestionSession:
    """Ingestion stage, adapted to a bounded-memory frame stream.

    One pass loads/preprocesses each frame, computes coordinate metadata and
    diagnostics, then yields it to downstream stages. Downstream additions to
    packet['record'] are written to the SAME JSONL log on iterator resumption.
    """
    def __init__(self,cfg):
        self.cfg=cfg; self.options=cfg.get("ingestion",{})
        self.stream,self.gt_rows,self.source_meta=FrameSource(cfg).open()
        self.prep=CameraMotionPreprocessor(cfg)
        self.out_dir=None; self.metadata_file=None; self.samples=[]; self.records=[]
        self.status_counts=Counter(); self.num_frames=0; self.seg_count=0
        self.seg_raw_sum=None; self.seg_stab_sum=None; self.seg_valid_count=None
        self.in_first_segment=True; self.complete=False; self.closed=False; self.started=time.perf_counter()
        self.manifest={}; self.cache_count=0
        self.iterator=self._iterate()

    def _begin(self):
        if self.out_dir is not None: return
        clip=self.source_meta.get("sequence_name") or Path(self.cfg["source"]).stem
        safe=re.sub(r"[^A-Za-z0-9_.-]+","_",clip)
        root=Path(self.cfg["output_root"]); root.mkdir(parents=True,exist_ok=True)
        self.out_dir=Path(tempfile.mkdtemp(prefix=safe+"_",dir=root))
        self.metadata_file=(self.out_dir/"frames.jsonl").open("w",encoding="utf-8")

    def _finish(self):
        if self.closed: return
        self.closed=True
        if self.metadata_file is not None: self.metadata_file.close()
        if hasattr(self.stream,"close"): self.stream.close()
        if self.out_dir is None: return
        ann_path=None
        if self.cfg["mode"]=="visdrone":
            ann=Path(self.cfg["visdrone_root"])/"annotations"/(self.source_meta["sequence_name"]+".txt")
            ann_path=str(ann.resolve()) if ann.is_file() else None
        gt_file=None
        if self.options.get("export_ground_truth_csv",False) and self.gt_rows is not None:
            gt_file="ground_truth.csv"
            fields=["frame","gt_id","left","top","width","height","score","category","truncation","occlusion"]
            with (self.out_dir/gt_file).open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(self.gt_rows)
        self.manifest={"clip_name":self.source_meta.get("sequence_name") or Path(self.cfg["source"]).stem,
                       "source_mode":self.cfg["mode"],"source_desc":self.source_meta["source_desc"],
                       "fps":self.source_meta["fps"],"fps_is_assumed":self.source_meta["fps_is_assumed"],
                       "raw_size":list(reversed(self.prep.raw_shape)) if self.prep.raw_shape else None,
                       "proc_size":list(reversed(self.prep.proc_shape)) if self.prep.proc_shape else None,
                       "num_frames":self.num_frames,"complete":self.complete,
                       "alignment_summary":dict(self.status_counts),"stabilize_enabled":self.cfg["stabilize"],
                       "frame_metadata_file":"frames.jsonl","source_annotation_file":ann_path,
                       "ground_truth_file":gt_file,"target_categories":self.cfg["target_categories"],
                       "cache_policy":self.options.get("cache_frames","none"),"cached_frames":self.cache_count,
                       "diagnostic_frames":[s["record"]["source_frame_num"] for s in self.samples],
                       "temporal_average_frames":self.seg_count,
                       "elapsed_s":time.perf_counter()-self.started,"config":self.cfg}
        (self.out_dir/"manifest.json").write_text(json.dumps(self.manifest,indent=2),encoding="utf-8")
        if not self.complete:
            (self.out_dir/"INCOMPLETE.txt").write_text("Ingestion ended before source exhaustion; partial outputs only.")

    def _iterate(self):
        requested=set(self.options.get("diagnostic_indices",[0,45,180,320]))
        max_samples=self.options.get("max_diagnostic_samples",4)
        cache=self.options.get("cache_frames","none")
        limit=self.options.get("temporal_average_frames",50)
        try:
            for idx,fr,ts,fps,name,raw in self.stream:
                res=self.prep.process(raw); self._begin()
                status=res["alignment_status"]; self.status_counts[status]+=1
                rec={k:res[k].tolist() for k in ("raw_to_proc","proc_to_raw","resized_to_raw","prev_to_curr")}
                rec.update(frame_idx=int(idx),source_frame_num=int(fr),time_s=float(ts),source_name=name,
                           alignment_status=status,valid_fraction=float(res["valid_fraction"]),inlier_ratio=float(res["inlier_ratio"]),
                           cache_file=None)
                if idx>0 and status in ("cut_reset","keyframe_reset"): self.in_first_segment=False
                if self.in_first_segment and self.seg_count<limit:
                    valid=(res["valid_mask"]>0).astype(np.float64)
                    if self.seg_raw_sum is None:
                        self.seg_raw_sum=np.zeros_like(res["resized"],dtype=np.float64)
                        self.seg_stab_sum=np.zeros_like(res["stabilized"],dtype=np.float64)
                        self.seg_valid_count=np.zeros(valid.shape,np.float64)
                    self.seg_raw_sum+=res["resized"]
                    self.seg_stab_sum+=res["stabilized"].astype(np.float64)*valid[:,:,None]
                    self.seg_valid_count+=valid; self.seg_count+=1
                sampled=(idx==0 or idx in requested) and len(self.samples)<max_samples
                if sampled:
                    self.samples.append({"record":dict(rec),"raw":raw.copy(),"resized":res["resized"].copy(),
                                         "stabilized":res["stabilized"].copy(),"valid_mask":res["valid_mask"].copy()})
                if cache=="all" or (cache=="sampled" and sampled):
                    folder=self.out_dir/"frame_cache"; folder.mkdir(exist_ok=True)
                    rel=f"frame_cache/{fr:06d}.npz"
                    # Original raw images already exist at source; do not duplicate them.
                    np.savez_compressed(self.out_dir/rel,resized=res["resized"],stabilized=res["stabilized"],valid_mask=res["valid_mask"])
                    rec["cache_file"]=rel; self.cache_count+=1
                self.records.append({k:rec[k] for k in ("frame_idx","source_frame_num","time_s","alignment_status","valid_fraction","inlier_ratio")})
                self.num_frames+=1
                try:
                    yield {"frame_idx":idx,"source_frame_num":fr,"time_s":ts,"fps":fps,"source_name":name,
                           "raw":raw,"processed":res,"record":rec}
                finally:
                    self.metadata_file.write(json.dumps(rec)+"\n")
            self.complete=True
        finally:
            self._finish()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __iter__(self): return self
    def __next__(self): return next(self.iterator)
    def close(self):
        self.iterator.close()
        self._finish()

    def temporal_means(self):
        if not self.seg_count: return None,None
        raw=np.clip(self.seg_raw_sum/self.seg_count,0,255).astype(np.uint8)
        # Per-pixel validity weights prevent black warp borders biasing the mean.
        stab=np.divide(self.seg_stab_sum,self.seg_valid_count[:,:,None],
                       out=np.zeros_like(self.seg_stab_sum),where=self.seg_valid_count[:,:,None]>0)
        return raw,np.clip(stab,0,255).astype(np.uint8)
