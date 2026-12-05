"""Kalman track state, gated assignment, and short-gap recovery."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_center, transform_box


class Track:
    def __init__(self,tid,det,fps,min_hits=3):
        self.id=tid; self.box=tuple(det["bbox"]); self.size_ema=np.array(self.box[2:],float)
        self.label=det["label"]; self.category=det.get("category",1)
        self.last_score=float(det["score"]); self.raw_observation=det.get("raw_bbox")
        self.motion=det.get("motion",{})
        self.descriptor=None if det.get("descriptor") is None else np.asarray(det["descriptor"],np.float32)
        self.min_hits=min_hits; self.hit_streak=1; self.hits=1; self.age=1; self.missed=0
        self._confirmed=min_hits<=1
        self.kf=cv2.KalmanFilter(4,2)
        dt=1/float(fps)
        self.kf.transitionMatrix=np.float32([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]])
        self.kf.measurementMatrix=np.float32([[1,0,0,0],[0,1,0,0]])
        self.kf.processNoiseCov=np.diag([.05,.05,.5,.5]).astype(np.float32)
        self.kf.measurementNoiseCov=np.eye(2,dtype=np.float32)*4
        self.kf.errorCovPost=np.eye(4,dtype=np.float32)*100
        self.kf.statePost=np.r_[box_center(self.box),0,0].astype(np.float32).reshape(4,1)
    @property
    def confirmed(self): return self._confirmed
    @property
    def state(self): return ("predicted" if self.missed else "observed") if self.confirmed else "tentative"
    def remap(self,M):
        M=np.asarray(M,float)
        if not np.allclose(M[2],[0,0,1]): raise ValueError("Track remapping requires an affine transform")
        A=M[:2,:2]; J=np.zeros((4,4)); J[:2,:2]=A; J[2:,2:]=A
        state=self.kf.statePost.astype(float).reshape(4)
        state[:2]=A@state[:2]+M[:2,2]; state[2:]=A@state[2:]
        self.kf.statePost=state.astype(np.float32).reshape(4,1)
        self.kf.statePre=self.kf.statePost.copy()
        self.kf.errorCovPost=(J@self.kf.errorCovPost@J.T).astype(np.float32)
        self.kf.errorCovPre=self.kf.errorCovPost.copy()
        self.kf.processNoiseCov=(J@self.kf.processNoiseCov@J.T).astype(np.float32)
        self.kf.measurementNoiseCov=(A@self.kf.measurementNoiseCov@A.T).astype(np.float32)
        self.size_ema=np.abs(A)@self.size_ema
        self.box=transform_box(self.box,M)
    def predict(self):
        old_missed=self.missed
        if old_missed: self.hit_streak=0
        p=self.kf.predict().reshape(-1); w,h=self.size_ema
        self.box=(float(p[0]-w/2),float(p[1]-h/2),float(w),float(h))
        self.missed+=1; self.age+=1; self.raw_observation=None
    def update(self,det):
        self.kf.correct(box_center(det["bbox"]).reshape(2,1))
        self.box=tuple(det["bbox"]); size=np.array(self.box[2:],float)
        if np.all(size>=.6*self.size_ema): self.size_ema=.8*self.size_ema+.2*size
        self.last_score=float(det["score"]); self.raw_observation=det.get("raw_bbox")
        self.motion=det.get("motion",{})
        self.hits+=1; self.hit_streak+=1; self.missed=0
        self._confirmed=self._confirmed or self.hit_streak>=self.min_hits
        if det.get("descriptor") is not None: self.descriptor=np.asarray(det["descriptor"],np.float32)

class MultiTracker:
    def __init__(self,cfg,fps):
        self.cfg=cfg; self.fps=fps; self.max_lost_frames=round(fps*cfg["max_lost_seconds"])
        self.tracks=[]; self.next_id=1
    def reset(self,reset_ids=False):
        self.tracks=[]
        if reset_ids: self.next_id=1
    def remap_tracks(self,M):
        for t in self.tracks: t.remap(M)
    def update(self,detections):
        # A track may reappear after at most max_lost_frames absent frames.
        self.tracks=[t for t in self.tracks if t.missed <= (self.max_lost_frames if t.confirmed else self.cfg["max_tentative_misses"])]
        for t in self.tracks: t.predict()
        costs=np.full((len(self.tracks),len(detections)),1e6)
        for i,t in enumerate(self.tracks):
            gate=self.cfg["gate_pixels"]*(1+.04*min(t.missed,15))
            for j,d in enumerate(detections):
                if t.category!=d.get("category",1): continue
                dist=float(np.linalg.norm(box_center(t.box)-box_center(d["bbox"])))
                if dist>gate: continue
                value=dist/gate
                if self.cfg["use_appearance"] and t.descriptor is not None and d.get("descriptor") is not None:
                    app=float(cv2.compareHist(t.descriptor,np.asarray(d["descriptor"],np.float32),cv2.HISTCMP_BHATTACHARYYA))
                    if app>self.cfg["appearance_gate"]: continue
                    aw=self.cfg["appearance_weight"]; value=(1-aw)*value+aw*app
                costs[i,j]=value
        matched=set()
        if costs.size:
            ri,ci=linear_sum_assignment(costs)
            for i,j in zip(ri,ci):
                if costs[i,j]<1e6: self.tracks[i].update(detections[j]); matched.add(j)
        self.tracks=[t for t in self.tracks if t.missed <= (self.max_lost_frames if t.confirmed else self.cfg["max_tentative_misses"])]
        for j,d in enumerate(detections):
            if j not in matched:
                self.tracks.append(Track(self.next_id,d,self.fps,self.cfg["min_hits"])); self.next_id+=1
        return list(self.tracks)
