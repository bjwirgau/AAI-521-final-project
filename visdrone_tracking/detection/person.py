"""YOLOv8 model preparation, tiled person detection, and appearance features."""

import math
import os
from pathlib import Path

import cv2
import numpy as np

from ..geometry import clip_box
from .devices import TorchRuntime


class ModelPreparer:
    """Use a local detector model or prepare it when explicitly allowed."""

    def __init__(self, detector_cfg):
        self.cfg = detector_cfg

    def prepare(self):
        """Explicit preparation; downloads official weights only when required and enabled."""
        d = self.cfg
        target=Path(d["onnx"] if d["backend"]=="opencv_dnn" else d["weights"])
        if target.is_file(): return target
        if not d["prepare_if_missing"]:
            raise FileNotFoundError(f"Missing model: {target}. Supply the model or enable prepare_if_missing.")
        os.environ["YOLO_AUTOINSTALL"]="false"
        if d["backend"]=="opencv_dnn":
            import importlib.util
            missing=[name for name in ("onnx","onnxslim") if importlib.util.find_spec(name) is None]
            if missing: raise RuntimeError("Install missing export dependencies in this kernel, then restart: "+", ".join(missing))
        TorchRuntime.load()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Model preparation requires ultralytics; install it in this kernel (plus onnx and onnxslim for export), restart, and rerun.") from exc
        weights=Path(d["weights"]); weights.parent.mkdir(parents=True,exist_ok=True)
        if weights.name not in ("yolov8n.pt","yolov8s.pt","yolov8m.pt","yolov8l.pt","yolov8x.pt") and not weights.is_file():
            raise FileNotFoundError("Custom checkpoint missing; only official YOLOv8 filenames are auto-downloaded")
        # Ultralytics places downloaded official weights at the supplied path.
        model=YOLO(str(weights))
        if d["backend"]=="ultralytics": return weights
        # Keep export dependencies explicit; disable Ultralytics runtime auto-install.
        os.environ["YOLO_AUTOINSTALL"]="false"
        try:
            exported=Path(model.export(format="onnx",imgsz=d["input_size"],batch=1,
                                      opset=12,dynamic=False,simplify=True,nms=False,device="cpu"))
        except Exception as exc:
            raise RuntimeError("ONNX export failed. Install onnx and onnxslim, restart the kernel, and rerun; or select backend='ultralytics' explicitly.") from exc
        if not exported.is_file(): raise RuntimeError("Exporter did not produce an ONNX file")
        target.parent.mkdir(parents=True,exist_ok=True)
        if exported.resolve()!=target.resolve():
            import shutil
            shutil.copy2(exported,target)
        return target


def compute_hsv_descriptor(frame,box):
    x,y,w,h=clip_box(box,frame.shape)
    crop=frame[int(y):int(math.ceil(y+h)),int(x):int(math.ceil(x+w))]
    if not crop.size: return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[16,16],[0,180,0,256])
    if hist.sum()<=0: return None
    return (hist/hist.sum()).astype(np.float32).reshape(-1).tolist()

def tile_windows(shape,size,overlap,include_full=True):
    H,W=shape[:2]; step=max(1,round(size*(1-overlap)))
    def starts(length):
        if length<=size: return [0]
        return sorted(set(list(range(0,length-size+1,step))+[length-size]))
    windows=[(x,y,min(size,W),min(size,H)) for y in starts(H) for x in starts(W)]
    if include_full: windows.insert(0,(0,0,W,H))
    return list(dict.fromkeys(windows))

def letterbox(frame,size):
    h,w=frame.shape[:2]; scale=min(size/w,size/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    left,top=(size-nw)//2,(size-nh)//2
    canvas=np.full((size,size,3),114,np.uint8)
    canvas[top:top+nh,left:left+nw]=cv2.resize(frame,(nw,nh))
    return canvas,(nw/w,nh/h,left,top)

def decode_yolov8(output,meta,crop_shape,cfg):
    a=np.asarray(output)
    channels=4+cfg["num_classes"]
    if a.ndim!=3 or a.shape[0]!=1:
        raise ValueError(f"Expected raw YOLOv8 batch-1 output, got {a.shape}")
    a=a[0]
    if a.shape[0]==channels: a=a.T
    elif a.shape[1]!=channels: raise ValueError(f"Wrong YOLO layout {a.shape}; expected {channels} channels without NMS")
    if not np.isfinite(a).all(): raise ValueError("Nonfinite network output")
    scores=a[:,4+cfg["person_class"]]
    if scores.size and (scores.min() < -1e-5 or scores.max() > 1.00001):
        raise ValueError("Expected class probabilities in [0,1], not logits")
    maximum=float(scores.max()) if scores.size else 0.
    sx,sy,left,top=meta; boxes=[]; kept_scores=[]
    for row,score in zip(a[scores>=cfg["confidence"]],scores[scores>=cfg["confidence"]]):
        cx,cy,w,h=map(float,row[:4])
        box=clip_box(((cx-w/2-left)/sx,(cy-h/2-top)/sy,w/sx,h/sy),crop_shape)
        if box[2]>0 and box[3]>0: boxes.append(box); kept_scores.append(float(score))
    return boxes,kept_scores,maximum


class PersonIdentifier:
    def __init__(self,cfg):
        self.cfg=cfg; self.stats={}; self.model_path=Path(cfg["onnx"] if cfg["backend"]=="opencv_dnn" else cfg["weights"])
        if not self.model_path.is_file(): raise FileNotFoundError(f"Model missing: {self.model_path}")
        if cfg["backend"]=="opencv_dnn":
            self.net=cv2.dnn.readNetFromONNX(str(self.model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            self.device = TorchRuntime.resolve_device(cfg["device"])
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Install ultralytics in this kernel and restart it before running inference.") from exc
            self.model=YOLO(str(self.model_path))
            if len(self.model.names)!=cfg["num_classes"]: raise ValueError("Model class count differs from configuration")
            print(f"Ultralytics inference device: {self.device}")
    def detect(self,frame):
        boxes=[]; scores=[]; maximum=0.; windows=tile_windows(frame.shape,self.cfg["tile_size"],self.cfg["tile_overlap"],self.cfg["include_full_frame"])
        for x,y,w,h in windows:
            crop=frame[y:y+h,x:x+w]
            if self.cfg["backend"]=="opencv_dnn":
                canvas,meta=letterbox(crop,self.cfg["input_size"])
                blob=cv2.dnn.blobFromImage(canvas,1/255.,(self.cfg["input_size"],self.cfg["input_size"]),swapRB=True,crop=False)
                self.net.setInput(blob)
                try: output=self.net.forward()
                except cv2.error as exc: raise RuntimeError("OpenCV DNN inference failed; use the static YOLOv8 export settings above or select the explicit Ultralytics backend") from exc
                bb,ss,mm=decode_yolov8(output,meta,crop.shape,self.cfg)
            else:
                result=self.model.predict(crop,imgsz=self.cfg["input_size"],conf=self.cfg["confidence"],iou=self.cfg["nms_iou"],
                                          classes=[self.cfg["person_class"]],device=self.device,verbose=False)[0]
                bb=[]; ss=[]
                for xyxy,score in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                    x1,y1,x2,y2=map(float,xyxy); bb.append((x1,y1,x2-x1,y2-y1)); ss.append(float(score))
                mm=max(ss,default=0.)  # this backend exposes only post-threshold scores
            maximum=max(maximum,mm)
            for b,score in zip(bb,ss):
                boxes.append((b[0]+x,b[1]+y,b[2],b[3])); scores.append(score)
        keep=cv2.dnn.NMSBoxes(boxes,scores,float(self.cfg["confidence"]),float(self.cfg["nms_iou"])) if boxes else []
        out=[]
        for i in np.asarray(keep,dtype=int).reshape(-1):
            box=clip_box(boxes[i],frame.shape)
            out.append({"bbox":box,"raw_bbox":box,"score":scores[i],"label":"person","category":1,
                        "descriptor":compute_hsv_descriptor(frame,box)})
        self.stats={"tiles":len(windows),"before_global_nms":len(boxes),"detections":len(out),"max_person_score":maximum}
        return out
