"""Offline evaluation on genuinely independent, consenting video clips.
Manifest CSV columns: video,start_sec,end_sec,label. Use neutral, smile, surprise,
frown or pout. The default uses MediaPipe and enhanced five-action fusion.
Optional condition and subject_id columns support per-condition/person summaries.
Each video starts with a fresh temporal analyzer and no personal calibration.
No camera, image export, or network upload; JSON only. Use an entirely held-out person/session set.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from core.classifier import compute_metrics_summary
from core.feature_extractor import create_feature_extractor
from core.fusion_v8 import FusionClassifier, MODES
from core.pout_trial import PoutClassifier, TRIAL_PATH
from core.temporal_analyzer import TemporalExpressionAnalyzer


POUT_MODES = (*MODES, "baseline", "motion")


def _load_classifier(model_path: str | Path | None, mode: str) -> FusionClassifier:
    model = TRIAL_PATH if model_path is None else Path(model_path).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Missing model: {model}")
    if model.suffix.lower() != ".pt":
        raise ValueError("Expected a five-action .pt model")
    classifier = PoutClassifier
    if model_path is not None:
        # A renamed checkpoint must select the same network as the original file.
        import torch
        model_type = torch.load(model, map_location="cpu", weights_only=True).get("type")
        if model_type == FusionClassifier.model_type:
            classifier = FusionClassifier
        elif model_type != PoutClassifier.model_type:
            raise ValueError(f"Unsupported model type in {model.name}")
    allowed = POUT_MODES if classifier is PoutClassifier else MODES
    if mode not in allowed:
        raise ValueError(f"Invalid mode {mode!r} for {model.name}. Choose from {', '.join(allowed)}")
    return classifier(model)


def measure(
    manifest: Path,
    backend: str = "mediapipe",
    *,
    model_path: str | Path | None = None,
    fusion_mode: str = "fusion",
) -> dict:
    if backend != "mediapipe":
        raise ValueError("Five-action recognition requires MediaPipe")
    clf = _load_classifier(model_path, fusion_mode)
    model = clf.model_path
    classes = list(clf.classes)

    groups = defaultdict(list)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            if row["label"] not in classes:
                raise ValueError(
                    f"{manifest.name}:{line}: invalid label {row['label']!r} for {model.name}. "
                    f"Expected one of {', '.join(classes)}"
                )
            video = Path(row["video"])
            if not video.is_absolute(): video = manifest.parent / video
            start, end = float(row["start_sec"]), float(row["end_sec"])
            if not np.isfinite([start,end]).all() or start < 0 or end <= start:
                raise ValueError(f"Invalid annotation: {row}")
            groups[video.resolve()].append((start,end,row["label"],row.get("condition", "unspecified"),row.get("subject_id", "unspecified")))
    if not groups: raise ValueError("Empty manifest")
    all_true, all_pred = [], []
    cond = defaultdict(lambda: [[],[]]); subj = defaultdict(lambda: [[],[]]); transitions=[]; stable_pairs=stable_flips=0; infer_ms=[]
    for video, annotations in groups.items():
        annotations.sort()
        if any(a[1] > b[0] for a,b in zip(annotations,annotations[1:])):
            raise ValueError(f"Overlapping segments: {video.name}")
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened(): cap.release(); raise OSError(f"Cannot open {video.name}")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps<=1: cap.release(); raise ValueError(f"Invalid video FPS: {video.name}")
        ext=create_feature_extractor(backend,static_mode=False)
        a=TemporalExpressionAnalyzer(classes=classes, dynamic_weight=False)
        frame_no=0; seg=0; pred_rows=defaultdict(list)
        try:
            while True:
                ok,img=cap.read()
                if not ok: break
                t=frame_no/fps; frame_no+=1
                while seg < len(annotations) and t>=annotations[seg][1]: seg+=1
                if seg>=len(annotations): break
                res=ext.process_frame(img)
                if res["detected"]:
                    _, _, p = clf.predict_many([res], frame_bgr=img, mode=fusion_mode)[0]
                    out=a.update(p,timestamp=t,geo_metrics=res.get("geo_metrics"),
                                 head_pose=res.get("head_pose"),blendshapes=res.get("blendshapes"))
                    pred=out["smooth_label"]
                else:
                    a.update(None, detected=False,timestamp=t);pred="No Face"
                start,end,label,condition,person=annotations[seg]
                if t<start: continue
                all_true.append(label);all_pred.append(pred);cond[condition][0].append(label);cond[condition][1].append(pred);subj[person][0].append(label);subj[person][1].append(pred)
                pred_rows[seg].append((t,pred));infer_ms.append(float(res.get("infer_ms",0.0)))
            for k,(start,end,label,_,_) in enumerate(annotations):
                rows=pred_rows[k]
                if not rows or rows[-1][0]+2/fps < end: raise ValueError(f"Annotation beyond/without video frames: {video.name} {start}-{end}")
                stable=[p for t,p in rows if t-start>=.5]
                stable_pairs+=max(0,len(stable)-1);stable_flips+=sum(x!=y for x,y in zip(stable,stable[1:]))
                if k and annotations[k-1][2]!=label:
                    correct=next((t-start for t,p in rows if p==label),None)
                    transitions.append({"seconds":correct,"missed":correct is None})
        finally: cap.release();ext.close()
    labels=classes+["Unknown","No Face"]
    def summary(y,p):
        y=np.asarray(y);p=np.asarray(p);accepted=np.isin(p,classes)
        # Recall of each target includes rejected and missed detections in denominator.
        m=compute_metrics_summary(y,p,labels=classes)
        from sklearn.metrics import confusion_matrix
        m["confusion_matrix_with_rejection"]=confusion_matrix(y,p,labels=labels).tolist();m["confusion_labels"]=labels
        m["coverage"]=float(accepted.mean());m["accepted_accuracy"]=float(np.mean(y[accepted]==p[accepted])) if accepted.any() else None
        m["no_face"]=int(np.sum(p=="No Face"));m["uncertain"]=int(np.sum(p=="Unknown"));return m
    if not all_true: raise ValueError("No annotated frames evaluated")
    valid=[r["seconds"] for r in transitions if not r["missed"]]
    return {"backend":backend,"model":model.name,"model_classes":list(clf.classes),"personal_calibration":False,
            "model_type":clf.model_type,"fusion_mode":fusion_mode,
            "videos":len(groups),"overall":summary(all_true,all_pred),
            "conditions":{k:summary(*v) for k,v in cond.items()},"subjects":{k:summary(*v) for k,v in subj.items()},
            "stable_flip_rate":stable_flips/max(1,stable_pairs),"transition_count":len(transitions),"transition_misses":sum(r["missed"] for r in transitions),
            "mean_successful_transition_sec":float(np.mean(valid)) if valid else None,"mean_extract_ms":float(np.mean(infer_ms))}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--backend", choices=("mediapipe",), default="mediapipe")
    p.add_argument("--model", type=Path, help="Enhanced .pt file (default) or original models/deploy_v8_fusion_pout.pt")
    p.add_argument("--fusion-mode", choices=POUT_MODES, default="fusion",
                   help="Enhanced weights also support baseline (original fusion) and motion (actions + coordinates)")
    p.add_argument("--output", type=Path, default=Path("outputs/video_benchmark.json"))
    args = p.parse_args()
    result = measure(args.manifest, args.backend, model_path=args.model, fusion_mode=args.fusion_mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.output)
