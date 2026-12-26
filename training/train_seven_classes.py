"""Train and evaluate seven-class RAF models using disjoint image-hash partitions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from core.classifier import (augment_mirror_training_data, apply_class_score_weights, compute_metrics_summary,
                        compute_mild_class_weights, get_feature_columns, save_confusion_matrix_plot)
from core.feature_extractor import FEATURE_SCHEMA_VERSION

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"; MODELS=ROOT/"models"; OUTPUTS=ROOT/"outputs"
CLASSES=["neutral","smile","surprise","sad","anger","disgust","fear"]

def make_mapping():
    d=pd.read_parquet(DATA/"raf_hrffa_v4.parquet",columns=["split","dhash","label"])
    d=d[d.split.eq("train")]
    fit, rest=train_test_split(d,test_size=.2,stratify=d.label,random_state=42)
    cal,val=train_test_split(rest,test_size=.5,stratify=rest.label,random_state=43)
    return {str(h):part for part,frame in (("fit",fit),("calibration",cal),("validation",val)) for h in frame.dhash}

def evaluate(probs,classes,y,weights):
    q=apply_class_score_weights(probs,classes,weights)
    return compute_metrics_summary(y,np.asarray(classes)[q.argmax(axis=1)],CLASSES)

def tune_weights(probs,classes,y):
    # Start from unit scores and select one bounded pass on validation only.
    weights={c:1. for c in classes}
    def objective(m):
        return .8*m["macro_f1"]+.2*m["accuracy"]
    base=evaluate(probs,classes,y,weights)
    for cls in ("fear","disgust","anger","sad","surprise","neutral","smile"):
        candidates=[]
        for f in (.8,1.,1.25,1.5,1.8,2.2,2.6):
            w=dict(weights);w[cls]=f
            m=evaluate(probs,classes,y,w)
            candidates.append((objective(m),-abs(f-1.),f))
        weights[cls]=max(candidates)[2]
    return weights,base,evaluate(probs,classes,y,weights)

def train(backend,mapping):
    feature_set="landmarks_geo" if backend=="hrffa" else "fused_blendshapes"
    model_type="svm" if backend=="hrffa" else "hgb"
    df=pd.read_parquet(DATA/f"raf_{backend}_v4.parquet")
    tr=df[df.split.eq("train")].copy(); groups=tr.dhash.astype(str).map(mapping)
    if groups.isna().any():
        # Rare extractor-only images: exclude from fit/validation so backends share assignment.
        print(backend,"excluded hashes absent from common mapping",int(groups.isna().sum()),flush=True)
    fit,cal,val=[tr[groups.eq(part)].copy() for part in ("fit","calibration","validation")]
    test=df[df.split.eq("test")].copy()
    parts=[fit,cal,val,test]
    for i,a in enumerate(parts):
        assert set(a.label)==set(CLASSES)
        assert all(not(set(a.dhash)&set(b.dhash)) for b in parts[i+1:])
    cols=get_feature_columns(feature_set)
    X,y=augment_mirror_training_data(fit[cols].to_numpy(np.float32),fit.label.to_numpy(str),feature_set)
    class_weights=compute_mild_class_weights(fit.label.to_numpy(str),power=.50)
    sw=np.asarray([class_weights[str(v)] for v in y])
    if backend=="hrffa":
        est=SVC(kernel="rbf",C=4.,gamma="scale",cache_size=768,random_state=42)
    else:
        est=HistGradientBoostingClassifier(max_iter=200,learning_rate=.08,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.,random_state=42,early_stopping=False)
    pipe=Pipeline([("scaler",StandardScaler()),("clf",est)])
    print(backend,"fit",len(fit),"mirror train",len(X),"cal",len(cal),"val",len(val),"historical test",len(test),flush=True)
    with threadpool_limits(limits=6):
        pipe.fit(X,y,clf__sample_weight=sw)
        print(backend,"fit complete, calibrating",flush=True)
        model=CalibratedClassifierCV(FrozenEstimator(pipe),method="sigmoid")
        model.fit(cal[cols].to_numpy(np.float32),cal.label.to_numpy(str))
        pv=model.predict_proba(val[cols].to_numpy(np.float32));yv=val.label.to_numpy(str)
        weights,base,vm=tune_weights(pv,model.classes_,yv)
        pt=model.predict_proba(test[cols].to_numpy(np.float32));yt=test.label.to_numpy(str)
        tm=evaluate(pt,model.classes_,yt,weights)
    name="deploy_v4_hrffa_seven_svm.pkl" if backend=="hrffa" else "deploy_v4_mp_seven_hgb.pkl"
    metrics={"backend":backend,"model_type":model_type,"model_file":name,"feature_set":feature_set,
        "split_counts":{"fit":len(fit),"calibration":len(cal),"validation":len(val),"historical_test":len(test)},
        "train_augmented":len(X),"class_train_weights":class_weights,"class_score_weights":weights,
        "validation_unadjusted":base,"validation_adjusted":vm,"historical_test":tm,
        "split_limit":"Exact dHash disjoint, not subject-disjoint; historical test previously used in development."}
    bundle={"model":model,"classes":list(model.classes_),"backend":backend,"type":model_type,
            "feature_set":feature_set,"feature_cols":cols,"feature_schema":FEATURE_SCHEMA_VERSION,"class_score_weights":weights,
            "rejection_threshold":0.,"min_visible_ratio":0.,"test_accuracy":tm["accuracy"],"test_macro_f1":tm["macro_f1"],"metrics":metrics}
    path=MODELS/name;tmp=path.with_suffix(".tmp.pkl");joblib.dump(bundle,tmp);tmp.replace(path)
    (OUTPUTS/f"deploy_v4_{backend}_seven.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    save_confusion_matrix_plot(np.asarray(tm["confusion_matrix"]),CLASSES,f"Seven-class RAF-DB | {backend}",OUTPUTS/f"deploy_v4_{backend}_seven_cm.png")
    print(backend,"accuracy",tm["accuracy"],"macroF1",tm["macro_f1"],"recall",tm["per_class_recall"],flush=True)
    return metrics

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--backend",choices=["all","hrffa","mediapipe"],default="all");args=parser.parse_args()
    mapping=make_mapping()
    backends=["mediapipe","hrffa"] if args.backend=="all" else [args.backend]
    metrics=[train(b,mapping) for b in backends]
    if args.backend=="all":
        (OUTPUTS/"deploy_v4_seven_summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":main()
