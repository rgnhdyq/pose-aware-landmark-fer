"""Train the v8 motion classifier on public data or an explicit local session. The CNN stays frozen."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from core.fusion_v8 import MODEL_PATH, MODEL_TYPE, ActionNet
from core.pout_trial import (TRIAL_TYPE, PROJECT_TRIAL_PATH as TRIAL_PATH, PUBLIC_TRIAL_PATH, LOCAL_DIR, FIVE_CLASSES, FEATURE_SCHEMA_VERSION,
                         BLENDSHAPE_NAMES, POUT, combine, motion_features, motion_probs)
from training.train_v8 import evaluate, tensors
from training.v8_labels import assigned, CACHE

PRIVATE_SESSIONS = CACHE.with_name("local_pout_sessions.json")
FRAME_IDS = (662,705,762,780,791,816,826,837,848,1002,1009,1033,1041,1048,1176,1191,1209,1219)
REPORT = TRIAL_PATH.parent.parent / "outputs/trial_v8_pout.json"
COORDS = [f"feat_{i}" for i in range(136)]
BS_COLS = ["bs_" + name for name in BLENDSHAPE_NAMES]
COLS = COORDS + BS_COLS
STRENGTH = .35


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check_marks(rows):
    if (tuple(r.get("frame_id") for r in rows) != FRAME_IDS
            or any((r.get("backend"), r.get("source"), r.get("label"), r.get("track_id"),
                    r.get("feature_schema"), r.get("fusion_mode")) !=
                   ("mediapipe", "camera", "pout", 1, FEATURE_SCHEMA_VERSION, "fusion")
                   for r in rows)):
        raise ValueError("Expected the specified 18 marked camera frames only")
    return motion_features(rows)


def load_tables():
    # Exclude the aligned pixel column from all fit inputs.
    meta = ["source", "subject_id", "dhash", "uid", "split", "label", "feature_schema",
            "backend", "visible_ratio", "yaw", "pitch", "roll", "geo_ear", "geo_brow_eye_dist",
            "geo_mar_inner", "geo_mouth_width_ratio", "geo_lower_lip_thick", "geo_upper_lip_thick"]
    df = assigned(pd.read_parquet(CACHE, columns=meta + COLS))
    if (not df.uid.is_unique or df.groupby("dhash").split.nunique().max() != 1
            or df.groupby(["source","subject_id"]).split.nunique().max() != 1
            or set(df.feature_schema) != {FEATURE_SCHEMA_VERSION} or set(df.backend) != {"mediapipe"}):
        raise ValueError("Invalid public data splits or schema")
    return df


def block(df):
    x = df[COLS].to_numpy(dtype=np.float64, copy=True)
    y = pd.Index(FIVE_CLASSES).get_indexer(df.action)
    if not np.isfinite(x).all() or set(y) != set(range(len(FIVE_CLASSES))):
        raise ValueError("Invalid features or missing labels")
    return x, y


def fit(train, extra, regularization, power):
    x, y = train
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(.02)
    # The coefficient block and the larger coordinate block have comparable influence.
    scale[:136] *= 2.
    weights = (len(y)/(len(FIVE_CLASSES)*np.bincount(y)))**power
    w = weights[y]
    if len(extra):
        x = np.concatenate((x,extra))
        y = np.r_[y, np.full(len(extra), POUT)]
        # Closely spaced frames of one action share six positives' total weight.
        w = np.r_[w,np.full(len(extra),weights[POUT]*6/len(extra))]
    clf = LogisticRegression(C=regularization, max_iter=600, tol=1e-6)
    clf.fit(((x-mean)/scale).clip(-5.,5.), y, sample_weight=w)
    return dict(mean=mean,scale=scale,weights=clf.coef_,bias=clf.intercept_)


def summary(y, probs):
    return evaluate(y,probs.argmax(1))


def motion_eval(params, x):
    probs = motion_probs(params,x)
    return dict(n=len(x), predictions=dict(zip(FIVE_CLASSES,
                np.bincount(probs.argmax(1),minlength=len(FIVE_CLASSES)).tolist())),
                mean_pout=float(probs[:,POUT].mean()))


def replay(rows, params):
    # Baseline scores are only used for comparison AFTER the fit, never as features.
    raw = np.array([[r["raw_probs"][name] for name in FIVE_CLASSES] for r in rows])
    motion = motion_probs(params, motion_features(rows))
    trial = combine(raw, motion, STRENGTH)
    return {name:{"hits":int((v.argmax(1)==POUT).sum()), "mean_pout":float(v[:,POUT].mean()),
                  "min_pout":float(v[:,POUT].min())}
            for name,v in (("original",raw),("motion",motion),("enhanced",trial))}


@torch.inference_mode()
def evaluate_public(df, frozen, control, trial):
    # Load public TEST pixels only for frozen-model scoring; never for optimization.
    test = df.loc[df.split.eq("test")].copy()
    images = pd.read_parquet(CACHE, columns=["uid","aligned"],filters=[("split","=","test")])
    test["aligned"] = test.uid.map(images.set_index("uid").aligned)
    imgs,pts,y = tensors(test)
    model = ActionNet()
    model.load_state_dict(frozen)
    model.eval()
    raw = torch.cat([model(a,b)["fusion"].softmax(1)
                     for a,b in zip(imgs.split(128),pts.split(128))]).numpy()
    x = test[COLS].to_numpy(dtype=np.float64)
    base_motion = motion_probs(control,x)
    motion = motion_probs(trial,x)
    scores = {"original":raw, "public_motion":base_motion, "motion":motion,
              "public_enhanced":combine(raw,base_motion,STRENGTH),
              "enhanced":combine(raw,motion,STRENGTH)}
    screened = y.numpy()>=0
    neutral = test.label.eq("neutral").to_numpy()
    return {name:{**summary(y.numpy()[screened],s[screened]),
                  "all_original_neutral":dict(zip(FIVE_CLASSES,np.bincount(
                      s[neutral].argmax(1),minlength=len(FIVE_CLASSES)).tolist()))}
            for name,s in scores.items()}


def train():
    torch.set_num_threads(4)
    if not PRIVATE_SESSIONS.is_file():
        raise FileNotFoundError("Private session selection is local only. For the public model use --public-only.")
    sessions = json.loads(PRIVATE_SESSIONS.read_text(encoding="utf-8-sig"))
    folder = LOCAL_DIR / "annotations"
    rows = read_rows(folder / sessions["pout"])
    extra = check_marks(rows)
    df = load_tables()
    train_set, valid = [block(df[df.split.eq(k) & df.action.ne("")]) for k in ("fit","validation")]
    valid_results = []
    with threadpool_limits(limits=1,user_api="blas"):
        for power in (0., .25, .45, .65):
            for c in (.005,.025,.125):
                params = fit(train_set,extra,c,power)
                score = summary(valid[1],motion_probs(params,valid[0]))
                valid_results.append(dict(C=c, power=power, macro_f1=score["macro_f1"],
                                          neutral_as_pout=score["confusion"][0][POUT]))
        selected = max(valid_results,key=lambda item:item["macro_f1"])
        control = fit(train_set,extra[:0],selected["C"],selected["power"])
        trial = fit(train_set,extra,selected["C"],selected["power"])
    source = torch.load(MODEL_PATH,map_location="cpu",weights_only=True)
    if source["type"] != MODEL_TYPE or source["classes"] != FIVE_CLASSES:
        raise ValueError("Expected original v8 pout model")
    payload = dict(type=TRIAL_TYPE, classes=FIVE_CLASSES, coefficients=list(BLENDSHAPE_NAMES),
                   feature_schema=FEATURE_SCHEMA_VERSION, strength=STRENGTH, weights=source["weights"],
                   motion={k:torch.from_numpy(v.copy()) for k,v in trial.items()})
    report = dict(classes=FIVE_CLASSES, public_fit=len(train_set[1]), private_fit=len(rows),
                  private_effective_positives=6, features={"coordinates":136,"coefficients":51},
                  selection="motion macro F1 on public validation only", validation=valid_results,
                  selected=selected, strength=STRENGTH, public_test=evaluate_public(df,source["weights"],control,trial),
                  original_session_control=replay(rows,control), original_session_train_replay=replay(rows,trial),
                  limitations=["Private pout replay contains training data. No independent private pout test.",
                               "Earlier neutral features are only available for motion-only checks.",
                               "Some public targets were screened with blendshapes used as model inputs.",
                               "All test metrics are diagnostic, not independent accuracy estimates."])
    # Older user marks are read ONLY for separate out-of-fit diagnostics.
    older = [r for file in sessions.get("neutral", []) if (folder/file).is_file()
             for r in read_rows(folder/file) if r.get("label")=="neutral"
             and r.get("backend")=="mediapipe" and r.get("source")=="camera"]
    if older:
        nx = motion_features(older)
        report["older_neutral_motion_only"] = {"public_only":motion_eval(control,nx),
                                               "with_marks":motion_eval(trial,nx)}
    TRIAL_PATH.parent.mkdir(parents=True,exist_ok=True)
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    tmp = TRIAL_PATH.with_suffix(".pt.tmp")
    torch.save(payload,tmp)
    from core.pout_trial import PoutClassifier
    loaded = PoutClassifier(tmp)
    if not all(torch.equal(v,loaded.model.state_dict()[k]) for k,v in source["weights"].items()):
        raise ValueError("Original CNN and fusion weights must remain identical")
    tmp.replace(TRIAL_PATH)
    REPORT.with_suffix(".json.tmp").write_text(json.dumps(report,indent=2,ensure_ascii=False,
                                                        allow_nan=False),encoding="utf-8")
    REPORT.with_suffix(".json.tmp").replace(REPORT)
    print("Selected",selected)
    for key,metric in report["public_test"].items():
        print(key, "macro F1",round(metric["macro_f1"],4),"pout",metric["confusion"][POUT],
              "original neutral",metric["all_original_neutral"])
    for key in ("original_session_control","original_session_train_replay","older_neutral_motion_only"):
        print(key, report.get(key))
    print(TRIAL_PATH)


def train_public():
    """Reproduce the fixed public-data control without reading a camera session."""
    from core.pout_trial import PoutClassifier
    df = load_tables()
    fit_rows = df[df.split.eq("fit") & df.action.ne("")]
    x, y = block(fit_rows)
    with threadpool_limits(limits=1, user_api="blas"):
        params = fit((x, y), x[:0], regularization=0.025, power=0.25)
    source = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if source["type"] != MODEL_TYPE or source["classes"] != FIVE_CLASSES:
        raise ValueError("Expected original v8 pout model")
    payload = dict(type=TRIAL_TYPE, classes=FIVE_CLASSES, coefficients=list(BLENDSHAPE_NAMES),
                   feature_schema=FEATURE_SCHEMA_VERSION, strength=STRENGTH, weights=source["weights"],
                   motion={k: torch.from_numpy(v.copy()) for k, v in params.items()})
    tmp = PUBLIC_TRIAL_PATH.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    PoutClassifier(tmp)
    tmp.replace(PUBLIC_TRIAL_PATH)
    print(f"Public training samples: {len(y)}. Saved {PUBLIC_TRIAL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-only", action="store_true", help="Rebuild only the public v8 model")
    if parser.parse_args().public_only:
        train_public()
    else:
        train()
