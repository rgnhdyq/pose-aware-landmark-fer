"""Optional five-class classifier on 68 x/y pairs and MediaPipe action scores.

The stock v8 network is frozen and included solely for A/B inference.
"""
import os
from pathlib import Path

import numpy as np
import torch

from core.feature_extractor import BLENDSHAPE_NAMES, FEATURE_SCHEMA_VERSION
from core.fusion_v8 import ActionNet, FIVE_CLASSES, FusionClassifier

LOCAL_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SSPU-Expression"
PROJECT_TRIAL_PATH = Path(__file__).resolve().parents[1] / "models/trial_v8_pout.pt"
LEGACY_TRIAL_PATH = LOCAL_DIR / "models/trial_v8_pout.pt"
PUBLIC_TRIAL_PATH = PROJECT_TRIAL_PATH.with_name("public_v8_pout.pt")
# Prefer this checkout. A public clone runs without personal annotation files.
TRIAL_PATH = next((p for p in (PROJECT_TRIAL_PATH, PUBLIC_TRIAL_PATH, LEGACY_TRIAL_PATH)
                   if p.is_file()), PUBLIC_TRIAL_PATH)
TRIAL_TYPE = "v8_motion_review_1"
POUT = FIVE_CLASSES.index("pout")
N_FEATURES = 136 + len(BLENDSHAPE_NAMES)
LIMIT = 1.5


def motion_features(faces):
    """Do not read pixels, old predictions or the annotated target here."""
    result = np.empty((len(faces), N_FEATURES), np.float64)
    for row, face in zip(result, faces):
        if face.get("feature_schema", FEATURE_SCHEMA_VERSION) != FEATURE_SCHEMA_VERSION:
            raise ValueError("Invalid landmark schema")
        bs = face.get("blendshapes") or {}
        if not all(k in bs for k in BLENDSHAPE_NAMES):
            raise ValueError("Missing MediaPipe action coefficients")
        row[:136] = np.asarray(face["norm_vector"], dtype=np.float64).reshape(136)
        row[136:] = [bs[k] for k in BLENDSHAPE_NAMES]
    if not np.isfinite(result).all():
        raise ValueError("Invalid motion features")
    return result


def motion_probs(params, features):
    normalized = ((features - params["mean"]) / params["scale"]).clip(-5., 5.)
    logits = normalized @ params["weights"].T + params["bias"]
    likelihood = np.exp(logits - logits.max(axis=1, keepdims=True))
    return likelihood / likelihood.sum(axis=1, keepdims=True)


def combine(raw, motion, strength):
    """Blend only the log-odds of pout. Preserve the other four pairwise odds."""
    def log_odds(a):
        p = a[:, POUT].clip(1e-6, 1-1e-6)
        return np.log(p) - np.log1p(-p)
    raw = np.asarray(raw, dtype=np.float64)
    delta = np.clip(strength * (log_odds(motion) - log_odds(raw)), -LIMIT, LIMIT)
    updated = raw.copy()
    updated[:, POUT] *= np.exp(delta)
    return updated / updated.sum(axis=1, keepdims=True)


def as_predictions(probabilities):
    results = []
    for row in probabilities.tolist():
        top = int(np.argmax(row))
        results.append((FIVE_CLASSES[top], row[top], dict(zip(FIVE_CLASSES, row))))
    return results


class PoutClassifier(FusionClassifier):
    model_type = TRIAL_TYPE

    def __init__(self, model_path=TRIAL_PATH):
        self.model_path = Path(model_path)
        data = torch.load(self.model_path, map_location="cpu", weights_only=True)
        if (data.get("type") != TRIAL_TYPE or data.get("classes") != FIVE_CLASSES
                or data.get("coefficients") != list(BLENDSHAPE_NAMES)
                or data.get("feature_schema") != FEATURE_SCHEMA_VERSION):
            raise ValueError("Incompatible trial model or feature order")
        self.classes = list(FIVE_CLASSES)
        torch.set_num_threads(min(2, torch.get_num_threads()))
        self.model = ActionNet()
        self.model.load_state_dict(data["weights"])
        self.model.eval()
        self.strength = float(data["strength"])
        if not 0. < self.strength <= 1.:
            raise ValueError("Invalid adjustment strength")
        sizes = dict(mean=(N_FEATURES,), scale=(N_FEATURES,),
                     weights=(len(self.classes), N_FEATURES), bias=(len(self.classes),))
        self.params = {k: data["motion"][k].numpy() for k in sizes}
        if (any(v.shape != sizes[k] or not np.isfinite(v).all() for k, v in self.params.items())
                or (self.params["scale"] <= 0.).any()):
            raise ValueError("Invalid motion weights")

    def predict_many(self, faces, frame_bgr=None, mode="fusion"):
        for face in faces:
            face.pop("baseline_probs", None)
            face.pop("motion_probs", None)
        if mode == "motion":
            for face in faces:
                face.pop("branch_probs", None)
            return as_predictions(motion_probs(self.params, motion_features(faces))) if faces else []
        base = super().predict_many(faces, frame_bgr, mode="fusion" if mode == "baseline" else mode)
        if mode != "fusion" or not base:
            return base
        valid = [i for i, f in enumerate(faces)
                 if all(k in (f.get("blendshapes") or {}) for k in BLENDSHAPE_NAMES)]
        if valid:
            raw = np.array([[base[i][2][k] for k in self.classes] for i in valid])
            motion = motion_probs(self.params, motion_features([faces[i] for i in valid]))
            updated = as_predictions(combine(raw, motion, self.strength))
            for i, result, scores in zip(valid, updated, motion.tolist(), strict=True):
                faces[i]["baseline_probs"] = dict(base[i][2])
                faces[i]["motion_probs"] = dict(zip(self.classes, scores))
                base[i] = result
        return base
