"""Provisional visible-action targets. No direct anger/frown or sad/lip mapping."""
from pathlib import Path

import numpy as np
import pandas as pd

from core.action_labels import FIVE_CLASSES

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/v8_faces.parquet"
REVIEWS = ROOT / "data/v8_pout_review.csv"
SCREEN = ROOT / "data/v8_pout_screen.csv"


def pout_signals(df):
    """Two weak movement cues. A lifted lower lip is only a 2D proxy for protrusion."""
    closed = df.geo_mar_inner.lt(.13)
    pucker = (closed & (df.bs_mouthPucker >= .63) & (df.geo_mouth_width_ratio < .81))
    lower = (closed & (df.bs_mouthShrugLower >= .55) & (df.geo_mouth_width_ratio < .96)
             & (df.geo_lower_lip_thick >= .125)
             & ((df.bs_mouthRollUpper > .008) | (df.bs_mouthPucker >= .14)
                | ((df.bs_mouthShrugLower >= .65)
                   & (df.geo_lower_lip_thick > 1.65 * df.geo_upper_lip_thick))))
    return pucker, lower


def propose(df):
    """Use existing labels for the first three classes and screen the two actions.

    These are weak targets for prototyping, not independent manual AU labels.
    The trained networks never receive the blendshape scores used for screening.
    """
    def pair(key):
        left, right = (df["bs_" + key + side] for side in ("Left", "Right"))
        return (left + right) * .5, np.minimum(left, right)

    brow, brow_min = pair("browDown")
    _, down_min = pair("mouthFrown")
    smile, _ = pair("mouthSmile")
    basic = (df.visible_ratio >= .80) & (df.yaw.abs() <= 36) & (df.pitch.abs() <= 32)
    good = (basic & df.yaw.abs().le(28) & df.pitch.abs().le(24)
            & df["roll"].abs().le(20) & df.geo_ear.gt(.11) & (smile < .15))
    frown = (good & (brow_min >= .22) & (brow >= .33) & (down_min < .11)
             & (df.geo_brow_eye_dist < .40) & (df.geo_mar_inner < .24))
    pucker, lower = pout_signals(df)
    pout = good & (pucker | lower) & (brow_min < .42)
    out = pd.Series("", index=df.index, dtype="str")
    # Resting low brows / low corners are important negative examples. Do not
    # relabel a neutral photograph on the strength of its face geometry alone.
    # A high pucker coefficient is common on some resting faces. Keep these
    # negatives rather than excluding the most informative neutral examples.
    out.loc[basic & df.label.eq("neutral") & (smile < .25)
            & (brow < .55) & (df.geo_mar_inner < .18)] = "neutral"
    out.loc[basic & df.label.eq("smile") & (smile >= .20)] = "smile"
    out.loc[basic & df.label.eq("surprise") & (df.geo_mar_inner >= .08)
            & (smile < .35)] = "surprise"
    # A single-label head cannot learn a consistent target from competing actions.
    candidates = ~df.label.isin(["neutral", "smile"])
    out.loc[frown & ~pout & candidates] = "frown"
    out.loc[pout & ~frown & candidates] = "pout"
    out.loc[frown & pout & candidates] = ""
    return out


def screened(df):
    """A visual pass on training thumbnails only, separate from human reviews.

    Ambiguous/occluded examples are excluded. Additional lower-lip candidates
    remain weak labels. Never use this list to change validation or test rows.
    """
    out = propose(df)
    if "split" in df and "uid" in df:
        table = pd.read_csv(SCREEN, dtype=str, keep_default_na=False)
        if not table.uid.is_unique or not table.decision.isin(["exclude", "lower_candidate"]).all():
            raise ValueError("Invalid v8 training screen")
        changes = df.uid.map(table.set_index("uid").decision)
        fit = df.split.eq("fit")
        out.loc[fit & changes.eq("exclude")] = ""
        out.loc[fit & changes.eq("lower_candidate") & ~df.label.isin(["neutral", "smile"])] = "pout"
    return out


def assigned(df, reviews=REVIEWS):
    """Last explicit review of a UID wins. No camera or marker files are read."""
    out = screened(df)
    provenance = pd.Series("screened", index=df.index, dtype="str")
    if reviews.is_file():
        checked = pd.read_csv(reviews, dtype=str, keep_default_na=False)
        if not checked.action.isin([*FIVE_CLASSES, "exclude"]).all() or not checked.uid.isin(df.uid).all():
            raise ValueError("Unknown action or image ID in the review CSV")
        latest = checked.drop_duplicates("uid", keep="last").set_index("uid").action
        use = df.uid.isin(latest.index)
        provenance.loc[use] = "reviewed"
        out.loc[use] = df.loc[use, "uid"].map(latest).replace("exclude", "")
    return df.assign(action=out, provenance=provenance)
