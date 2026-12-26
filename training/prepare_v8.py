"""Build the unscreened v8 face cache from local public images and v5 splits.

Rows retain their source labels. The downstream action selection is separate.
All 224 model inputs are refreshed from the same detection used for the crop.
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from core.classifier import extract_feature_vector_from_result, get_feature_columns
from training.extract_datasets import compute_dhash64
from training.extract_seven_classes import LABELS as RAF_LABELS
from core.feature_extractor import FaceFeatureExtractor, FEATURE_SCHEMA_VERSION
from training.prepare_ck_v5 import LABELS as CK_LABELS
from training.prepare_v_expression import CACHE, LABELS as VEXPR_LABELS
from training.train_v5 import DATA, load_sets
from core.v8_crop import aligned_gray

DEST = DATA / "v8_faces.parquet"
COLS = get_feature_columns("fused_blendshapes")


def source_rows():
    sets = load_sets("mediapipe")
    raf = sets["raf"].copy()
    # load_sets changes the split names. Restore the original file lookup by hash.
    lookup = pd.read_parquet(DATA / "raf_mediapipe_v4.parquet", columns=["dhash", "split"])
    raf["raw_split"] = raf.dhash.map(lookup.set_index("dhash").split)
    raf["uid"] = "raf_" + raf.raw_split + "_" + raf.sample_id.astype(str)
    ck = sets["ck"].query("variant == 'original'").copy()
    vex = sets["vexpr"].loc[sets["vexpr"].detected].copy()
    ck["uid"] = "ck_" + ck.sample_id.astype(str)
    vex["uid"] = "vexpr_" + vex.sample_id.astype(str)
    raf["detected"] = ck["detected"] = True
    frames = [raf.assign(source="raf"), ck.assign(source="ck"), vex.assign(source="vexpr")]
    df = pd.concat(frames, ignore_index=True)
    if (not df.uid.is_unique or df.uid.isna().any() or not df.columns.is_unique
            or set(df.feature_schema) != {FEATURE_SCHEMA_VERSION} or set(df.backend) != {"mediapipe"}):
        raise ValueError("Invalid input feature tables or source identifiers")
    return df


def image_inputs(df):
    files = {}
    for split in ("train", "test"):
        raw = pd.read_parquet(DATA / f"raf_db_{split}.parquet")
        files[split] = [(RAF_LABELS[int(r.label)], r.image["bytes"]) for r in raw.itertuples()]
    ck = pd.read_parquet(DATA / "ck_raw.parquet")
    files["ck"] = {i: (CK_LABELS.get(r.label), r.image["bytes"]) for i, r in ck.iterrows()}
    cols = ["source", "raw_split", "sample_id", "filename", "uid", "label", "dhash"]
    for src, split, idx, file, uid, label, dhash in df[cols].itertuples(index=False, name=None):
        if src == "vexpr":
            match = re.fullmatch(r"V\d+_S002_L2_E0([1-7])_C7\.JPG", file, re.I)
            if not match:
                raise ValueError(f"Invalid cached filename for {uid}")
            expected, data = VEXPR_LABELS[int(match[1])-1], CACHE / file
        else:
            expected, data = files[split if src == "raf" else "ck"][int(idx)]
        if expected != label:
            raise ValueError(f"Label mismatch for {uid}")
        yield uid, dhash, data


def detect(ext, frame, full):
    if full:
        faces, _ = ext.process_faces(frame)
        def area(face):
            x1, y1, x2, y2 = face["head_bbox"]
            return (x2-x1) * (y2-y1)
        return frame, max(faces, key=area, default=None), False
    # Same padded-then-direct fallback as process_cropped_face. Keep the exact
    # 256x256 inference canvas so no conversion of landmark coordinates is needed.
    pad = round(.20 * max(frame.shape[:2]))
    padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    for image in (padded, frame):
        canvas = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)
        result = ext.process_frame(canvas)
        if result["detected"]:
            return canvas, result, image is frame
    return None, None, False


def prepare(workers=4):
    start = monotonic()
    df = source_rows()
    inputs = list(image_inputs(df))
    old = df[COLS].to_numpy(np.float32)
    fresh = np.empty_like(old)
    pose = np.empty((len(df), 4), np.float64)
    visibility = np.empty((len(df), 68), np.int64)
    direct = np.zeros(len(df), bool)
    crops = [None] * len(df)
    print(f"Preparing {len(inputs)} faces with {workers} workers", flush=True)

    def worker(offset):
        ext = None
        previous = None
        try:
            for i in range(offset, len(inputs), workers):
                uid, expected, raw = inputs[i]
                full = uid.startswith("vexpr_")
                if full != previous:
                    if ext is not None:
                        ext.close()
                    ext = FaceFeatureExtractor(static_mode=True, max_faces=4 if full else 1)
                    previous = full
                data = raw.read_bytes() if full else raw
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or f"{compute_dhash64(frame):016x}" != expected:
                    raise ValueError(f"Image mismatch for {uid}")
                canvas, face, direct[i] = detect(ext, frame, full)
                if face is None:
                    raise ValueError(f"Face missing for {uid}")
                aligned = aligned_gray(canvas, face["landmarks_68"])
                if aligned.shape != (48, 48) or aligned.dtype != np.uint8:
                    raise ValueError(f"Invalid crop for {uid}")
                crops[i] = aligned.tobytes()
                fresh[i] = extract_feature_vector_from_result(face, "fused_blendshapes")
                angles = face["head_pose"]
                pose[i] = angles["yaw"], angles["pitch"], angles["roll"], face["visible_ratio"]
                visibility[i] = face["visibility_68"]
                if offset == 0 and (i // workers + 1) % 250 == 0:
                    print(f"Worker 1: {i // workers + 1} faces, {monotonic()-start:.1f} s", flush=True)
        finally:
            if ext is not None:
                ext.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker, range(workers)))
    diff = np.abs(fresh - old).max(axis=1)
    if not np.isfinite(diff).all() or not np.isfinite(pose).all():
        raise ValueError("Non-finite features or pose")
    df[COLS] = fresh
    df[["yaw", "pitch", "roll", "visible_ratio"]] = pose
    df[[f"vis_{i}" for i in range(68)]] = visibility
    df = df.assign(aligned=crops, direct_resize=direct, feature_max_delta=diff)
    print(df.groupby(["source", "split"]).size(), flush=True)
    print(f"Direct resize {direct.sum()}, refreshed rows with delta >1e-5: "
          f"{(diff > 1e-5).sum()}, max delta {diff.max():.6g}", flush=True)
    tmp = DEST.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    check = pd.read_parquet(tmp, columns=["uid", "aligned", "source", "split"])
    if not (check.uid.equals(df.uid) and check.aligned.str.len().eq(2304).all()
            and check.source.equals(df.source) and check.split.equals(df.split)):
        raise ValueError("Cache read-back validation failed")
    tmp.replace(DEST)
    print(f"{DEST.name}: {len(df)} rows, {monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(2, 3, 4), default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=1):
        prepare(args.workers)
