"""Prepare paired CK+ features for subject-wise training and evaluation.

Split by subject_id before selecting any variants. Only use compressed rows
for training. Both variants carry the source frame's sample_id and dHash.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from training.extract_datasets import _extract_worker, compute_dhash64
from core.feature_extractor import FEATURE_SCHEMA_VERSION

DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = {
    "happy": "smile", "surprise": "surprise", "sadness": "sad",
    "anger": "anger", "fear": "fear", "disgust": "disgust",
}


def source_frames():
    raw = pd.read_parquet(DATA / "ck_raw.parquet")
    rows = []
    for idx, row in raw.iterrows():
        if row.label == "contempt":
            continue
        encoded = row.image["bytes"]
        face = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        if face is None or face.shape[:2] != (48, 48):
            raise ValueError(f"Expected a 48x48 CK+ crop for {row.file}")

        # Pad back to square so the MediaPipe input resize preserves this ratio.
        scaled = cv2.resize(face, (48, 40), interpolation=cv2.INTER_AREA)
        padded = cv2.copyMakeBorder(scaled, 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=0)
        ok, png = cv2.imencode(".png", padded)
        if not ok:
            raise ValueError(f"Could not encode {row.file}")
        rows.append({
            "sample_id": int(idx), "subject_id": row.file.split("_")[0],
            "label": LABELS[row.label], "dhash": f"{compute_dhash64(face):016x}",
            "original": encoded, "compressed": png.tobytes(),
        })
    frames = pd.DataFrame(rows)
    if not frames.subject_id.str.fullmatch(r"S\d+").all() or not frames.sample_id.is_unique:
        raise ValueError("CK+ requires an unambiguous subject and sample ID per frame")
    return frames


def cached_originals(backend, frames):
    path = DATA / f"ck_{backend}_v2.parquet"
    if not path.exists():
        return pd.DataFrame()
    old = pd.read_parquet(path).sort_values("sample_id")
    old = old[old.backend.eq(backend) & old.feature_schema.eq(FEATURE_SCHEMA_VERSION)].copy()
    # v2 IDs may be relative to its filtered data. Adjacent frames from the same
    # sequence can share a hash, so pair equal hashes in original frame order.
    keys = ["label", "subject_id", "dhash"]
    src = frames[keys + ["sample_id"]].copy()
    for table in (src, old):
        table["occurrence"] = table.groupby(keys).cumcount()
    matched = old.drop(columns="sample_id").merge(
        src, on=keys + ["occurrence"], how="inner", validate="one_to_one"
    )
    return matched.drop(columns="occurrence").assign(variant="original")


def prepare(backend, frames):
    old = cached_originals(backend, frames)
    reused = set(old["sample_id"]) if len(old) else set()
    items = []
    for variant in ("original", "compressed"):
        for row in frames.itertuples(index=False):
            if variant == "original" and row.sample_id in reused:
                continue
            # Carry the variant through the extractor's split field temporarily.
            items.append((row.sample_id, getattr(row, variant), variant,
                          row.subject_id, row.label, int(row.dhash, 16)))
    print(f"{backend}: {len(old)} reused, {len(items)} to extract", flush=True)
    records, failed = _extract_worker(backend, items, intra_op_threads=2)
    if failed:
        raise RuntimeError(f"{backend}: extraction failed for {failed} frames")
    fresh = pd.DataFrame(records).rename(columns={"split": "variant"}).assign(split="all")
    result = pd.concat([fresh, old], ignore_index=True)
    result = result.sort_values(["variant", "sample_id"], ascending=[False, True])
    result = result.reset_index(drop=True)
    keys = ["sample_id", "subject_id", "label", "dhash"]
    for variant in ("original", "compressed"):
        actual = result.loc[result.variant.eq(variant), keys].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, frames[keys], check_dtype=False)
    if result.isna().any().any() or not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError(f"{backend}: invalid CK+ features")
    destination = DATA / f"ck_{backend}_v5.parquet"
    tmp = destination.with_suffix(".tmp.parquet")
    result.to_parquet(tmp, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp), result, check_dtype=False, check_exact=True)
    tmp.replace(destination)
    print(f"{destination}: {len(result)} rows, {result.subject_id.nunique()} subjects", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=2):
        sources = source_frames()
        for name in ("hrffa", "mediapipe"):
            prepare(name, sources)
