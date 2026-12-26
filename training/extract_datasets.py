"""
extract_datasets.py
任务 A 核心脚本：使用 HRFFA ONNX 与 MediaPipe 双后端批量提取公开数据集的
标准 iBUG-68 关键点、可见性、Roll 对齐归一化坐标、37 维几何特征与头部姿态角。

支持两大公开基准数据集：
1. RAF-DB (Real-world Affective Faces Database, 100x100 RGB 多姿态真实人脸):
   - 5 类目标表情：neutral (自然), smile (微笑), surprise (惊讶), frown (皱眉/愤怒), sad (难过)
   - 保留官方 train / test 划分，并采用 64-bit dHash 感知哈希去除跨集近似重复样本，避免数据泄漏。
2. CK+ (Extended Cohn-Kanade, 106 位真实受试者):
   - 5 类表情：surprise, smile, disgust, frown, sad
   - 保留真实 subject_id，供严格 GroupKFold 跨受试者评测与旧版 v1 基线对比。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from core.feature_extractor import (
    BLENDSHAPE_NAMES,
    FEATURE_SCHEMA_VERSION,
    GEO_FEATURE_NAMES,
    create_feature_extractor,
)

CURRENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = CURRENT_DIR / "data"

# RAF-DB 官方整数标签 -> 统一 4 类目标表情映射（符合指导书 4-5 类要求，去除易混淆的 frown）
RAF_LABEL_MAP = {
    7: "neutral",
    4: "smile",
    1: "surprise",
    5: "sad",
}

CK_LABEL_MAP = {
    "happy": "smile",
    "surprise": "surprise",
    "sadness": "sad",
    "disgust": "disgust",
}


def compute_dhash64(img_bgr: np.ndarray) -> int:
    """计算 64 位差值感知哈希 (dHash)，用于检测近似重复人脸图像以防训练/测试泄漏。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _extract_worker(
    backend: str,
    rows: List[Tuple[int, bytes, str, str, str, int]],
    intra_op_threads: int = 2,
) -> Tuple[List[Dict], int]:
    """线程独立加载提取器实例并处理分片样本。"""
    kwargs = {"intra_op_threads": intra_op_threads} if backend == "hrffa" else {}
    extractor = create_feature_extractor(backend=backend, static_mode=True, **kwargs)
    records: List[Dict] = []
    failed = 0
    try:
        for sample_idx, img_bytes, split_name, subject_id, label, dhash in rows:
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                failed += 1
                continue

            res = extractor.process_cropped_face(img)
            if not res["detected"]:
                failed += 1
                continue

            pose = res["head_pose"]
            rec: Dict = {
                "sample_id": int(sample_idx),
                "split": split_name,
                "subject_id": subject_id,
                "label": label,
                "dhash": f"{dhash:016x}",
                "backend": backend,
                "feature_schema": FEATURE_SCHEMA_VERSION,
                "yaw": float(pose["yaw"]),
                "pitch": float(pose["pitch"]),
                "roll": float(pose["roll"]),
                "visible_ratio": float(res["visible_ratio"]),
                "infer_ms": float(res["infer_ms"]),
            }
            norm_vec = res["norm_vector"]
            for i in range(136):
                rec[f"feat_{i}"] = float(norm_vec[i])

            geo_vec = res["geo_vector"]
            for name, val in zip(GEO_FEATURE_NAMES, geo_vec):
                rec[f"geo_{name}"] = float(val)

            vis_68 = res["visibility_68"]
            for i in range(68):
                rec[f"vis_{i}"] = int(vis_68[i])

            if backend == "mediapipe":
                bs_vec = res["blendshape_vector"]
                for name, val in zip(BLENDSHAPE_NAMES, bs_vec):
                    rec[f"bs_{name}"] = float(val)

            records.append(rec)
    finally:
        extractor.close()
    return records, failed


def _run_parallel_extraction(
    backend: str,
    items: List[Tuple[int, bytes, str, str, str, int]],
    workers: int,
    desc: str,
) -> Tuple[pd.DataFrame, Dict]:
    t0 = time.perf_counter()
    workers = max(1, min(workers, len(items)))
    chunks = [items[i::workers] for i in range(workers)]
    intra_threads = max(1, (os.cpu_count() or 4) // workers)

    all_records: List[Dict] = []
    total_failed = 0
    if workers == 1:
        recs, failed = _extract_worker(backend, items, intra_op_threads=intra_threads)
        all_records.extend(recs)
        total_failed += failed
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_extract_worker, backend, ch, intra_threads) for ch in chunks]
            for fut in tqdm(futures, desc=f"{desc} ({backend}, {workers}w)", leave=True):
                recs, failed = fut.result()
                all_records.extend(recs)
                total_failed += failed

    all_records.sort(key=lambda r: (r["split"], r["sample_id"]))
    df_out = pd.DataFrame(all_records)
    elapsed = time.perf_counter() - t0
    stats = {
        "backend": backend,
        "total_input": len(items),
        "detected": len(df_out),
        "failed": total_failed,
        "detection_rate": round(len(df_out) / max(1, len(items)), 4),
        "elapsed_sec": round(elapsed, 2),
        "mean_infer_ms": round(float(df_out["infer_ms"].mean()), 2) if len(df_out) else 0.0,
    }
    return df_out, stats


def extract_raf_db(backends: List[str], workers: int = 4) -> Dict:
    train_p = DATA_DIR / "raf_db_train.parquet"
    test_p = DATA_DIR / "raf_db_test.parquet"
    if not train_p.exists() or not test_p.exists():
        raise FileNotFoundError(f"未找到 RAF-DB parquet 文件: {train_p} / {test_p}")

    df_tr = pd.read_parquet(train_p)
    df_te = pd.read_parquet(test_p)
    df_tr = df_tr[df_tr["label"].isin(RAF_LABEL_MAP)].reset_index(drop=True)
    df_te = df_te[df_te["label"].isin(RAF_LABEL_MAP)].reset_index(drop=True)

    # 先计算 dHash，剔除 test 中与 train 完全相同的哈希（零跨集图像泄漏）
    train_hashes = set()
    items: List[Tuple[int, bytes, str, str, str, int]] = []
    train_dup_removed = 0
    for idx, row in df_tr.iterrows():
        raw = row["image"]["bytes"]
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dh = compute_dhash64(img)
        if dh in train_hashes:
            train_dup_removed += 1
            continue
        train_hashes.add(dh)
        lbl = RAF_LABEL_MAP[int(row["label"])]
        items.append((int(idx), raw, "train", f"raf_tr_{dh:016x}", lbl, dh))

    test_leak_removed = 0
    test_hashes = set()
    for idx, row in df_te.iterrows():
        raw = row["image"]["bytes"]
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dh = compute_dhash64(img)
        if dh in train_hashes or dh in test_hashes:
            test_leak_removed += 1
            continue
        test_hashes.add(dh)
        lbl = RAF_LABEL_MAP[int(row["label"])]
        items.append((int(idx), raw, "test", f"raf_te_{dh:016x}", lbl, dh))

    print(
        f"[RAF-DB] 4类过滤后有效样本: {len(items)} "
        f"(训练集内部去重 {train_dup_removed}，测试集跨集防泄漏去重 {test_leak_removed})"
    )

    summary = {
        "dataset": "RAF-DB (4-class with neutral)",
        "train_dup_removed": train_dup_removed,
        "test_leak_removed": test_leak_removed,
        "backends": {},
    }
    for b in backends:
        w_cnt = workers if b == "hrffa" else min(2, workers)
        df_out, stats = _run_parallel_extraction(b, items, workers=w_cnt, desc="RAF-DB")
        out_path = DATA_DIR / f"raf_{b}_v2.parquet"
        df_out.to_parquet(out_path, index=False)
        stats["output_file"] = out_path.name
        stats["split_counts"] = df_out["split"].value_counts().to_dict() if len(df_out) else {}
        stats["label_counts"] = df_out["label"].value_counts().to_dict() if len(df_out) else {}
        summary["backends"][b] = stats
        print(
            f"  -> [{b}] 检出 {stats['detected']}/{stats['total_input']} "
            f"({stats['detection_rate']*100:.2f}%), 耗时 {stats['elapsed_sec']}s, 保存至 {out_path.name}"
        )
    return summary


def extract_ck_plus(backends: List[str], workers: int = 4) -> Dict:
    ck_p = DATA_DIR / "ck_raw.parquet"
    if not ck_p.exists():
        raise FileNotFoundError(f"未找到 CK+ parquet 文件: {ck_p}")

    df = pd.read_parquet(ck_p)
    df = df[df["label"].isin(CK_LABEL_MAP)].reset_index(drop=True)

    items: List[Tuple[int, bytes, str, str, str, int]] = []
    for idx, row in df.iterrows():
        raw = row["image"]["bytes"]
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dh = compute_dhash64(img)
        fname = str(row["file"])
        subj = fname.split("_")[0] if "_" in fname else f"S{idx}"
        lbl = CK_LABEL_MAP[str(row["label"])]
        items.append((int(idx), raw, "all", subj, lbl, dh))

    print(f"[CK+] 4类样本数: {len(items)}, 受试者数: {len({x[3] for x in items})}")

    summary = {"dataset": "CK+ (4-class; subject count in backend stats)", "backends": {}}
    for b in backends:
        w_cnt = workers if b == "hrffa" else min(2, workers)
        df_out, stats = _run_parallel_extraction(b, items, workers=w_cnt, desc="CK+")
        out_path = DATA_DIR / f"ck_{b}_v2.parquet"
        df_out.to_parquet(out_path, index=False)
        # 同时保存一份轻量 CSV 兼容 collect_and_train.py 检查与报告核查
        csv_path = DATA_DIR / f"ck_{b}_v2.csv"
        df_out.to_csv(csv_path, index=False)
        stats["output_file"] = out_path.name
        stats["subjects"] = int(df_out["subject_id"].nunique()) if len(df_out) else 0
        stats["label_counts"] = df_out["label"].value_counts().to_dict() if len(df_out) else {}
        summary["backends"][b] = stats
        print(
            f"  -> [{b}] 检出 {stats['detected']}/{stats['total_input']} "
            f"({stats['detection_rate']*100:.2f}%), 耗时 {stats['elapsed_sec']}s, 保存至 {out_path.name}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="批量提取 RAF-DB 与 CK+ 双后端 68 关键点特征")
    parser.add_argument("--dataset", choices=["all", "raf", "ck"], default="all")
    parser.add_argument("--backend", choices=["all", "hrffa", "mediapipe"], default="all")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    args = parser.parse_args()

    backends = ["hrffa", "mediapipe"] if args.backend == "all" else [args.backend]
    report = {"schema": FEATURE_SCHEMA_VERSION, "results": {}}

    if args.dataset in ("all", "ck"):
        report["results"]["ck_plus"] = extract_ck_plus(backends=backends, workers=args.workers)
    if args.dataset in ("all", "raf"):
        report["results"]["raf_db"] = extract_raf_db(backends=backends, workers=args.workers)

    summary_path = DATA_DIR / "extraction_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 提取汇总已保存至: {summary_path}")


if __name__ == "__main__":
    main()
