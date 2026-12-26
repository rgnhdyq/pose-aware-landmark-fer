"""Fetch V_Expression v1 from Mendeley Data, verify and cache scaled images locally.

Hoang-Anh Nguyen The, Ha Nguyen Dang, Chau Ma Thi, V_Expression (2025).
https://doi.org/10.17632/9gr9cn3bbn.1  CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
The local derived data are resized, re-encoded and transformed to landmark features.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time

import cv2
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CACHE = Path(os.getenv('LOCALAPPDATA', Path.home() / '.cache')) / 'SSPU-Expression' / 'v_expression_v1'
CATALOG = 'https://data.mendeley.com/public-api/datasets/9gr9cn3bbn/files?folder_id=root&version=1'
LABELS = ('neutral', 'smile', 'sad', 'fear', 'anger', 'surprise', 'disgust')
LOCAL = threading.local()


def catalog():
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / 'catalog.json'
    if not path.exists():
        resp = requests.get(CATALOG, headers={'Accept': 'application/vnd.mendeley-public-dataset.1+json'}, timeout=40)
        resp.raise_for_status()
        entries = resp.json()
        if not entries:
            raise ValueError('Empty V_Expression release')
        path.write_text(json.dumps(entries, indent=2), encoding='utf8')
    rows = []
    for item in json.loads(path.read_text(encoding='utf8')):
        file = item['filename']
        m = re.fullmatch(r'(V\d+)_S002_L2_E0([1-7])_C7\.JPG', file, re.I)
        if not m:
            raise ValueError(f'Unexpected filename {file}')
        rows.append((m[1], LABELS[int(m[2])-1], file, item['content_details']))
    if len({(r[0], r[1]) for r in rows}) != len(rows) or len({r[3]['sha256_hash'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image or label')
    ids = sorted({r[0] for r in rows})
    random.Random(2026).shuffle(ids)
    return sorted(rows, key=lambda r: (ids.index(r[0]), r[2]))


def fetch(row):
    _, _, name, meta = row
    out = CACHE / name
    if out.exists():
        return
    if not hasattr(LOCAL, 'client'):
        LOCAL.client = requests.Session()
    for n in range(4):
        try:
            r = LOCAL.client.get(meta['download_url'], timeout=(10, 40))
            if r.status_code == 429:
                time.sleep(int(r.headers.get('Retry-After', 15)))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != meta['sha256_hash']:
                raise ValueError('SHA-256 mismatch')
            im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
            if im is None:
                raise ValueError('Invalid JPEG')
            if max(im.shape[:2]) > 1000:
                scale = 1000 / max(im.shape[:2])
                im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError('Encoding failed')
            part = out.with_suffix('.part')
            part.write_bytes(buf.tobytes())
            part.replace(out)
            return
        except (ValueError, requests.RequestException) as exc:
            if n == 3:
                raise
            time.sleep(2 ** n)


def download(rows, workers):
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fetch, row): row[2] for row in rows}
        for i, job in enumerate(as_completed(jobs), start=1):
            try:
                job.result()
            except Exception as exc:
                print(jobs[job], str(exc)[:100], flush=True)
                failed.append(jobs[job])
            if i % 35 == 0 or i == len(rows):
                print(f'{i}/{len(rows)} completed, {len(failed)} failed', flush=True)
    if failed:
        raise RuntimeError(f'Incomplete download ({len(failed)} missing). Rerun to resume.')


def extract(rows, wait):
    import pandas as pd
    from training.extract_datasets import compute_dhash64
    from core.feature_extractor import create_feature_extractor, FEATURE_SCHEMA_VERSION
    from core.classifier import extract_feature_vector_from_result, get_feature_columns

    # Assign people, never files, before detection. Missing detections stay in the denominator.
    ids = list(dict.fromkeys(r[0] for r in rows))
    if len(ids) != 127 or len(rows) != 889:
        raise ValueError('Catalog changed. Check the release and create a new split before training.')
    group = {sub: ('fit' if i < 76 else 'validation' if i < 95 else 'test') for i, sub in enumerate(ids)}
    features = {'hrffa': 'landmarks_geo', 'mediapipe': 'fused_blendshapes'}
    exts = {'hrffa': create_feature_extractor('hrffa', static_mode=True, intra_op_threads=5),
            'mediapipe': create_feature_extractor('mediapipe', static_mode=True, max_faces=4)}
    tables = {b: [] for b in features}
    try:
        for i, (subject, label, filename, details) in enumerate(rows):
            path = CACHE / filename
            deadline = time.monotonic() + wait
            while not path.exists() and time.monotonic() < deadline:
                time.sleep(1.)
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f'Invalid cache file {path}')
            dhash = f'{compute_dhash64(frame):016x}'
            for b, ext in exts.items():
                faces, _ = ext.process_faces(frame)
                rec = dict(sample_id=i, filename=filename, subject_id=subject, label=label,
                           sha256=details['sha256_hash'], dhash=dhash, split=group[subject],
                           feature_schema=FEATURE_SCHEMA_VERSION, backend=b, detected=bool(faces))
                if faces:
                    def area(face):
                        x1, y1, x2, y2 = face['head_bbox']
                        return (x2 - x1) * (y2 - y1)
                    face = max(faces, key=area)
                    rec.update(face['head_pose'])
                    rec['visible_ratio'] = face['visible_ratio']
                    vec = extract_feature_vector_from_result(face, features[b])
                    rec.update(zip(get_feature_columns(features[b]), vec))
                tables[b].append(rec)
            if (i+1) % 70 == 0 or i+1 == len(rows):
                print('Extracted', i+1, 'of', len(rows), flush=True)
    finally:
        for ext in exts.values():
            ext.close()
    for b, records in tables.items():
        df = pd.DataFrame(records)
        path = DATA / f'vexpr_{b}_v5.parquet'
        tmp = path.with_suffix('.part.parquet')
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(b, df.groupby('split').detected.agg(['sum', 'size']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--wait', type=int, default=0, help='Seconds to wait for a file being downloaded')
    args = parser.parse_args()
    images = catalog()
    if not args.extract_only:
        download(images, args.workers)
    extract(images, args.wait)
