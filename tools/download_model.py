"""Download official pretrained models for both MediaPipe and HRFFA ONNX backends."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

MODEL_SPECS = {
    "mediapipe": [
        {
            "name": "face_landmarker.task",
            "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            "min_bytes": 3_000_000,
        }
    ],
    "hrffa": [
        {
            "name": "deimv2_hgnetv2_n_wholebody49_boxes_only_webgpu.onnx",
            "url": "https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment/releases/download/weights/deimv2_hgnetv2_n_wholebody49_boxes_only_webgpu.onnx",
            "sha256": None,
            "min_bytes": 10_000_000,
        },
        {
            "name": "hrffa_vitt_ibug68_1x3x256x256.onnx",
            "url": "https://github.com/PINTO0309/High-Angle_Robust_Fast_FaceAlignment/releases/download/weights/hrffa_vitt_ibug68_1x3x256x256.onnx",
            "sha256": None,
            "min_bytes": 30_000_000,
        },
    ],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(spec: dict, force: bool = False) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / spec["name"]
    expected_sha = spec.get("sha256")
    min_bytes = spec.get("min_bytes", 1024)

    if not force and target.exists() and target.stat().st_size >= min_bytes:
        if expected_sha is None or _sha256_file(target) == expected_sha:
            print(f"[OK] Already installed: {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
            return target

    print(f"[Download] {spec['name']} ...")
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "Mozilla/5.0"})
    tmp = target.with_suffix(target.suffix + ".download")
    with urllib.request.urlopen(req, timeout=180) as response, tmp.open("wb") as out:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)

    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file too small: {spec['name']}")
    if expected_sha is not None and _sha256_file(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {spec['name']}")

    tmp.replace(target)
    print(f"[Installed] {target.name} ({target.stat().st_size / 1e6:.2f} MB)")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained MediaPipe / HRFFA ONNX models")
    parser.add_argument("--backend", choices=["all", "mediapipe", "hrffa"], default="all")
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists")
    args = parser.parse_args()

    groups = ["mediapipe", "hrffa"] if args.backend == "all" else [args.backend]
    for group in groups:
        for spec in MODEL_SPECS[group]:
            download_one(spec, force=args.force)


if __name__ == "__main__":
    main()
