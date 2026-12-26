"""按后端、模型、引擎、类别集与融合模式汇总手工标记。只读 JSONL。"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from core.action_labels import FIVE_NAMES_ZH


# diagnose_v5 and diagnose_v7 use this exact order to index seven-class scores.
LABELS = {
    "neutral": "自然", "smile": "微笑", "surprise": "惊讶", "sad": "难过",
    "anger": "愤怒", "disgust": "厌恶", "fear": "害怕",
}
LABEL_SETS = {4: dict(list(LABELS.items())[:4]), 5: FIVE_NAMES_ZH, 7: LABELS}
OLD_FIVE = {**dict(list(FIVE_NAMES_ZH.items())[:4]), "lip_down": "撇嘴"}
OTHER_RESULTS = {"Unknown": "不确定", "No Face": "未检测到人脸"}
FUSION_MODES = {"fusion": "融合", "landmarks": "关键点", "cnn": "CNN", "baseline": "原版融合",
                "motion": "动作＋坐标"}
STAGES = (("raw_label", "原始"), ("smooth_label", "防抖"))
METRICS = (("ear", "眼睛开合 EAR"), ("mar_inner", "内唇开合"), ("smile_curvature", "嘴角曲率"))


def newest_file() -> Path:
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SSPU-Expression" / "annotations"
    latest = max((p for p in folder.glob("marks_*.jsonl") if p.is_file()),
                 key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
    if latest is None:
        raise FileNotFoundError(f"在 {folder} 中未找到 marks_*.jsonl，请先标记一帧或指定文件。")
    return latest


def _labels_for_row(row):
    # Old manually exported rows can lack a complete probability vector.
    raw = row.get("raw_probs")
    if isinstance(raw, dict):
        for labels in [*LABEL_SETS.values(), OLD_FIVE]:
            if raw.keys() == labels.keys():
                return labels
    if any(row.get(k) == "lip_down" for k in ("label", "raw_label", "smooth_label")):
        return OLD_FIVE
    if row.get("fusion_mode") or any(row.get(k) in ("frown", "pout")
                                     for k in ("label", "raw_label", "smooth_label")):
        return FIVE_NAMES_ZH
    return LABELS


def read_marks(path: Path, *, split_variants=False):
    """Preserve the three-part keys used by the v5/v7 replay scripts."""
    groups = defaultdict(list)
    skipped = 0
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            # The stable label may be held even when another class leads in the scores.
            if not isinstance(row, dict):
                skipped += 1
                continue
            labels = _labels_for_row(row)
            mode = row.get("fusion_mode") or ""
            valid_manual = LABELS if len(labels) == 4 else labels
            if (not isinstance(row.get("label"), str) or row["label"] not in valid_manual
                    or any(not isinstance(row.get(k), str) or
                           (row[k] not in labels and row[k] not in OTHER_RESULTS) for k, _ in STAGES)
                    or not isinstance(mode, str) or (mode and mode not in FUSION_MODES)):
                skipped += 1
                continue
            key = tuple(row.get(k) if isinstance(row.get(k), str) and row[k] else "未记录"
                        for k in ("backend", "model_tag", "engine"))
            if split_variants:
                if labels is OLD_FIVE:
                    key = (key[0], key[1]+"（旧版撇嘴）", key[2])
                key += (len(labels), mode)
            groups[key].append(row)
    return groups, skipped


def _metric_summary(rows):
    values = []
    for key, name in METRICS:
        nums = []
        for row in rows:
            geo = row.get("geo_metrics")
            x = geo.get(key) if isinstance(geo, dict) else None
            if type(x) in (int, float) and math.isfinite(x):
                nums.append(x)
        if nums:
            values.append(f"{name} {median(nums):.3f}（{len(nums)} 条）")
    return "，".join(values)


def _neutral_comparison(rows):
    neutral = [r for r in rows if r["label"] == "neutral"]
    for key, stage in STAGES:
        errors = [r for r in neutral if r[key] == "sad"]
        if not errors:
            continue
        correct = [r for r in neutral if r[key] == "neutral"]
        yield f"  {stage}将自然误报为难过 {len(errors)} 条，以下为眼口指标中位数"
        yield "    误报组  " + (_metric_summary(errors) or "无有效眼口指标")
        yield "    自然命中组  " + (_metric_summary(correct) or "无有效对照数据")


def summarize(path: Path) -> str:
    groups, skipped = read_marks(path, split_variants=True)
    lines = [f"{path.name}  |  仅统计用户主动标记的样本，命中数不能代表模型准确率。"]
    if skipped:
        lines.append(f"跳过 {skipped} 条格式错误或标签无效的记录。")
    if not groups:
        lines.append("没有有效标记。")
    for (backend, model, engine, count, mode), rows in sorted(groups.items()):
        labels = _labels_for_row(rows[0])
        predictions = {**labels, **OTHER_RESULTS}
        variant = f"  |  {FUSION_MODES[mode]} ({mode})" if mode else ""
        lines.extend(["", f"{backend}  |  {model}  |  引擎 {engine}  |  {count} 类{variant}  |  共 {len(rows)} 条",
                      "人工标记  样本量  原始命中  防抖命中  主要混淆（各列前两项）"])
        for label, name in (LABELS if count == 4 else labels).items():
            samples = [r for r in rows if r["label"] == label]
            if not samples:
                continue
            hits, misses = [], []
            for key, stage in STAGES:
                counts = Counter(r[key] for r in samples)
                hits.append(counts.pop(label, 0))
                if counts:
                    wrong = "、".join(f"{predictions[k]} {n}" for k, n in counts.most_common(2))
                    misses.append(f"{stage}→{wrong}")
            lines.append(f"{name}      {len(samples):4d}      {hits[0]:4d}      {hits[1]:4d}  "
                         + ("，".join(misses) or "无"))
        if "sad" in labels:
            lines.extend(_neutral_comparison(rows))
        if count == 5 and mode == "fusion":
            def valid(scores):
                return (isinstance(scores, dict) and scores.keys() == labels.keys()
                        and all(type(v) in (float, int) and math.isfinite(v) for v in scores.values()))

            paired = [r for r in rows if isinstance(r.get("branch_probs"), dict)
                      and all(valid(r["branch_probs"].get(m)) for m in ("cnn", "landmarks"))]
            if paired:
                comparisons = [f"融合 {sum(r['raw_label'] == r['label'] for r in paired)}"]
                if all(valid(r.get("baseline_probs")) for r in paired):
                    hits = sum(max(r["baseline_probs"], key=r["baseline_probs"].get) == r["label"]
                               for r in paired)
                    comparisons.insert(0, f"原版融合 {hits}")
                if all(valid(r.get("motion_probs")) for r in paired):
                    hits = sum(max(r["motion_probs"], key=r["motion_probs"].get) == r["label"]
                               for r in paired)
                    comparisons.append(f"动作＋坐标 {hits}")
                for branch in ("cnn", "landmarks"):
                    hits = 0
                    for row in paired:
                        scores = row["branch_probs"][branch]
                        hits += max(scores, key=scores.get) == row["label"]
                    comparisons.append(f"{FUSION_MODES[branch]} {hits}")
                lines.append(f"  同一批画面的原始命中数（共 {len(paired)} 条）  " + "，".join(comparisons))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", help="标记文件路径，默认汇总最新的 marks_*.jsonl")
    args = parser.parse_args(argv)
    try:
        print(summarize(args.file or newest_file()))
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
