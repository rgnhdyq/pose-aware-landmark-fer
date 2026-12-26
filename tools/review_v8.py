"""在本机盲审 v8 面部动作。默认只审训练候选，跳过的图片下次仍会出现。"""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path

from core.action_labels import FIVE_CLASSES, FIVE_NAMES_ZH

DATA = Path(__file__).resolve().parents[1] / "data"
REVIEWS = DATA / "v8_pout_review.csv"
CHOICES = {str(i): name for i, name in enumerate(FIVE_CLASSES, 1)}
CHOICES["0"] = "exclude"
NAMES = {**FIVE_NAMES_ZH, "exclude": "排除"}


def load_queue(split="fit", include_all=False):
    import pandas as pd
    from training.v8_labels import screened

    filters = None if split == "all" else [("split", "=", split)]
    df = pd.read_parquet(DATA / "v8_faces.parquet", filters=filters)
    if df.uid.isna().any() or not df.uid.is_unique:
        raise ValueError("图片编号缺失或重复")
    if df.empty:
        return []
    suggestion = screened(df)
    # Mix the two priority actions. Neither the proposal nor the original
    # expression, source or subject identifier is passed to the preview.
    priority = suggestion.isin(["frown", "pout"])
    selected = suggestion.isin(FIVE_CLASSES)
    queue = df[["uid", "aligned"]].assign(rank=(~priority).astype(int) + (~selected).astype(int))
    if not include_all:
        queue = queue.loc[selected]
    queue = queue.sample(frac=1, random_state=8).sort_values("rank", kind="stable")
    return list(queue[["uid", "aligned"]].itertuples(index=False, name=None))


def read_reviews(path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["uid", "action"]:
            raise ValueError("人工核验文件的列名应为 uid,action，已停止写入")
        reviews = {}
        for row in rows:
            uid = row["uid"]
            if not uid or row["action"] not in NAMES or None in row:
                raise ValueError(f"人工核验文件第 {rows.line_num} 行异常，已停止写入")
            # v8_labels.assigned also uses the last explicit review for a UID.
            reviews[uid] = row["action"]
    return reviews


def record(path, uid, action, *, previous=None):
    """Append each decision, retaining prior reviews even on explicit correction."""
    if not uid or action not in NAMES:
        raise ValueError("无效的图片编号或类别")
    reviews = read_reviews(path)
    if reviews.get(uid) != previous:
        raise ValueError("这张图片的人工标记已更新，请重新打开核验工具")
    with path.open("a+b") as stream:
        text = io.StringIO(newline="")
        writer = csv.writer(text)
        if stream.tell() == 0:
            writer.writerow(["uid", "action"])
        else:
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) not in (b"\n", b"\r"):
                text.write("\n")
        writer.writerow([uid, action])
        stream.write(text.getvalue().encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def next_pending(queue, reviews, start=0):
    return next((i for i in range(start, len(queue)) if queue[i][0] not in reviews), len(queue))


def review(queue, path):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import Image, ImageTk

    reviews = read_reviews(path)
    index = next_pending(queue, reviews)
    history = []
    root = tk.Tk()
    root.title("v8 面部动作盲审")
    body = ttk.Frame(root, padding=14)
    body.pack()
    ttk.Label(body, text="图像含个人信息，请仅在本机核验，勿公开或转发。", foreground="#973511").pack()
    status = ttk.Label(body)
    status.pack(pady=8)
    preview = ttk.Label(body, anchor="center")
    preview.pack()
    zoom = tk.IntVar(value=6)

    def show():
        count = sum(uid in reviews for uid, _ in queue)
        status.configure(text=f"本组已核验 {count} / {len(queue)} 张")
        if index == len(queue):
            preview.configure(image="", text="本轮结束，可返回修改或重新查看跳过的图片。")
            preview.image = None
            return
        uid, pixels = queue[index]
        if uid in reviews:
            status.configure(text=f"已保存 · {NAMES[reviews[uid]]}，选择其他类别可改标")
        scale = 48 * zoom.get()
        img = Image.frombytes("L", (48, 48), pixels)
        preview.image = ImageTk.PhotoImage(img.resize((scale, scale), Image.Resampling.BICUBIC))
        preview.configure(image=preview.image, text="")

    def advance(action=None):
        nonlocal index
        if index == len(queue):
            return
        uid = queue[index][0]
        old = reviews.get(uid)
        if action is not None and action != old:
            if old and not messagebox.askyesno("确认改标", f"将“{NAMES[old]}”改为“{NAMES[action]}”？"):
                return
            try:
                record(path, uid, action, previous=old)
            except (OSError, ValueError, csv.Error) as exc:
                messagebox.showerror("标记未保存", str(exc))
                return
            reviews[uid] = action
        history.append(index)
        index = next_pending(queue, reviews, index + 1)
        show()

    def previous():
        nonlocal index
        index = history.pop() if history else max(0, index - 1)
        show()

    def resume():
        nonlocal index
        index = next_pending(queue, reviews)
        show()

    controls = ttk.Frame(body)
    controls.pack(pady=10)
    for key, action in CHOICES.items():
        ttk.Button(controls, text=f"{key}  {NAMES[action]}", width=10,
                   command=lambda a=action: advance(a)).pack(side="left", padx=2)
    ttk.Label(body, text="皱眉看眉间收紧，嘟嘴看双唇收拢前突或下唇前顶。只看见嘴角向下不算嘟嘴。看不清或动作混杂可排除。").pack()
    nav = ttk.Frame(body)
    nav.pack(pady=8)
    ttk.Button(nav, text="← 上一个", command=previous).pack(side="left")
    ttk.Button(nav, text="→ 跳过", command=advance).pack(side="left")
    ttk.Button(nav, text="重看未标", command=resume).pack(side="left")
    ttk.Label(nav, text="   放大").pack(side="left")
    tk.Scale(nav, variable=zoom, from_=3, to=10, orient="horizontal",
             command=lambda _: show()).pack(side="left")
    root.bind("<Left>", lambda _: previous())
    root.bind("<Right>", lambda _: advance())
    root.bind("<KeyPress>", lambda event: advance(CHOICES[event.char]) if event.char in CHOICES else None)
    show()
    root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("fit", "validation", "test", "all"), default="fit",
                        help="默认 fit，指定 all 可审查全部分区")
    parser.add_argument("--all", action="store_true", help="也显示未入选候选集的图片")
    args = parser.parse_args(argv)
    try:
        queue = load_queue(args.split, args.all)
        if not queue:
            print("本组没有可核验的图片。")
            return
        review(queue, REVIEWS)
    except (ImportError, OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
