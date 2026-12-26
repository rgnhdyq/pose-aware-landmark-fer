"""Train a five-action prototype. Labels derived by screening must be reported as weak."""
import argparse
import copy
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch.nn.functional import cross_entropy

from core.classifier import IBUG68_MIRROR_PERM, get_feature_columns
from core.fusion_v8 import ActionNet, FIVE_CLASSES, MODEL_PATH, MODEL_TYPE, MODES
from training.v8_labels import CACHE, ROOT, assigned, pout_signals

REPORT = ROOT / "outputs/deploy_v8_fusion_pout.json"
IDS = np.arange(len(FIVE_CLASSES))
MIRROR = torch.from_numpy(IBUG68_MIRROR_PERM).long()


def tensors(df):
    image = np.frombuffer(b"".join(df.aligned), dtype=np.uint8).copy().reshape(len(df), 1, 48, 48)
    coords = df[get_feature_columns("landmarks")].to_numpy(np.float32, copy=True)
    # Diagnostic rows outside the screened set can have no assigned action.
    y = pd.Index(FIVE_CLASSES).get_indexer(df.action).astype(np.int64, copy=True)
    if not np.isfinite(coords).all():
        raise ValueError("Invalid coordinates in cache")
    return torch.from_numpy(image), torch.from_numpy(coords), torch.from_numpy(y)


def mirror(im, coords):
    pts = coords.reshape(-1, 68, 2)[:, MIRROR].clone()
    pts[:, :, 0] *= -1
    return im.flip(3), pts.flatten(1)


def augment(im, pts):
    im = im.float()
    mask = torch.rand(len(im)) < .5
    im[mask], pts[mask] = mirror(im[mask], pts[mask])
    if torch.rand(()) < .30:
        im = torch.nn.functional.avg_pool2d(im, 3, 1, 1, count_include_pad=False)
    if torch.rand(()) < .50:
        im = (im + torch.randn_like(im) * (torch.rand(len(im), 1, 1, 1) * 6)).clamp(0, 255)
    return im, pts + .003 * torch.randn_like(pts)


@torch.inference_mode()
def predict(model, dataset):
    model.eval()
    x, p, _ = dataset
    batches = [model(x[i:i+192], p[i:i+192]) for i in range(0, len(x), 192)]
    return {m: torch.cat([b[m] for b in batches]).argmax(1).numpy() for m in MODES}


def evaluate(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    mat = confusion_matrix(y, pred, labels=IDS)
    return dict(n=len(y), accuracy=float((pred == y).mean()),
                macro_f1=float(f1_score(y, pred, labels=IDS, average="macro", zero_division=0)),
                recall={c: float(row[i]/row.sum()) if row.sum() else None
                        for i, (c, row) in enumerate(zip(FIVE_CLASSES, mat))},
                confusion=mat.tolist())


def count(df, key="action"):
    return {str(k): int(v) for k, v in df[key].value_counts().items()}


def fit_network(train, val, epochs, hard_neutral):
    images, coords, labels = train
    model = ActionNet().to(memory_format=torch.channels_last)
    model.center.copy_(coords.mean(dim=0))
    model.scale.copy_(coords.std(dim=0).clamp_min(.012))
    weights = labels.bincount(minlength=len(IDS)).float().pow(-.65)
    weights /= weights.mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    best, history = -1., []
    for epoch in range(1, epochs+1):
        start = perf_counter()
        model.train()
        # Show an extra augmented view of public neutral examples whose
        # lip shape alone could suggest a pout. No personal samples are read.
        all_indices = torch.cat((torch.arange(len(labels)), hard_neutral))
        order = all_indices[torch.randperm(len(all_indices))]
        for idx in order.split(128):
            if len(idx) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(*augment(images[idx], coords[idx]))
            loss = sum((1 if k == "fusion" else .45) *
                       cross_entropy(v, labels[idx], weight=weights, label_smoothing=.015)
                       for k, v in logits.items())
            loss.backward()
            optimizer.step()
        scheduler.step()
        scores = {k: evaluate(val[-1], v)["macro_f1"] for k, v in predict(model, val).items()}
        history.append(scores)
        if scores["fusion"] > best:
            best, best_epoch = scores["fusion"], epoch
            saved = copy.deepcopy(model.state_dict())
        print(f"epoch {epoch}  {perf_counter()-start:.1f}s  valid macro F1",
              {k: round(v, 4) for k, v in scores.items()}, flush=True)
    model.load_state_dict(saved)
    return model.eval(), best_epoch, history


def baselines(train, test, seed):
    scaler = StandardScaler()
    x, y = scaler.fit_transform(train[1].numpy()), train[2].numpy()
    xt = scaler.transform(test[1].numpy())
    models = {"svm_rbf": SVC(C=3, class_weight="balanced"),
              "mlp": MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=100,
                                   random_state=seed, alpha=.005, early_stopping=True)}
    with threadpool_limits(limits=1, user_api="blas"):
        return {name: model.fit(x, y).predict(xt) for name, model in models.items()}


def train(epochs=18, threads=6, seed=813):
    if epochs < 1 or threads < 1:
        raise ValueError("epochs and threads must be positive")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    df = assigned(pd.read_parquet(CACHE))
    if (not df.uid.is_unique or df.groupby("dhash").split.nunique().max() != 1
            or df.groupby(["source", "subject_id"]).split.nunique().max() != 1):
        raise ValueError("Cross-split overlap or duplicate UID")
    sets = {s: df[(df.split == s) & df.action.ne("")] for s in ("fit", "validation", "test")}
    for s, subset in sets.items():
        print(s, len(subset), count(subset), flush=True)
        if set(subset.action) != set(FIVE_CLASSES):
            raise ValueError(f"{s} is missing a class")
    fit, val, test = [tensors(sets[s]) for s in ("fit", "validation", "test")]
    pucker, lower = pout_signals(sets["fit"])
    hard_neutral = torch.from_numpy(np.flatnonzero(
        (sets["fit"].action.eq("neutral") & (pucker | lower)).to_numpy()))
    model, epoch, history = fit_network(fit, val, epochs, hard_neutral)
    test_predictions = predict(model, test)
    test_predictions.update(baselines(fit, test, seed))
    details = {k: evaluate(test[-1], pred) for k, pred in test_predictions.items()}
    raw_neutral = df.loc[(df.split == "test") & (df.label == "neutral")]
    neutral = predict(model, tensors(raw_neutral))
    report = {
        "type": MODEL_TYPE, "classes": FIVE_CLASSES, "seed": seed,
        "extra_neutral_views_per_epoch": len(hard_neutral),
        "selection": "highest fusion macro F1 on validation; calibration split unused",
        "limitations": ["Screened labels are proxies. Test scores are not independent manual action accuracy.",
                        "RAF uses image hashes, not verified person identities. CK+ has correlated frames.",
                        "All-original-neutral diagnostics include photos outside the screening criteria."],
        "splits": {s: dict(used=len(rows), counts=count(rows), source=count(rows, "source"),
                           provenance=count(rows, "provenance"),
                           excluded=int((df.split == s).sum()-len(rows))) for s, rows in sets.items()},
        "best_epoch": epoch, "validation_macro_f1": history, "test": details,
        "all_original_neutral": {mode: dict(zip(FIVE_CLASSES, np.bincount(pred, minlength=5).tolist()))
                                 for mode, pred in neutral.items()},
        "test_by_pose": {}, "test_by_source": {}, "reviewed_test_only": {}, "pout_candidates": {}
    }
    for split, rows in sets.items():
        counts = {}
        pucker, _ = pout_signals(rows)
        for name, signal in (("pucker", pucker), ("lower_lip_proxy", ~pucker)):
            mask = (signal & rows.action.eq("pout") & rows.provenance.eq("screened")).to_numpy()
            counts[name] = {"count": int(mask.sum())}
            if split == "test":
                counts[name]["fusion_hits"] = int((test_predictions["fusion"][mask]
                                                   == FIVE_CLASSES.index("pout")).sum())
        report["pout_candidates"][split] = counts
    for field, groups in {
        "test_by_pose": {"frontal": np.maximum(sets["test"].yaw.abs(), sets["test"].pitch.abs()) <= 15,
                         "other": np.maximum(sets["test"].yaw.abs(), sets["test"].pitch.abs()) > 15},
        "test_by_source": {src: sets["test"].source.eq(src) for src in sets["test"].source.unique()},
        "reviewed_test_only": {"reviewed": sets["test"].provenance.eq("reviewed")}
    }.items():
        for k, mask in groups.items():
            ix = mask.to_numpy()
            if ix.any():
                report[field][k] = evaluate(test[-1].numpy()[ix], test_predictions["fusion"][ix])
    for name, result in details.items():
        print(name, "accuracy", round(result["accuracy"], 4), "macro F1", round(result["macro_f1"], 4),
              "recall", {k:round(v, 3) for k,v in result["recall"].items()})
    print("original neutral", report["all_original_neutral"])
    for dest in (MODEL_PATH, REPORT):
        dest.parent.mkdir(exist_ok=True, parents=True)
    temp = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save({"type": MODEL_TYPE, "classes": FIVE_CLASSES, "weights": model.state_dict(),
                "epoch": epoch, "seed": seed}, temp)
    temp.replace(MODEL_PATH)
    REPORT.with_suffix(".json.tmp").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    REPORT.with_suffix(".json.tmp").replace(REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=813)
    train(**vars(parser.parse_args()))
