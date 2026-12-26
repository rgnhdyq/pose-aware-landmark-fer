"""Train v5 on RAF-DB, CK+ and V_Expression, with no user examples or personal baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from core.classifier import (SEVEN_EXPRESSION_CLASSES as LABELS, augment_mirror_training_data,
                        compute_metrics_summary, get_feature_columns)
from training.expression_ensemble import ExpressionEnsemble
from core.feature_extractor import FEATURE_SCHEMA_VERSION
from training.train_deploy_models import _apply_balanced_aspect_aug, _apply_blink_pitch_neg_aug
from training.train_seven_classes import make_mapping

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, OUT = [ROOT / folder for folder in ('data', 'models', 'outputs')]
V4 = {'hrffa': 'deploy_v4_hrffa_seven_svm.pkl', 'mediapipe': 'deploy_v4_mp_seven_hgb.pkl'}
V5 = {b: f'deploy_v5_{b}_seven.pkl' for b in V4}


def split_ck(ck):
    original = ck[ck.variant.eq('original')]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    groups = {}
    for i, (_, idx) in enumerate(folds.split(original, original.label, original.subject_id)):
        part = 'test' if i == 0 else 'validation' if i == 1 else 'fit'
        groups.update(dict.fromkeys(original.iloc[idx].subject_id, part))
    ck = ck.assign(split=ck.subject_id.map(groups))
    return ck[ck.split.eq('fit') | ck.variant.eq('original')].copy()


def load_sets(backend):
    def read(source):
        frame = pd.read_parquet(DATA / f'{source}_{backend}_v5.parquet')
        if set(frame.feature_schema) != {FEATURE_SCHEMA_VERSION} or set(frame.backend) != {backend}:
            raise ValueError(f'{source}: incompatible feature table')
        return frame
    raf = pd.read_parquet(DATA / f'raf_{backend}_v4.parquet')
    mapping = make_mapping()
    raf['split'] = np.where(raf.split.eq('test'), 'test', raf.dhash.map(mapping))
    raf = raf[raf.split.notna()].copy()
    ck = split_ck(read('ck'))
    vex = read('vexpr')
    if not vex.sha256.is_unique or vex.duplicated(['subject_id', 'label']).any():
        raise ValueError('Duplicate V_Expression image')
    for frame in (ck, vex):
        if frame.groupby('subject_id').split.nunique().max() != 1:
            raise ValueError('Subject leakage')
    hashes = pd.concat([x[['dhash', 'split']] for x in (raf, ck, vex)])
    if hashes.groupby('dhash').split.nunique().max() > 1:
        raise ValueError('Image hash shared by distinct partitions')
    return {'raf': raf, 'ck': ck, 'vexpr': vex}


def batches(sets, split):
    return {k: d[d.split.eq(split)].copy() for k, d in sets.items()}


def training_data(sets, backend, feature_set, *, posed=False):
    fit = batches(sets, 'fit')
    raf, ck, vex = [fit[k] for k in ('raf', 'ck', 'vexpr')]
    vex = vex[vex.detected]
    aspect = _apply_balanced_aspect_aug(raf, frac=.20, y_min=.88, y_max=1.20)
    blink = _apply_blink_pitch_neg_aug(raf[raf.label.eq('neutral')], backend, frac=.14)
    parts = [raf, aspect, blink, ck, vex]
    # Each CK+ subject/action is one burst. Its original and compressed frames
    # share a total weight, so extra near-duplicate frames do not increase it.
    burst = ck.groupby(['subject_id', 'label']).label.transform('size').to_numpy()
    burst_weight, still_weight = (12., 8.) if posed else (3., 4.)
    weight = np.concatenate([np.ones(len(raf)), np.full(len(aspect), .7),
                             np.full(len(blink), .8), burst_weight / burst, np.full(len(vex), still_weight)])
    cols = get_feature_columns(feature_set)
    frame = pd.concat([d[cols + ['label']] for d in parts], ignore_index=True)
    x, y = augment_mirror_training_data(frame[cols].to_numpy(np.float32),
                                       frame.label.to_numpy(str), feature_set)
    weight = np.tile(weight, 2)
    counts = pd.Series(weight).groupby(y).sum()
    weight *= (counts.mean() / counts[y].to_numpy()) ** (.45 if posed else .62)
    return x, y, weight / weight.mean()


def fit_neural(x, y, weights, *, posed):
    models = []
    # Fixed epoch budgets. No internal random holdout that could split augmented pairs.
    seeds = (7, 23, 47) if posed else (17, 43)
    for seed in seeds:
        net = MLPClassifier(hidden_layer_sizes=(192, 96) if posed else (160, 64),
                            batch_size=256, max_iter=46 if posed else 32,
                            alpha=.4 if posed else .6, learning_rate_init=.0015 if posed else .002, random_state=seed,
                            early_stopping=False, n_iter_no_change=50)
        # Clip outliers for the posed branch, especially rarely active blendshapes.
        clip = FunctionTransformer(np.clip, kw_args={'a_min': -4., 'a_max': 4.})
        pipe = make_pipeline(StandardScaler(), clip, net) if posed else make_pipeline(StandardScaler(), net)
        with threadpool_limits(limits=1, user_api='blas'), warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            pipe.fit(x, y, mlpclassifier__sample_weight=weights)
        models.append(pipe)
        print('MLP fitted', seed, flush=True)
    return ExpressionEnsemble(models, [1/len(models)]*len(models), LABELS)


def predict(model, frame, cols):
    """Keep failed face detections as all-zero rows, counted as misses at evaluation."""
    ok = frame.detected.to_numpy(bool) if 'detected' in frame else np.ones(len(frame), bool)
    scores = np.zeros((len(frame), len(LABELS)))
    if ok.any():
        scores[ok] = model.predict_proba(frame.loc[ok, cols].to_numpy(np.float32))
    return scores


def report(frame, scores):
    pred = np.where(scores.sum(axis=1) > 0, np.asarray(LABELS)[scores.argmax(axis=1)], 'no_face')
    labels = [c for c in LABELS if c in set(frame.label)]
    m = compute_metrics_summary(frame.label, pred, labels)
    m['people'] = int(frame.subject_id.nunique()) if not frame.subject_id.iloc[0].startswith('raf_') else None
    m['no_face'] = int((pred == 'no_face').sum())
    m['counts'] = {k: int(v) for k, v in frame.label.value_counts().items()}
    m['confusion_columns'] = LABELS + ['no_face']
    m['confusion_matrix'] = [[int(((frame.label == c) & (pred == p)).sum())
                              for p in m['confusion_columns']] for c in labels]
    return m


def select(models, validation, cols):
    # Pre-compute on validation only. Balance unconstrained RAF and posed faces.
    cached = {k: np.stack([predict(m, f, cols) for m in models]) for k, f in validation.items()}
    truth = {k: np.array([LABELS.index(c) for c in f.label]) for k, f in validation.items()}

    def measure(k, p):
        y = truth[k]
        top = np.where(p.sum(axis=1) > 0, p.argmax(axis=1), 7)
        cm = np.bincount(8*y+top, minlength=56).reshape(7, 8)
        correct, totals = cm.diagonal(), cm.sum(axis=1)
        f1 = 2 * correct / np.maximum(1, totals + cm.sum(axis=0)[:7])
        recall = correct / np.maximum(1, totals)
        metric = .65*f1[totals > 0].mean() + .20*recall[3:].mean() + .15*correct.sum()/len(y)
        return metric, recall, correct.sum()/len(y)

    _, base_recall, base_acc = measure('raf', cached['raf'][0])
    _, base_front, _ = measure('vexpr', cached['vexpr'][0])
    best = None
    for v4_share in (0., .2, .4, .6):
        for general in (0., .25, .50, .75, 1.):
            shares = [v4_share, (1-v4_share)*general, (1-v4_share)*(1-general)]
            mixed = {k: np.einsum('i,ijk->jk', shares, p) for k, p in cached.items()}
            for sad in (1., 1.15, 1.3):
                for neutral, easy, rare in ((1.,1.,1.), (1.2,1.,1.), (1.25,1.15,1.), (1.,1.,1.2)):
                    w = np.array([neutral, easy, easy, sad, 1., rare, rare])
                    raf_score, r, acc = measure('raf', mixed['raf'] * w)
                    v_score, front, _ = measure('vexpr', mixed['vexpr'] * w)
                    ck_score, _, _ = measure('ck', mixed['ck'] * w)
                    penalty = np.maximum(base_recall[:4] - .035 - r[:4], 0).sum()
                    penalty += .25 * np.maximum(base_front[:3] - .06 - front[:3], 0).sum()
                    penalty += 2 * max(0, base_acc - .025 - acc)
                    objective = .45*raf_score + .35*v_score + .20*ck_score - penalty
                    if best is None or objective > best[0]:
                        best = (float(objective), shares, w)
    return best


def train(backend, evaluate=True):
    sets = load_sets(backend)
    old = joblib.load(MODELS / V4[backend])
    fs = old['feature_set']
    cols = get_feature_columns(fs)
    base = ExpressionEnsemble([old['model']], [1.], LABELS, [old['class_score_weights']])
    x, y, w = training_data(sets, backend, fs)
    print(backend, 'fitting', x.shape, flush=True)
    general = fit_neural(x, y, w, posed=False)
    xp, yp, wp = training_data(sets, backend, fs, posed=True)
    models = [base, general, fit_neural(xp, yp, wp, posed=True)]
    validation = batches(sets, 'validation')
    objective, shares, costs = select(models, validation, cols)
    print(backend, 'validation selected', shares, costs, flush=True)
    combined = ExpressionEnsemble(models, shares, LABELS)
    chosen = ExpressionEnsemble([combined], [1.], LABELS, [dict(zip(LABELS, costs))])
    summary = {'backend': backend, 'classes': LABELS, 'model_file': V5[backend],
               'feature_set': fs, 'training_rows_after_augmentation': len(y),
               'shares': dict(zip(['v4', 'general_mlp', 'posed_mlp'], shares)), 'score_weights': dict(zip(LABELS, costs.tolist())),
               'validation_objective': objective,
               'protocol': 'No personal calibration. Subject-held-out CK+ originals and V_Expression, historical RAF image split. One frame per prediction, missed detections count as errors.',
               'fit': {}, 'validation': {}, 'test': {}}
    for name, f in batches(sets, 'fit').items():
        if name == 'vexpr':
            f = f[f.detected]
        if name == 'ck':
            f = f[f.variant.eq('original')]
        summary['fit'][name] = dict(images=len(f), people=int(f.subject_id.nunique()) if name!='raf' else None,
                                    counts=f.label.value_counts().to_dict())
    for part in (['validation', 'test'] if evaluate else ['validation']):
        for name, f in batches(sets, part).items():
            metrics = {tag: report(f, predict(m, f, cols)) for tag, m in [('v4', base), ('v5', chosen)]}
            summary[part][name] = metrics
            for tag, row in metrics.items():
                print(backend, part, name, tag, 'acc/F1', round(row['accuracy'],3), round(row['macro_f1'],3),
                      'recall', np.round(list(row['per_class_recall'].values()), 3), flush=True)
    if not evaluate:
        return
    bundle = dict(model=chosen, classes=LABELS, backend=backend, type='v5_ensemble', feature_set=fs,
                  feature_cols=cols, feature_schema=FEATURE_SCHEMA_VERSION, class_score_weights={},
                  rejection_threshold=0., min_visible_ratio=0., metrics=summary)
    path = MODELS / V5[backend]
    tmp = path.with_suffix('.tmp.pkl')
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(path)
    (OUT / f'deploy_v5_{backend}.json').write_text(json.dumps(summary, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['all', *V4], default='all')
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=6):
        for name in (V4 if args.backend == 'all' else [args.backend]):
            train(name, evaluate=not args.validation_only)
