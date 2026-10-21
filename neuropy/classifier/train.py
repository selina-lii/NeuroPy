"""Training and pooled K-fold CV over pairs; labels describe CCG shape, not animal identity."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

from neuropy.classifier.dataset import LabeledSet
from neuropy.classifier.models import (BIAS_BETA, MODELS, BaseModel, RoutedNet,
                                       fbeta_from_pr)

MODEL_DIR = 'data/classifier'


def per_label_scores(Y: np.ndarray, P: np.ndarray, names: list[str],
                     threshold: np.ndarray | float = 0.5) -> dict[str, dict]:
    """Precision / recall / F1 / AUC per label, plus its positive count."""
    thr = np.broadcast_to(np.asarray(threshold, dtype=float), (len(names),))
    out = {}
    for j, name in enumerate(names):
        y, p = Y[:, j], P[:, j]
        pred = p >= thr[j]
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {'n': int(y.sum()), 'precision': prec, 'recall': rec,
                     'f1': f1, 'auc': _auc(y, p)}
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC via rank statistic; 0.5 when only one class is present."""
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return 0.5
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = pos.sum(), neg.sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cross_validate(ls: LabeledSet, model_name: str = 'conv',
                   duration: float = 0.02, n_folds: int = 5, seed: int = 0,
                   group_by: str = 'session', **kw) -> dict:
    """K-fold holding out whole sessions (or rats): pairs of one recording share neurons and noise, so a split over pairs leaks."""
    groups = np.array([getattr(s, group_by) for s in ls.samples])
    n_folds = min(n_folds, len(set(groups)))
    assign = np.empty(len(groups), dtype=int)
    for k, (_, test) in enumerate(GroupKFold(n_folds, shuffle=True, random_state=seed)
                                  .split(groups, groups=groups)):
        assign[test] = k
    ccg, null, Y = ls.X_ccg, ls.X_null, ls.Y
    hi, hi_null = _highres_for(ls, model_name)
    arrays = ls.arrays(MODELS[model_name].uses_highres)
    P = np.zeros_like(Y, dtype=float)
    T = np.zeros_like(Y, dtype=float)     # each row cut by its own fold's thresholds
    for k in range(n_folds):
        test = assign == k
        model = MODELS[model_name](ls.label_names, duration=duration, **kw)
        model.fit(ccg[~test], null[~test], Y[~test],
                  *_slice_highres(hi, hi_null, ~test), arrays.subset(~test))
        P[test] = model.predict_proba(ccg[test], null[test],
                                      *_slice_highres(hi, hi_null, test),
                                      arrays.subset(test))
        T[test] = model.thresholds
        print(f"  fold {k}: trained on {(~test).sum()}, tested on {test.sum()}",
              flush=True)
    hits = (P >= T).astype(int)
    return {'proba': P, 'Y': Y, 'thresholds': T, 'pred': hits,
            'scores': _scores_from_hits(Y, P, hits, ls.label_names),
            'label_names': ls.label_names}


def _highres_for(ls: LabeledSet, model_name: str):
    """Highres arrays when the model wants them and the set has them."""
    if not MODELS[model_name].uses_highres or not ls.has_highres:
        return None, None
    return ls.X_ccg_hi, ls.X_null_hi


def _slice_highres(hi, hi_null, mask):
    return (None, None) if hi is None else (hi[mask], hi_null[mask])


def _scores_from_hits(Y, P, hits, names) -> dict[str, dict]:
    """Score a precomputed decision matrix (thresholds vary by fold)."""
    out = {}
    for j, name in enumerate(names):
        y, pred = Y[:, j], hits[:, j].astype(bool)
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[name] = {'n': int(y.sum()), 'precision': prec, 'recall': rec,
                     'f1': f1, 'auc': _auc(y, P[:, j])}
    return out


def fit_final(ls: LabeledSet, model_name: str = 'conv',
              duration: float = 0.02, cv: dict = None, **kw) -> BaseModel:
    """Train on every labeled pair — the model that ships to the UI; *cv*'s held-out scores set its cuts."""
    model = MODELS[model_name](ls.label_names, duration=duration, **kw)
    hi, hi_null = _highres_for(ls, model_name)
    model.fit(ls.X_ccg, ls.X_null, ls.Y, hi, hi_null,
              ls.arrays(MODELS[model_name].uses_highres))
    if cv is not None:
        model._calibrate(cv['proba'], cv['Y'])   # in-sample scores overstate every label
        cv['certified'] = model.certify(cv['proba'], cv['Y'])
    return model


def route_by_score(cv: dict[str, dict], names: list[str],
                   beta: float = 1.0) -> dict[str, str]:
    """Pick each label's strategy: the one with the best cross-validated F-beta.

    Beta follows the run's bias, so a 'discover' run routes each label to the
    strategy that finds the most of it rather than the one that is tidiest.
    """
    routes = {}
    for name in names:
        best, best_score = None, -1.0
        for key, res in cv.items():
            s = res['scores'].get(name)
            if s is None:
                continue
            f = fbeta_from_pr(s['precision'], s['recall'], beta)
            if f > best_score:
                best, best_score = key, f
        routes[name] = best or next(iter(cv))
    return routes


def fit_routed(ls: LabeledSet, model_names: list[str], duration: float = 0.02,
               **kw) -> tuple['BaseModel', dict]:
    """Cross-validate every strategy, route each label to its winner, refit.

    Returns the routed model and the per-strategy CV results it chose from, so
    the sidecar can record why each label went where it did. Only strategies
    that won a label are refitted — an unrouted one would never be asked.
    """
    cv = {name: cross_validate(ls, name, duration=duration, **kw)
          for name in model_names}
    beta = BIAS_BETA.get(kw.get('bias', 'balanced'), 1.0)
    routes = route_by_score(cv, ls.label_names, beta)
    model = RoutedNet(ls.label_names, duration=duration, routes=routes, **kw)
    model.subs = {name: MODELS[name](ls.label_names, duration=duration, **kw)
                  for name in dict.fromkeys(routes.values())}
    hi, hi_null = next((_highres_for(ls, n) for n in model.subs
                        if MODELS[n].uses_highres), (None, None))
    model.fit(ls.X_ccg, ls.X_null, ls.Y, hi, hi_null, ls.arrays(hi is not None))
    for name, sub in model.subs.items():
        sub._calibrate(cv[name]['proba'], cv[name]['Y'])   # in-sample scores overstate every label
    return model, cv


def routed_cv(cv: dict[str, dict], routes: dict[str, str],
              names: list[str]) -> dict:
    """Assemble the routed model's own CV result, column by column.

    Every matrix is taken from the head that owns each label, so the scores and
    the figures describe the model that will actually ship — not the first
    strategy that happened to run.
    """
    first = cv[next(iter(cv))]
    out = {k: np.array(first[k], copy=True)
           for k in ('proba', 'Y', 'thresholds', 'pred')}
    for j, name in enumerate(names):
        src = cv.get(routes.get(name))
        if src is None:
            continue
        for k in ('proba', 'thresholds', 'pred'):
            out[k][:, j] = src[k][:, j]
    out['label_names'] = list(names)
    out['scores'] = _scores_from_hits(out['Y'], out['proba'], out['pred'], names)
    return out


def report(scores: dict) -> str:
    rows = ["  label            n   prec   rec    F1    AUC",
            "  " + "-" * 44]
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1]['f1']):
        rows.append(f"  {name:<14} {s['n']:>4}  {s['precision']:.2f}  "
                    f"{s['recall']:.2f}  {s['f1']:.2f}  {s['auc']:.2f}")
    mean_f1 = np.mean([s['f1'] for s in scores.values()])
    mean_auc = np.mean([s['auc'] for s in scores.values()])
    rows.append(f"  mean F1 {mean_f1:.3f}   mean AUC {mean_auc:.3f}")
    return "\n".join(rows)
