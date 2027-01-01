"""Measures for the two-class streams with a rare class and naturally delayed labels."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


def block_scores(P, eps=1e-6):
    """probability of the rare class (class 1)"""
    P = np.asarray(P, float); P = P + eps; P = P / P.sum(1, keepdims=True)
    return P[:, 1]


def measures(y, P, pred=None, prior=None, skip=0):
    """AUROC, average precision, balanced accuracy at the class with the highest probability and at the threshold given by the
    share of the rare class, recall of the rare class when 5% and 10% of the other instances raise an alarm"""
    y = np.asarray(y)[skip:]; s = block_scores(P)[skip:]
    pred = np.asarray(P).argmax(1)[skip:] if pred is None else np.asarray(pred)[skip:]
    prior = y.mean() if prior is None else prior
    ba = lambda h: 50 * ((h[y == 1] == 1).mean() + (h[y == 0] == 0).mean())
    fpr, tpr, _ = roc_curve(y, s)
    r = dict(auroc=100 * roc_auc_score(y, s), ap=100 * average_precision_score(y, s), bacc=ba(pred), bacc_prior=ba((s > prior).astype(int)),
             acc=100 * (pred == y).mean(), pos=100 * pred.mean())
    for q in (0.05, 0.10, 0.20):
        r[f'rec{int(q * 100)}'] = 100 * np.interp(q, fpr, tpr)
    return r


def precision_at(y, P, share, skip=0):
    """precision among the instances with the highest scores that make up `share` of the stream"""
    y = np.asarray(y)[skip:]; s = block_scores(P)[skip:]; n = int(round(share * len(y)))
    return 100 * y[np.argsort(-s, kind='stable')[:n]].mean()
