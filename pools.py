"""Pooling baselines computed from saved predictions of naive learners (no retraining):
Pool-DH{...}: delayed Hedge with 0/1 loss on the last M arrived labels (any birth time), eta=50, mixture vote.
This is the standard way to pool learners when labels arrive late; it uses the same evidence a naive learner sees."""
import os, numpy as np
from delays import make_delays, scale_M


def pool_dh(preds, y, D, K, M, eta=50.0):
    """preds: list of (T,) int arrays. Returns pooled predictions."""
    T = len(y); E = len(preds)
    P = np.stack(preds, 1)                       # (T, E)
    A = np.arange(T) + D
    order = np.argsort(A, kind='stable'); As = A[order]
    dc = max(5, int(round(M / 300))); W = int(M)
    w = np.full(E, 1.0 / E)
    out = np.zeros(T, dtype=np.int64)
    ptr = 0
    for t0 in range(0, T, dc):
        t1 = min(T, t0 + dc)
        votes = np.zeros((t1 - t0, K))
        for e in range(E):
            np.add.at(votes, (np.arange(t1 - t0), P[t0:t1, e]), w[e])
        out[t0:t1] = votes.argmax(1)
        ptr = np.searchsorted(As, t1 - 1, side='right')
        jr = order[max(0, ptr - W):ptr]
        if len(jr) >= 20:
            acc = (P[jr] == y[jr][:, None]).mean(0)
            ww = np.exp(eta * (acc - acc.max())); w = ww / ww.sum()
    return out
