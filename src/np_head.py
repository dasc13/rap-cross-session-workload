# np_head.py — torch-free linear head with the same training recipe as run_cross_session.train_head_k:
# full-batch Adam, lr 1e-2, weight decay 1e-3 (L2 added to the gradient, as torch.optim.Adam does),
# 200 steps, softmax cross-entropy; temperature scaling by minimising validation NLL over log T.
# Used automatically by run_review_arms.py when torch is not importable. Initialisation follows
# nn.Linear's default (uniform ±1/sqrt(D)) with a numpy RNG, so results match the torch head up to
# initialisation noise — a fraction of a point on these problems.

import numpy as np


class LinearHead:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def logits(self, X):
        return X @ self.W + self.b


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_head_np(X, y, k, steps=200, lr=1e-2, wd=1e-3, seed=0):
    X = np.asarray(X, np.float64); n, d = X.shape
    rng = np.random.RandomState(seed)
    bound = 1.0 / np.sqrt(d)
    W = rng.uniform(-bound, bound, size=(d, k)); b = rng.uniform(-bound, bound, size=k)
    Y = np.eye(k)[y]
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        P = _softmax(X @ W + b)
        G = (P - Y) / n
        gW = X.T @ G + wd * W
        gb = G.sum(0) + wd * b
        mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW * gW
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb
        W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    return LinearHead(W.astype(np.float32), b.astype(np.float32))


def fit_temperature_np(head, Xv, yv):
    from scipy.optimize import minimize_scalar
    z = head.logits(np.asarray(Xv, np.float64))
    def nll(logT):
        P = _softmax(z / np.exp(logT))
        return -np.log(P[np.arange(len(yv)), yv] + 1e-12).mean()
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def head_probs_np_np(head, X, T):
    return _softmax(head.logits(np.asarray(X, np.float64)) / T).astype(np.float32)
