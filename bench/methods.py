"""The calibrators TrueOdds is compared with. Each takes (cal_p, cal_y, test_p) as matrices."""

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trueodds import Anchored  # noqa: E402

TINY = 1e-6


def logit(p):
    p = np.clip(p, TINY, 1 - TINY)
    return np.log(p / (1 - p))


def softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def logloss(p, y, each=False):
    loss = -np.log(np.clip(p[np.arange(len(y)), y], TINY, 1))
    return loss if each else loss.mean()


def brier(p, y, each=False):
    """Squared error summed over classes. For two classes this is twice the usual score."""
    loss = ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)
    return loss if each else loss.mean()


def raw(p, y, t):
    return t


def temperature(p, y, t):
    z = np.log(np.clip(p, TINY, 1))
    fit = minimize_scalar(lambda a: logloss(softmax(z * np.exp(a)), y), bounds=(-4, 4), method="bounded")
    return softmax(np.log(np.clip(t, TINY, 1)) * np.exp(fit.x))


def one_vs_rest(binary):
    def method(p, y, t):
        if p.shape[1] == 2:
            q = binary(p[:, 1], y, t[:, 1])
            return np.column_stack([1 - q, q])
        q = np.column_stack([
            binary(p[:, k], (y == k).astype(int), t[:, k]) if 0 < (y == k).sum() < len(y) else t[:, k]
            for k in range(p.shape[1])])
        total = q.sum(1, keepdims=True)
        return np.where(total > 0, q / np.where(total > 0, total, 1), 1 / p.shape[1])
    return method


def _logistic(x, target, w0):
    def f(w):
        s = x @ w
        return np.logaddexp(0, s).sum() - target @ s, x.T @ (expit(s) - target)
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


@one_vs_rest
def platt(p, y, t):
    """Platt scaling on log odds with Platt's smoothed targets."""
    pos, neg = y.sum(), len(y) - y.sum()
    target = np.where(y == 1, (pos + 1) / (pos + 2), 1 / (neg + 2))
    w = _logistic(np.column_stack([logit(p), np.ones(len(p))]), target, np.array([1.0, 0.0]))
    return expit(w[0] * logit(t) + w[1])


@one_vs_rest
def beta(p, y, t):
    """Beta calibration, dropping a side whose slope turns negative (Kull et al. 2017)."""
    def features(v):
        v = np.clip(v, TINY, 1 - TINY)
        return np.column_stack([np.log(v), -np.log1p(-v), np.ones(len(v))])
    keep = [0, 1, 2]
    while True:
        w = _logistic(features(p)[:, keep], y, np.array([1.0, 1.0, 0.0])[keep])
        slopes = [(w[i], c) for i, c in enumerate(keep) if c < 2]
        if not slopes or min(slopes)[0] >= 0:
            return expit(features(t)[:, keep] @ w)
        keep.remove(min(slopes)[1])


@one_vs_rest
def isotonic(p, y, t):
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y).predict(t)


@one_vs_rest
def venn_abers(p, y, t):
    """Inductive Venn-Abers, merged to one probability (Vovk et al. 2015)."""
    from venn_abers import VennAbers
    model = VennAbers()
    model.fit(np.column_stack([1 - p, p]), y)
    return np.clip(model.predict_proba(np.column_stack([1 - t, t]))[0][:, 1], 0, 1)


def _probmetrics(name):
    def method(p, y, t):
        from probmetrics.calibrators import get_calibrator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cal = get_calibrator(name)
            cal.fit(p.astype(np.float64), y)
            return np.asarray(cal.predict_proba(t.astype(np.float64)), dtype=float)
    return method


def anchored(**settings):
    return lambda p, y, t: Anchored(**settings).fit(p, y).predict(t)


SIMPLE = {"raw": raw, "temperature": temperature, "platt": platt, "beta": beta, "isotonic": isotonic}


def picker(score, cautious=False):
    """Choose one method by five-fold cross-validation on the calibration cases.

    The cautious version keeps the raw odds unless the winner leads by a standard error."""
    def method(p, y, t):
        fold = np.random.default_rng(0).permutation(len(y)) % 5
        held_out = {}
        for name, fit in SIMPLE.items():
            q = np.empty_like(p)
            for f in range(5):
                q[fold == f] = fit(p[fold != f], y[fold != f], p[fold == f])
            held_out[name] = score(q, y, each=True)
        best = min(held_out, key=lambda name: held_out[name].mean())
        lead = held_out["raw"] - held_out[best]
        if cautious and lead.mean() <= lead.std() / np.sqrt(len(y)):
            best = "raw"
        return SIMPLE[best](p, y, t)
    return method


METHODS = {
    **SIMPLE,
    "venn_abers": venn_abers,  # binary only
    "quadratic": _probmetrics("quadratic-scaling"),  # binary only
    "svs": _probmetrics("svs"),  # multi-class only
    "sms": _probmetrics("sms"),  # multi-class only
    "picker": picker(brier),
    "picker_cautious": picker(brier, cautious=True),
    "anchored": anchored(),
    "anchored_first": anchored(ordered=False),  # as frozen for the first final run, before the order fix
    # The method with one part taken out at a time.
    "no_prior": anchored(scales=[30.0], bends=[0.0], keep=0),
    "no_averaging": anchored(scales=[1.0], bends=[1.0], keep=0),
    "no_keep": anchored(keep=0),
    "no_bends": anchored(bends=[0.0]),
    "no_class_terms": anchored(prior={"class_bias": 1e-3, "class_slope": 1e-3}),
}
