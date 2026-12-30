"""Anchored calibration: correct a model's probabilities without making good ones worse.

The method starts from the model's own probabilities and learns a correction to their log odds.
A prior pulls the correction toward "change nothing", so few labels move the odds a little
and many labels move them as far as the evidence supports.
"""

import numpy as np

EPS = 1e-6
# Prior spread of each part of the correction, chosen on the development datasets.
PRIOR = {"slope": 0.5, "shape": 0.1, "class_bias": 0.05, "class_slope": 0.05}
# Overall strengths of the correction, and of its bends. Every pair is fitted, then
# averaged by how well it explains the labels.
SCALES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
BENDS = (0.0, 1.0, 10.0)
KNOTS = 8
GRID = 1001
# Weight of "leave the model alone", counted in units of one fitted strength.
KEEP = 5.0
# Weight of each bent curve relative to a plain one.
BENT = 0.1


def _softmax(s):
    e = np.exp(s - s.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def as_matrix(p):
    """Accept positive-class probabilities or one column per class."""
    p = np.asarray(p, dtype=float)
    if p.ndim == 1:
        p = np.column_stack([1 - p, p])
    if p.ndim != 2 or p.shape[1] < 2 or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1 + 1e-6:
        raise ValueError("Expected probabilities between 0 and 1, one column per class")
    if np.abs(p.sum(1) - 1).max() > 1e-3:
        raise ValueError("Each row of probabilities must sum to 1")
    return p / p.sum(1, keepdims=True)


def _knots(p):
    """Bend points that split the uncertain cases evenly, and the spread of their log odds."""
    q = np.clip(p[:, 1:] if p.shape[1] == 2 else p, EPS, 1 - EPS).ravel()
    odds, weight = np.log(q / (1 - q)), q * (1 - q)
    order = np.argsort(odds, kind="stable")
    share = np.cumsum(weight[order]) / weight.sum()
    at = np.searchsorted(share, np.arange(1, KNOTS + 1) / (KNOTS + 1))
    mean = weight @ odds / weight.sum()
    return odds[order][at], max(np.sqrt(weight @ (odds - mean) ** 2 / weight.sum()), 0.1)


def _design(p, knots, prior):
    """Offset (the model's log probabilities), the features that can change it, their prior spread.

    Features come in two blocks: curves shared by all classes, and one slope per class
    (which also carries one bias per class). The last KNOTS shared features are the bends.
    """
    k = p.shape[1]
    p = np.clip(p, EPS, 1 - EPS)
    z, odds = np.log(p), np.log(p / (1 - p))
    at, width = knots
    bends = np.maximum(odds[:, :, None] - at, 0) / width
    bias, slope = prior["class_bias"], prior["class_slope"]
    if k == 2:  # one free curve for the positive class
        plain = [np.ones_like(z), odds, np.repeat(z.sum(1, keepdims=True), 2, 1), p - 0.5]
        shared = np.concatenate([np.stack(plain, 2), bends], 2)
        shared[:, 0] = 0
        return z, shared, None, np.array([bias, prior["slope"], slope, prior["shape"]]), np.empty(0)
    shared = np.concatenate([np.stack([z, np.log1p(-p), p], 2), bends], 2)
    return (z, shared, z - z.mean(1, keepdims=True),
            np.array([prior["slope"], prior["shape"], prior["shape"]]), np.repeat([bias, slope], k))


def _scores(z, shared, own, w):
    m, k = shared.shape[2], z.shape[1]
    s = z + shared @ w[:m]
    return s if own is None else s + w[m:m + k] + own * w[m + k:]


def _fit_map(z, shared, own, y, sd, w):
    """Newton steps for the penalised likelihood. Returns weights and log evidence."""
    n, k, m = shared.shape
    flat, row, prec = shared.reshape(n * k, m), np.arange(n), 1 / sd**2
    truth = np.eye(k)[y]

    def objective(w):
        s = _scores(z, shared, own, w)
        top = s.max(1, keepdims=True)
        lse = top[:, 0] + np.log(np.exp(s - top).sum(1))
        return (lse - s[row, y]).sum() + 0.5 * prec @ w**2

    f = objective(w)
    for _ in range(50):
        q = _softmax(_scores(z, shared, own, w))
        grad, tilt = prec * w, flat * q.reshape(-1, 1)
        grad[:m] += flat.T @ (q - truth).ravel()
        hess = np.zeros((len(w), len(w)))
        hess[:m, :m] = tilt.T @ flat
        tilt = tilt.reshape(n, k, m)
        means = [tilt.sum(1)]
        if own is not None:
            b, v = np.arange(m, m + k), np.arange(m + k, m + 2 * k)
            pull = q * own
            grad[b] += (q - truth).sum(0)
            grad[v] += (own * (q - truth)).sum(0)
            hess[:m, b] = tilt.sum(0).T
            hess[:m, v] = np.einsum("nkm,nk->mk", tilt, own)
            hess[b, :m], hess[v, :m] = hess[:m, b].T, hess[:m, v].T
            hess[b, b], hess[v, v] = q.sum(0), (pull * own).sum(0)
            hess[b, v] = hess[v, b] = pull.sum(0)
            means += [q, pull]
        means = np.concatenate(means, 1)
        hess += np.diag(prec) - means.T @ means
        step = np.linalg.solve(hess, grad)
        size, slope = 1.0, grad @ step
        if slope < 1e-6:
            break
        while size > 1e-6 and (new := objective(w - size * step)) > f - 1e-4 * size * slope:
            size /= 2
        w, f = w - size * step, new
    evidence = -f - 0.5 * np.linalg.slogdet(hess)[1] - np.log(sd).sum()
    return w, evidence


def _pool(values, weight):
    """Closest non-decreasing curve: neighbours that go backwards share their weighted mean."""
    blocks = []
    for v, w in zip(values, weight):
        blocks.append((v, w, 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (a, wa, na), (b, wb, nb) = blocks[-2:]
            blocks[-2:] = [((a * wa + b * wb) / (wa + wb), wa + wb, na + nb)]
    return np.repeat([b[0] for b in blocks], [b[2] for b in blocks])


class Anchored:
    """fit(probabilities, labels) then predict(probabilities).

    With two classes a higher chance never becomes a lower one, unless ordered is False."""

    def __init__(self, prior=None, scales=SCALES, bends=BENDS, keep=KEEP, bent=BENT, ordered=True):
        self.prior = {**PRIOR, **(prior or {})}
        self.scales, self.bends, self.keep, self.bent, self.ordered = scales, bends, keep, bent, ordered

    def fit(self, p, y):
        p, y = as_matrix(p), np.asarray(y).astype(int)
        if len(p) != len(y) or y.min() < 0 or y.max() >= p.shape[1]:
            raise ValueError("Labels must be class numbers that match the probability columns")
        self.knots = _knots(p)
        z, shared, own, sd, own_sd = _design(p, self.knots, self.prior)
        m, plain = shared.shape[2], len(sd)
        coef, logs = [], []
        if self.keep:
            coef.append(np.zeros(m + len(own_sd)))
            logs.append(z[np.arange(len(y)), y].sum() + np.log(self.keep))
        with np.errstate(all="ignore"):  # Apple's BLAS raises false floating point flags
            for bend in self.bends:
                d = m if bend else plain
                w = np.zeros(d + len(own_sd))
                for scale in self.scales:
                    spread = np.r_[sd * scale, [bend] * (d - plain), own_sd * scale]
                    w, evidence = _fit_map(z, shared[:, :, :d], own, y, spread, w)
                    coef.append(np.r_[w[:d], np.zeros(m - d), w[d:]])
                    logs.append(evidence + (np.log(self.bent) if bend else 0))
        logs = np.array(logs)
        self.weights = np.exp(logs - logs.max())
        self.weights /= self.weights.sum()
        self.coef = np.array(coef)
        self.curve = self._order(p[:, 1]) if self.ordered and p.shape[1] == 2 else None
        return self

    def _order(self, p):
        """A grid of log odds and the pooled curve on it, or None if the curve never goes backwards."""
        end = np.log((1 - EPS) / EPS)
        grid = np.unique(np.r_[np.linspace(-end, end, GRID), self.knots[0]])
        q = 1 / (1 + np.exp(-grid))
        curve = self._average(np.column_stack([1 - q, q]))[:, 1]
        if np.diff(curve).min() >= -1e-9:
            return None
        # Weight by the cases near each grid point. The rest of the grid counts as one case.
        q = np.clip(p, EPS, 1 - EPS)
        near = np.minimum(np.searchsorted(grid, np.log(q / (1 - q))), len(grid) - 1)
        return grid, _pool(curve, np.bincount(near, minlength=len(grid)) + 1 / len(grid))

    def predict(self, p):
        one, p = np.ndim(p) == 1, as_matrix(p)
        if self.curve:
            q = np.clip(p[:, 1], EPS, 1 - EPS)
            up = np.interp(np.log(q / (1 - q)), *self.curve)
            out = np.column_stack([1 - up, up])
        else:
            out = self._average(p)
        return out[:, 1] if one else out

    def _average(self, p):
        z, shared, own, _, _ = _design(p, self.knots, self.prior)
        with np.errstate(all="ignore"):
            out = sum(g * _softmax(_scores(z, shared, own, w))
                      for g, w in zip(self.weights, self.coef) if g > 1e-4)
        return out / out.sum(1, keepdims=True)


def check(p, y):
    """Should these odds be adjusted? The same five-fold check as the website.

    Every case is scored by a correction that never saw it. Error is the squared gap summed
    over classes, times 1,000. The range is 95%, over cases."""
    p, y = as_matrix(p), np.asarray(y).astype(int)
    held = np.empty_like(p)
    fold = np.arange(1, len(y) + 1, dtype=np.uint64) * 2654435761 % 2**32 % 5  # a fixed scramble
    for f in range(5):
        rest = fold != f
        if len(np.unique(y[rest])) < 2:
            raise ValueError("Too few cases of one kind to check")
        held[~rest] = Anchored().fit(p[rest], y[rest]).predict(p[~rest])
    truth = np.eye(p.shape[1])[y]
    before, after = (1000 * ((q - truth) ** 2).sum(1) for q in (p, held))
    change = after - before
    half = 1.96 * change.std() / np.sqrt(len(y))
    low, high = change.mean() - half, change.mean() + half
    advice = "adjust" if high < 0 else "leave alone" if low > 0 else "no clear gain"
    return {"advice": advice, "before": float(before.mean()), "after": float(after.mean()),
            "low": float(low), "high": float(high)}
