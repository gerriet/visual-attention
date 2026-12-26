"""Standard saliency evaluation metrics.

Conventions follow the MIT/Tuebingen saliency benchmark definitions:
NSS and AUC-Judd score a saliency map against discrete fixation points;
CC, SIM and KL compare two (saliency or fixation) maps.
"""

import numpy as np

_EPS = 1e-12


def _as_map(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("expected a 2D map")
    return a


def _fixation_indices(fixations, shape):
    """Valid integer (row, col) indices for (x, y) fixations."""
    rows, cols = [], []
    height, width = shape
    for x, y in fixations:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < width and 0 <= yi < height:
            rows.append(yi)
            cols.append(xi)
    return np.array(rows, dtype=int), np.array(cols, dtype=int)


def nss(saliency, fixations):
    """Normalized Scanpath Saliency: mean z-scored saliency at fixations."""
    saliency = _as_map(saliency)
    rows, cols = _fixation_indices(fixations, saliency.shape)
    if rows.size == 0:
        return float("nan")
    std = saliency.std()
    if std < _EPS:
        return 0.0
    z = (saliency - saliency.mean()) / std
    return float(z[rows, cols].mean())


def auc_judd(saliency, fixations):
    """AUC-Judd: ROC area of fixated vs. non-fixated pixels.

    Computed as the Mann-Whitney statistic: the probability that a fixated
    pixel outscores a non-fixated one, ties counting one half. The threshold
    sweep over fixated values the metric is usually described with has two
    artefacts. With ties it can fall far below chance: a constant map scores
    1/(2 n_fix) instead of 0.5, and repeated fixations on one pixel shift the
    score. Without ties it joins its ROC points by straight lines, which adds
    up to 1/(2 n_fix) to the area. This form has neither, so on tie-free maps
    its values sit below the sweep's by up to that amount (about 0.005 at 100
    fixations and 0.02 at 20): compare with published AUC-Judd numbers with
    that in mind. Fixations are reduced to distinct pixels.
    """
    saliency = _as_map(saliency)
    rows, cols = _fixation_indices(fixations, saliency.shape)
    if rows.size == 0:
        return float("nan")

    flat = np.unique(rows * saliency.shape[1] + cols)
    fixated = saliency.ravel()[flat]
    is_fixated = np.zeros(saliency.size, dtype=bool)
    is_fixated[flat] = True
    others = np.sort(saliency.ravel()[~is_fixated])
    if others.size == 0:
        return float("nan")  # every pixel fixated: nothing to separate from

    below = np.searchsorted(others, fixated, side="left")
    not_above = np.searchsorted(others, fixated, side="right")
    return float(np.mean((below + 0.5 * (not_above - below)) / others.size))


def cc(map_a, map_b):
    """Pearson correlation coefficient between two maps."""
    a, b = _as_map(map_a).ravel(), _as_map(map_b).ravel()
    if a.size != b.size:
        raise ValueError("maps must have the same size")
    if a.std() < _EPS or b.std() < _EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def sim(map_a, map_b):
    """Similarity: histogram intersection of the two maps as distributions."""
    a, b = _as_map(map_a), _as_map(map_b)
    a = a / max(a.sum(), _EPS)
    b = b / max(b.sum(), _EPS)
    return float(np.minimum(a, b).sum())


def kl_div(target, prediction):
    """KL divergence KL(target || prediction), maps as distributions."""
    t, p = _as_map(target), _as_map(prediction)
    t = t / max(t.sum(), _EPS)
    p = p / max(p.sum(), _EPS)
    return float(np.sum(t * np.log(t / (p + _EPS) + _EPS)))
