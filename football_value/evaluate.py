"""Scores for rare-event probabilities."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def scores(y, p, base):
    """`base` is the constant guess a model must beat: the training goal rate."""
    ll, ll0 = log_loss(y, p, labels=[0, 1]), log_loss(y, np.full(len(y), base), labels=[0, 1])
    return {"rows": int(len(y)), "goal_rate": float(np.mean(y)), "log_loss": float(ll),
            "improvement": float(1 - ll / ll0), "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def calibration(y, p, edges=(0, .0025, .005, .01, .02, .04, .08, .16, .32, 1)):
    which = np.digitize(p, edges[1:-1])
    return [{"predicted": float(p[which == b].mean()), "actual": float(np.mean(y[which == b])),
             "rows": int((which == b).sum())}
            for b in range(len(edges) - 1) if (which == b).sum() >= 200]


def paired_bootstrap(match, loss_a, loss_b, reps=2000, seed=0):
    """95% interval for how much lower B's loss is than A's, resampling whole matches."""
    u, inv = np.unique(match, return_inverse=True)
    d, n = np.bincount(inv, loss_a - loss_b), np.bincount(inv)
    base = np.bincount(inv, loss_a)
    pick = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    gain = d[pick].sum(1) / base[pick].sum(1)
    return float(d.sum() / base.sum()), [float(q) for q in np.quantile(gain, [.025, .975])]


def row_loss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.where(y, np.log(p), np.log(1 - p))


def actual_over_predicted(match, y, p, reps=2000, seed=0):
    """Goals that happened divided by goals predicted, with a 95% interval over matches."""
    u, inv = np.unique(match, return_inverse=True)
    a, e = np.bincount(inv, y), np.bincount(inv, p)
    pick = np.random.default_rng(seed).integers(0, len(u), (reps, len(u)))
    q = np.quantile(a[pick].sum(1) / e[pick].sum(1), [.025, .975])
    return float(a.sum() / e.sum()), float(q[0]), float(q[1])
