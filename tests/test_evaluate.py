import numpy as np

from football_value.evaluate import actual_over_predicted, paired_bootstrap, row_loss


def data():
    r = np.random.default_rng(1)
    match = np.repeat(np.arange(60), 200)
    p = np.clip(r.beta(1, 30, len(match)), 1e-4, .9)
    return match, p, r.random(len(match)) < p


def test_honest_percentages_give_a_ratio_near_one():
    match, p, y = data()
    v, lo, hi = actual_over_predicted(match, y, p)
    assert lo < 1 < hi and abs(v - 1) < .15
    assert actual_over_predicted(match, y, p / 2)[1] > 1.5


def test_comparison_sign_and_interval():
    match, p, y = data()
    flat = np.full(len(y), y.mean())
    g, (lo, hi) = paired_bootstrap(match, row_loss(y, flat), row_loss(y, p))
    assert 0 < lo < g < hi
    assert paired_bootstrap(match, row_loss(y, p), row_loss(y, flat))[0] < 0
