import numpy as np
import pytest

torch = pytest.importorskip("torch")
from football_value.transformer import Storyteller, Windows, action_arrays  # noqa: E402
from test_model_parts import match  # noqa: E402


def windows(rows, **change):
    a = match(rows).assign(**change)
    return Windows(action_arrays(a, 0, 0), torch.device("cpu"))


ROWS = [(True, "pass", True, 20, False), (False, "tackle", True, 70, False), (True, "pass", True, 40, False)]


def test_history_is_ordered_turned_round_and_masked():
    x, cat, same, missing, _ = windows(ROWS).batch(torch.tensor([1]), 3)
    assert missing[0].tolist() == [True, False, False]
    assert same[0].tolist()[1:] == [0, 1]
    assert np.isclose((x[0, 1, 0].item() + 1) / 2 * 105, 85)      # opponent's x = 20 becomes 85
    assert np.isclose((x[0, 2, 0].item() + 1) / 2 * 105, 70)


def test_history_never_crosses_half_time():
    _, _, _, missing, _ = windows(ROWS, period=[1, 2, 2]).batch(torch.tensor([2]), 3)
    assert missing[0].tolist() == [True, False, False]


def test_future_and_padding_do_not_change_the_answer():
    torch.manual_seed(0)
    m = Storyteller(3).eval()
    short, full = windows(ROWS[:2]), windows(ROWS)
    r = torch.tensor([1])
    assert torch.allclose(m(*short.batch(r, 3)), m(*full.batch(r, 3)), atol=1e-6)
    x, *rest = full.batch(r, 3)
    y = x.clone(); y[0, 0] = 99                                   # a masked slot
    assert torch.allclose(m(x, *rest), m(y, *rest), atol=1e-5)
