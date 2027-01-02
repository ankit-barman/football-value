import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from football_value.graph import MapReader, Snapshots, area_share, snapshot_arrays  # noqa: E402
from test_model_parts import match  # noqa: E402

PLAYERS = pd.DataFrame(
    [(1, 1, 50, 30, True, False, False), (1, 1, 40, 34, True, True, False), (1, 1, 60, 34, False, False, True)],
    columns=["match_id", "action_id", "x", "y", "teammate", "actor", "keeper"])
VIEWS = pd.DataFrame({"match_id": [1], "action_id": [1], "visible_area": [[0, 0, 105, 0, 105, 34, 0, 34]]})


def snaps():
    a = match([(True, "pass", True, 20, False), (True, "pass", False, 40, False)])
    arr, at = snapshot_arrays(a, PLAYERS, VIEWS)
    return arr, at


def test_snapshot_joins_the_right_action():
    arr, at = snaps()
    assert at.tolist() == [1] and arr["there"].sum() == 3
    assert arr["nodes"][0, 0].tolist() == [40, 34, 1, 1, 0]       # player on the ball comes first
    assert arr["success"][0] == 0 and np.isclose(arr["seen"][0], .5)
    assert np.isclose(area_share([0, 0, 105, 0, 105, 68, 0, 68]), 1)


def test_starts_as_the_action_model_and_ignores_player_order_and_empty_slots():
    torch.manual_seed(0)
    arr, _ = snaps()
    m, r, base = MapReader().eval(), torch.tensor([0]), torch.tensor([[-4.0, -6.0]])
    s = Snapshots(arr, torch.device("cpu"))
    z = m(*s.batch(r))
    assert torch.equal(m.value_logit(z, s.t["success"][r], base), base)
    swapped = {k: v.copy() for k, v in arr.items()}
    swapped["nodes"][0, [1, 2]] = swapped["nodes"][0, [2, 1]]
    swapped["nodes"][0, 9] = 77                                  # an empty slot
    assert torch.allclose(z, m(*Snapshots(swapped, torch.device("cpu")).batch(r)), atol=1e-5)


def test_pass_training_cannot_see_the_outcome():
    arr, _ = snaps()
    other = dict(arr, success=1 - arr["success"])
    for p, q in zip(*(Snapshots(x, torch.device("cpu")).batch(torch.tensor([0])) for x in (arr, other))):
        assert torch.equal(p, q)


def test_mirror_twice_is_the_same_picture():
    arr, _ = snaps()
    s, r = Snapshots(arr, torch.device("cpu")), torch.tensor([0])
    flipped = dict(arr, nodes=arr["nodes"].copy(), ball=arr["ball"].copy())
    flipped["nodes"][..., 1] = 68 - flipped["nodes"][..., 1]
    flipped["ball"][:, [1, 3]] = 68 - flipped["ball"][:, [1, 3]]
    a = s.batch(r, torch.tensor([True]))
    b = Snapshots(flipped, torch.device("cpu")).batch(r)
    there = b[3]
    assert torch.allclose(a[0][there], b[0][there], atol=1e-5) and torch.equal(a[2], b[2])
