"""Rival comparison, opponent records and the transfer/chip bookkeeping."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fpl import rivals as RV
from fpl.data.h2h import Record, records
from fpl.squad import Manager, count_free_transfers


def _history(transfers, chips=()):
    return {"current": [{"event": i, "event_transfers": n}
                        for i, n in enumerate(transfers, 1)],
            "chips": [{"event": e, "name": c} for c, e in chips]}


def _manager(entry, squad, total=0, chips=()):
    return Manager(entry=entry, name=f"m{entry}", manager="", total=total,
                   squad=set(squad), xi=set(), captain=None, bank=0.0, value=100.0,
                   chips_used=list(chips), hits=0)


# --- free transfers and chips ---------------------------------------------

def test_one_free_transfer_after_the_first_gameweek():
    assert count_free_transfers(_history([0])) == 1


def test_free_transfers_bank_up_to_five():
    assert count_free_transfers(_history([0] * 4)) == 4
    assert count_free_transfers(_history([0] * 12)) == 5


def test_hits_never_leave_a_negative_balance():
    assert count_free_transfers(_history([0, 0, 8])) == 1


@pytest.mark.parametrize("chip", ["wildcard", "freehit"])
def test_chip_week_keeps_the_saved_transfers_unchanged(chip):
    # Two saved going into GW3, eleven free moves on the chip, still two after.
    assert count_free_transfers(_history([0, 0, 11], [(chip, 3)])) == 2


def test_other_chips_do_not_change_the_count():
    assert count_free_transfers(_history([0, 0, 0], [("bboost", 3)])) == 3


def test_second_half_chips_are_a_fresh_set():
    m = _manager(1, [], chips=[("wildcard", 13), ("3xc", 3), ("bboost", 25)])
    assert m.chips_left(19) == ["freehit", "bboost"]
    assert m.chips_left(26) == ["wildcard", "freehit", "3xc"]


# --- records --------------------------------------------------------------

def test_records_are_split_by_opponent():
    apps = pd.DataFrame({"code": [7, 7, 7], "opp": [1, 1, 2], "pts": [12, 6, 2],
                         "goals": [2, 1, 0], "assists": [0, 1, 0]})
    r = records(apps)
    assert r[7, 1] == Record(2, 3, 1, 9.0)
    assert r[7, 2].apps == 1
    assert (7, 3) not in r


def test_record_text_hides_goals_for_defenders():
    r = Record(10, 1, 0, 3.0)
    assert r.text(2) == "3.0 avg in 10"
    assert r.text(4) == "1G 0A in 10, 3.0 avg"


# --- comparison -----------------------------------------------------------

def _world():
    """30 players; 1-15 and 16-30 are each a legal squad shape."""
    shape = [1] * 2 + [2] * 5 + [3] * 5 + [4] * 3
    rng = np.random.default_rng(0)
    P = pd.DataFrame({"element": range(1, 31), "code": range(101, 131),
                      "et": shape * 2, "team": [1] * 15 + [2] * 15,
                      "web_name": [f"p{i}" for i in range(1, 31)],
                      "ep_16": [4.0] * 15 + [2.0] * 15})
    P.loc[P["element"] == 13, "ep_16"] = 8.0  # the default captain
    P.loc[P["element"] == 14, "ep_16"] = 5.0  # the next best
    # A clear second-best, so he starts on merit rather than on a tie.
    P.loc[P["element"] == 14, "ep_16"] = 6.0
    pts = np.repeat(P["ep_16"].to_numpy()[:, None], 400, axis=1) + rng.normal(0, 3, (30, 400))
    return P, {16: SimpleNamespace(points=pts, players=P)}


def _compare(monkeypatch, squad, new, rival, hit=0):
    P, projs = _world()
    monkeypatch.setattr(RV.LG, "rivals_best_response", lambda _P, sq, _e, **_k: sq)
    return RV.compare_rivals(projs, P, squad, new, hit, [rival], {rival.entry: 1},
                             {rival.entry: []}, 16, 6)[0]


def test_identical_squads_have_no_edge(monkeypatch):
    sq = list(range(1, 16))
    v = _compare(monkeypatch, sq, sq, _manager(2, sq))
    assert v.edge_plan == 0.0
    assert v.theirs == [] and v.yours == []
    assert len(v.shared) == 11


def test_hit_comes_off_the_plan_only(monkeypatch):
    sq = list(range(1, 16))
    v = _compare(monkeypatch, sq, sq, _manager(2, sq), hit=4)
    assert v.edge_now == 0.0
    assert v.edge_plan == pytest.approx(-4.0)


def test_better_squad_has_the_edge(monkeypatch):
    a, b = list(range(1, 16)), list(range(16, 31))
    v = _compare(monkeypatch, b, a, _manager(2, b))
    assert v.edge_now == 0.0 and v.edge_plan > 20
    assert set(v.yours) <= set(a) and set(v.theirs) <= set(b)


def test_bold_captain_is_one_the_target_does_not_own():
    P, projs = _world()
    mine = list(range(1, 16))
    target = _manager(2, [p for p in mine if p != 14] + [29])
    bold = RV.bold_captain(projs, P, mine, target, 13, 16)
    assert bold["pick"] == 14
    assert bold["cost"] > 0  # captaining down from the top projection costs points


def test_no_bold_captain_when_the_default_is_already_a_differential():
    P, projs = _world()
    assert RV.bold_captain(projs, P, list(range(1, 16)), _manager(2, range(16, 31)),
                           13, 16) is None
