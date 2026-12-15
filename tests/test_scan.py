"""Plan choice and page layout for the deep scan."""
import pandas as pd

from fpl.scan import HIT_MARGIN, _after_transfers, choose_plan
from fpl.serve import render


def test_free_transfer_is_used_when_it_gains():
    assert choose_plan({"roll": (0.0, 0), "one": (3.0, 0)}) == "one"


def test_hit_must_clear_the_margin_after_paying_for_itself():
    plans = {"one": (13.0, 0), "two": (13.0 + HIT_MARGIN - 0.1, 1)}
    assert choose_plan(plans) == "one"
    plans["two"] = (13.0 + HIT_MARGIN + 0.1, 1)
    assert choose_plan(plans) == "two"


def test_each_extra_hit_needs_its_own_margin():
    plans = {"one": (10.0, 0), "three": (10.0 + 1.5 * HIT_MARGIN, 2)}
    assert choose_plan(plans) == "one"


def test_scan_page_gets_actions_and_report_tabs():
    html = render("# Title\n\nintro\n\n# Actions\n\ndo this\n\n# Report\n\nwhy")
    assert 'data-tab="actions"' in html and 'data-tab="report"' in html
    assert 'id="part-actions" data-part="actions">' in html
    assert 'id="part-report" data-part="report" hidden>' in html


def test_single_heading_report_has_no_tabs():
    assert "tabs" not in render("# Title\n\n## Section\n\ntext")


def test_bought_players_keep_their_value_after_transfers():
    """A new signing priced at zero starves the Free Hit of its budget."""
    P = pd.DataFrame({"element": [1, 2, 3], "now_cost": [5.0, 7.1, 6.4]})
    sell, bank = _after_transfers(P, [1, 2], [1, 3], {1: 49, 2: 70}, 15)
    assert sell == {1: 49, 3: 64}
    assert bank == 21
    assert bank + sum(sell.values()) == 15 + 49 + 70  # nothing created or lost
