"""Liquidity membership is redone from dollar volume, not a frozen list."""

import numpy as np
import pandas as pd

from backtest_system.alpha.universes import UniverseError, liquidity_mask, resolve_universe, universe_size


def test_monthly_top_name_follows_dollar_volume():
    dates = pd.bdate_range("2020-01-01", "2020-03-31")
    dollar = np.full((len(dates), 3), 10.0)
    february = np.asarray(dates >= "2020-02-01")
    dollar[february, 1] = 1000.0
    dollar[~february, 0] = 100.0
    mask = liquidity_mask(dollar, dates, n=1, frequency="M")

    january = dates[dates <= "2020-01-31"]
    jan_end = dates.get_loc(january[-1])
    assert not mask[:jan_end].any()
    assert mask[jan_end, 0]
    assert not mask[jan_end, 1]

    feb_first = dates.get_loc(dates[dates >= "2020-02-01"][0])
    assert mask[feb_first, 0]
    assert not mask[feb_first, 1]

    feb_end = dates.get_loc(dates[dates <= "2020-02-28"][-1])
    assert mask[feb_end, 1]
    assert not mask[feb_end, 0]


def test_quarterly_rank_holds_through_the_quarter():
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    dollar = np.tile(np.array([5.0, 1.0]), (len(dates), 1))
    mask = liquidity_mask(dollar, dates, n=1, frequency="Q", window=5)
    march = dates.get_loc(dates[dates <= "2020-03-31"][-1])
    april = dates.get_loc(dates[dates >= "2020-04-01"][0])
    assert mask[march, 0]
    assert mask[april, 0]
    assert not mask[april, 1]


def test_listed_symbols_skip_the_liquidity_cut():
    rows, top_n = resolve_universe("us", "top500", ["AAPL", "NOPE"])
    assert top_n is None
    assert [row[0] for row in rows] == ["AAPL", "NOPE"]
    assert universe_size("us", "top30") == 30
    try:
        universe_size("us", "nope")
    except UniverseError:
        return
    raise AssertionError("unknown universe should fail")
