"""Parser, including the ten stored formulas and the command-line example."""

import numpy as np
import pandas as pd

from backtest_system.alpha.examples import EXAMPLES
from backtest_system.alpha.panel import Panel
from backtest_system.alpha.parser import Call, ExpressionError, Unary, evaluate, parse


def _panel(rows=80, cols=4):
    rng = np.random.default_rng(7)
    shock = rng.normal(0.0004, 0.02, size=(rows, cols))
    close = 50.0 * np.exp(np.cumsum(shock, axis=0))
    noise = rng.normal(0.0, 0.004, size=close.shape)
    opened = close * (1.0 + noise)
    high = np.maximum(opened, close) * (1.0 + rng.uniform(0.0, 0.01, size=close.shape))
    low = np.minimum(opened, close) * (1.0 - rng.uniform(0.0, 0.01, size=close.shape))
    volume = rng.lognormal(mean=12.0, sigma=0.35, size=close.shape)
    dates = pd.bdate_range("2018-01-01", periods=rows)
    names = [f"S{i}" for i in range(cols)]
    groups = {
        "sector": np.array(["Tech", "Tech", "Bank", "Energy"])[:cols],
        "industry": np.array(["Software", "Hardware", "Banks", "Oil"])[:cols],
        "subindustry": np.array(["Software", "Hardware", "Banks", "Oil"])[:cols],
    }
    return Panel.build(
        close,
        open_=opened,
        high=high,
        low=low,
        volume=volume,
        groups=groups,
        names=names,
        dates=dates,
    )


def test_cli_example_parses_as_a_negated_call():
    node = parse("rank(-ts_delta(close,5))")
    assert isinstance(node, Call)
    assert node.name == "rank"
    assert isinstance(node.args[0], Unary)
    assert node.args[0].op == "-"


def test_numbers_with_a_leading_or_trailing_dot():
    panel = _panel(rows=5, cols=2)
    out = evaluate("((close - open) / ((high - low) + .001))", panel)
    assert out.shape == panel.close.shape
    assert np.isfinite(out[-1]).all()
    squared = evaluate("signed_power(close, 2.)", panel)
    np.testing.assert_allclose(squared[-1], panel.close[-1] ** 2)


def test_ten_formulas_evaluate():
    panel = _panel()
    for example in EXAMPLES:
        values = evaluate(example.expression, panel)
        assert values.shape == panel.close.shape
        # A flat window makes correlation undefined. The tail should still be mostly finite.
        assert np.isfinite(values[-10:]).mean() > 0.9, example.number


def test_unknown_name_and_operator():
    panel = _panel(rows=5, cols=2)
    try:
        evaluate("rank(not_a_field)", panel)
    except ExpressionError as exc:
        assert "not_a_field" in str(exc)
    else:
        raise AssertionError("missing field should fail")
    try:
        parse("nope(close)")
    except ExpressionError as exc:
        assert "nope" in str(exc)
    else:
        raise AssertionError("missing operator should fail")


def test_group_neutralize_inside_the_expression():
    panel = _panel(rows=6, cols=4)
    values = evaluate("group_neutralize(close, industry)", panel)
    labels = panel.groups["industry"]
    last = values[-1]
    for lab in set(labels.tolist()):
        block = last[labels == lab]
        assert abs(np.nansum(block)) < 1e-8
