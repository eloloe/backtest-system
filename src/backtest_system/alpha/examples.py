"""Ten formulas from Kakushadze's 2015 catalog, written in this engine's language.

The expressions are the formulas themselves. The notes are ours: a short
reading of what the algebra is looking at, not a description copied from
the paper. ``vwap`` here is (high + low + close) / 3.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    number: int
    expression: str
    note: str


EXAMPLES: tuple[Example, ...] = (
    Example(
        1,
        "rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5",
        "On down days the input is recent return noise; otherwise it is the close. Rank how recently that series peaked.",
    ),
    Example(
        2,
        "-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6)",
        "Short-window disagreement between a volume-change rank and an open-to-close rank.",
    ),
    Example(
        3,
        "-1 * correlation(rank(open), rank(volume), 10)",
        "Fade names whose open and volume have been moving together.",
    ),
    Example(
        4,
        "-1 * Ts_Rank(rank(low), 9)",
        "A low that ranks high versus other names, then high versus its own recent lows.",
    ),
    Example(
        5,
        "rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap))))",
        "Open versus a short average of typical price, scaled by how far the close sits from that price.",
    ),
    Example(
        6,
        "-1 * correlation(open, volume, 10)",
        "Same open-and-volume idea as 3, without the cross-sectional rank.",
    ),
    Example(
        7,
        "((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1 * 1))",
        "On a heavy-volume day, fade a close that has been drifting one way. Quiet days stay short a unit.",
    ),
    Example(
        8,
        "-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10)))",
        "Recent opens times recent returns, compared with the same product ten sessions earlier.",
    ),
    Example(
        12,
        "(sign(delta(volume, 1)) * (-1 * delta(close, 1)))",
        "Volume up with a down close, or volume down with an up close.",
    ),
    Example(
        101,
        "((close - open) / ((high - low) + .001))",
        "Where the close finished inside the day's range. Delay 1 means this earns the next session.",
    ),
)


def by_number(number: int) -> Example:
    for example in EXAMPLES:
        if example.number == number:
            return example
    known = ", ".join(str(example.number) for example in EXAMPLES)
    raise KeyError(f"no stored example {number}. Have: {known}")
