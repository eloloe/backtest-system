"""A small expression language for cross-sectional alphas.

The useful shape is ``rank(ts_delta(close, 5))``. Calls, arithmetic,
comparisons, and ``cond ? a : b`` are enough for the formulaic examples.
Names are case-insensitive. A bare name is a field (``close``, ``adv20``)
or a group (``industry``). A name followed by parentheses is an operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backtest_system.alpha.ops_cs import (
    absolute,
    add,
    div,
    group_neutralize,
    group_rank,
    if_else,
    logarithm,
    maximum,
    minimum,
    mul,
    normalize,
    rank,
    scale,
    sign,
    signed_power,
    sub,
    winsorize,
    zscore,
)
from backtest_system.alpha.ops_ts import (
    ts_argmax,
    ts_argmin,
    ts_corr,
    ts_covariance,
    ts_decay_linear,
    ts_delay,
    ts_delta,
    ts_max,
    ts_mean,
    ts_min,
    ts_product,
    ts_rank,
    ts_std_dev,
    ts_sum,
    ts_zscore,
)


class ExpressionError(ValueError):
    """The expression could not be parsed or evaluated."""


_ALIASES = {
    "stddev": "ts_std_dev",
    "ts_stddev": "ts_std_dev",
    "std": "ts_std_dev",
    "delta": "ts_delta",
    "delay": "ts_delay",
    "correlation": "ts_corr",
    "corr": "ts_corr",
    "covariance": "ts_covariance",
    "decay_linear": "ts_decay_linear",
    "signedpower": "signed_power",
    "sum": "ts_sum",
    "product": "ts_product",
    "indneutralize": "group_neutralize",
    "ts_argmin": "ts_argmin",
    "ts_argmax": "ts_argmax",
}


def canonical(name: str) -> str:
    key = name.strip().lower()
    return _ALIASES.get(key, key)


@dataclass
class Number:
    value: float


@dataclass
class Name:
    value: str


@dataclass
class Unary:
    op: str
    child: object


@dataclass
class Binary:
    op: str
    left: object
    right: object


@dataclass
class Ternary:
    cond: object
    yes: object
    no: object


@dataclass
class Call:
    name: str
    args: list


class GroupLabels:
    """A group vector carried through evaluation, not a numeric field."""

    def __init__(self, labels: np.ndarray):
        self.labels = np.asarray(labels)


def parse(source: str):
    return _Recursive(source).parse()


def evaluate(source: str, panel) -> np.ndarray:
    node = parse(source)
    ctx = _Context(panel)
    value = _eval(node, ctx)
    if isinstance(value, GroupLabels):
        raise ExpressionError("the expression evaluated to a group, not a number")
    array = np.asarray(value, dtype=float)
    if array.shape != ctx.shape:
        try:
            array = np.broadcast_to(array, ctx.shape).astype(float, copy=True)
        except ValueError as exc:
            raise ExpressionError(
                f"result shape {array.shape} does not match the panel {ctx.shape}"
            ) from exc
    return array


class _Context:
    def __init__(self, panel):
        self.fields = panel.fields
        self.groups = panel.groups
        self.shape = panel.close.shape


class _Recursive:
    def __init__(self, source: str):
        self.source = source
        self.tokens = _tokenize(source)
        self.i = 0

    def parse(self):
        if not self.source.strip():
            raise ExpressionError("expression is empty")
        node = self._expr()
        if self._peek().kind != "eof":
            tok = self._peek()
            raise ExpressionError(f"unexpected {tok.text!r} near the end of the expression")
        return node

    def _expr(self):
        node = self._comparison()
        if self._peek().text == "?":
            self._next()
            yes = self._expr()
            self._expect(":")
            no = self._expr()
            return Ternary(node, yes, no)
        return node

    def _comparison(self):
        node = self._sum()
        while self._peek().text in {"<", ">", "<=", ">=", "==", "!="}:
            op = self._next().text
            node = Binary(op, node, self._sum())
        return node

    def _sum(self):
        node = self._term()
        while self._peek().text in {"+", "-"}:
            op = self._next().text
            node = Binary(op, node, self._term())
        return node

    def _term(self):
        node = self._unary()
        while self._peek().text in {"*", "/"}:
            op = self._next().text
            node = Binary(op, node, self._unary())
        return node

    def _unary(self):
        if self._peek().text in {"+", "-"}:
            op = self._next().text
            return Unary(op, self._unary())
        return self._primary()

    def _primary(self):
        tok = self._peek()
        if tok.kind == "num":
            self._next()
            return Number(float(tok.text))
        if tok.kind == "name":
            self._next()
            if self._peek().text == "(":
                return self._call(tok.text)
            return Name(tok.text.lower())
        if tok.text == "(":
            self._next()
            node = self._expr()
            self._expect(")")
            return node
        if tok.kind == "eof":
            raise ExpressionError("expression ended early")
        raise ExpressionError(f"unexpected {tok.text!r}")

    def _call(self, raw_name: str):
        name = canonical(raw_name)
        if name not in _FUNCTIONS:
            raise ExpressionError(f"unknown operator {raw_name}")
        self._expect("(")
        args = []
        if self._peek().text != ")":
            while True:
                args.append(self._expr())
                if self._peek().text == ",":
                    self._next()
                    continue
                break
        self._expect(")")
        return Call(name, args)

    def _peek(self):
        return self.tokens[self.i]

    def _next(self):
        tok = self.tokens[self.i]
        if tok.kind != "eof":
            self.i += 1
        return tok

    def _expect(self, text: str):
        tok = self._peek()
        if tok.text != text:
            raise ExpressionError(f"expected {text!r}, found {tok.text!r}")
        return self._next()


@dataclass
class _Token:
    kind: str
    text: str


def _tokenize(source: str) -> list[_Token]:
    tokens = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start = i
            i = _scan_number(source, i)
            tokens.append(_Token("num", source[start:i]))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(_Token("name", source[start:i]))
            continue
        two = source[i : i + 2]
        if two in {"<=", ">=", "==", "!="}:
            tokens.append(_Token("op", two))
            i += 2
            continue
        if ch in "+-*/(),?:<>":
            tokens.append(_Token("op", ch))
            i += 1
            continue
        raise ExpressionError(f"unexpected character {ch!r}")
    tokens.append(_Token("eof", ""))
    return tokens


def _scan_number(source: str, i: int) -> int:
    n = len(source)
    if source[i] == ".":
        i += 1
    while i < n and source[i].isdigit():
        i += 1
    if i < n and source[i] == ".":
        i += 1
        while i < n and source[i].isdigit():
            i += 1
    if i < n and source[i] in {"e", "E"}:
        j = i + 1
        if j < n and source[j] in {"+", "-"}:
            j += 1
        if j < n and source[j].isdigit():
            i = j + 1
            while i < n and source[i].isdigit():
                i += 1
    return i


def _eval(node, ctx: _Context):
    if isinstance(node, Number):
        return node.value
    if isinstance(node, Name):
        return _lookup(node.value, ctx)
    if isinstance(node, Unary):
        value = _number(_eval(node.child, ctx), ctx.shape)
        if node.op == "+":
            return value
        return -value
    if isinstance(node, Binary):
        if node.op in {"<", ">", "<=", ">=", "==", "!="}:
            return _compare(node.op, _eval(node.left, ctx), _eval(node.right, ctx), ctx)
        left = _number(_eval(node.left, ctx), ctx.shape)
        right = _number(_eval(node.right, ctx), ctx.shape)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            with np.errstate(divide="ignore", invalid="ignore"):
                return left / right
        raise ExpressionError(f"unknown operator {node.op}")
    if isinstance(node, Ternary):
        return if_else(
            _number(_eval(node.cond, ctx), ctx.shape),
            _number(_eval(node.yes, ctx), ctx.shape),
            _number(_eval(node.no, ctx), ctx.shape),
        )
    if isinstance(node, Call):
        return _call(node, ctx)
    raise ExpressionError("cannot evaluate this expression")


def _lookup(name: str, ctx: _Context):
    key = name.lower()
    if key in ctx.fields:
        return ctx.fields[key]
    if key in ctx.groups:
        return GroupLabels(ctx.groups[key])
    known = ", ".join(sorted(ctx.fields))
    raise ExpressionError(f"unknown name {name!r}. Fields here: {known}")


def _number(value, shape):
    if isinstance(value, GroupLabels):
        raise ExpressionError("a group name was used where a number was expected")
    if np.isscalar(value):
        return np.full(shape, float(value))
    array = np.asarray(value, dtype=float)
    if array.shape == shape:
        return array
    if array.ndim == 0 or array.size == 1:
        return np.full(shape, float(array.reshape(-1)[0]))
    try:
        return np.broadcast_to(array, shape).astype(float, copy=True)
    except ValueError as exc:
        raise ExpressionError(f"shape {array.shape} does not fit the panel {shape}") from exc


def _compare(op, left, right, ctx):
    a = _number(left, ctx.shape)
    b = _number(right, ctx.shape)
    if op == "<":
        flag = a < b
    elif op == ">":
        flag = a > b
    elif op == "<=":
        flag = a <= b
    elif op == ">=":
        flag = a >= b
    elif op == "==":
        flag = a == b
    else:
        flag = a != b
    out = np.where(flag, 1.0, 0.0)
    return np.where(np.isfinite(a) & np.isfinite(b), out, np.nan)


def _call(node: Call, ctx: _Context):
    fn = _FUNCTIONS[node.name]
    args = [_eval(arg, ctx) for arg in node.args]
    try:
        return fn(args, ctx)
    except ValueError as exc:
        raise ExpressionError(str(exc)) from exc


def _need(args, count, name):
    if len(args) != count:
        raise ExpressionError(f"{name} expects {count} argument(s), got {len(args)}")


def _scalar(value, what: str) -> float:
    if isinstance(value, GroupLabels):
        raise ExpressionError(f"{what} must be a number, not a group")
    array = np.asarray(value, dtype=float)
    if array.size != 1 or not np.isfinite(array.reshape(-1)[0]):
        raise ExpressionError(f"{what} must be a single finite number")
    return float(array.reshape(-1)[0])


def _labels(value, ctx: _Context) -> np.ndarray:
    if isinstance(value, GroupLabels):
        return value.labels
    array = np.asarray(value)
    if array.shape == (ctx.shape[1],):
        return array
    raise ExpressionError("this operator needs a group name, such as industry")


def _fn_rank(args, ctx):
    _need(args, 1, "rank")
    return rank(_number(args[0], ctx.shape))


def _fn_zscore(args, ctx):
    _need(args, 1, "zscore")
    return zscore(_number(args[0], ctx.shape))


def _fn_scale(args, ctx):
    if len(args) not in (1, 2):
        raise ExpressionError("scale expects the field and an optional gross")
    gross = 1.0 if len(args) == 1 else _scalar(args[1], "scale target")
    return scale(_number(args[0], ctx.shape), gross)


def _fn_normalize(args, ctx):
    _need(args, 1, "normalize")
    return normalize(_number(args[0], ctx.shape))


def _fn_winsorize(args, ctx):
    if len(args) not in (1, 2):
        raise ExpressionError("winsorize expects the field and an optional width")
    width = 4.0 if len(args) == 1 else _scalar(args[1], "winsorize width")
    return winsorize(_number(args[0], ctx.shape), width)


def _fn_group_neutralize(args, ctx):
    _need(args, 2, "group_neutralize")
    return group_neutralize(_number(args[0], ctx.shape), _labels(args[1], ctx))


def _fn_group_rank(args, ctx):
    _need(args, 2, "group_rank")
    return group_rank(_number(args[0], ctx.shape), _labels(args[1], ctx))


def _fn_abs(args, ctx):
    _need(args, 1, "abs")
    return absolute(_number(args[0], ctx.shape))


def _fn_log(args, ctx):
    _need(args, 1, "log")
    return logarithm(_number(args[0], ctx.shape))


def _fn_sign(args, ctx):
    _need(args, 1, "sign")
    return sign(_number(args[0], ctx.shape))


def _fn_signed_power(args, ctx):
    _need(args, 2, "signed_power")
    return signed_power(_number(args[0], ctx.shape), _scalar(args[1], "power"))


def _fn_min(args, ctx):
    _need(args, 2, "min")
    return minimum(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _fn_max(args, ctx):
    _need(args, 2, "max")
    return maximum(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _fn_if(args, ctx):
    _need(args, 3, "if_else")
    return if_else(
        _number(args[0], ctx.shape),
        _number(args[1], ctx.shape),
        _number(args[2], ctx.shape),
    )


def _fn_add(args, ctx):
    _need(args, 2, "add")
    return add(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _fn_sub(args, ctx):
    _need(args, 2, "sub")
    return sub(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _fn_mul(args, ctx):
    _need(args, 2, "mul")
    return mul(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _fn_div(args, ctx):
    _need(args, 2, "div")
    return div(_number(args[0], ctx.shape), _number(args[1], ctx.shape))


def _ts1(fn):
    def run(args, ctx):
        _need(args, 2, fn.__name__)
        return fn(_number(args[0], ctx.shape), _scalar(args[1], "window"))

    return run


def _ts2(fn):
    def run(args, ctx):
        _need(args, 3, fn.__name__)
        return fn(
            _number(args[0], ctx.shape),
            _number(args[1], ctx.shape),
            _scalar(args[2], "window"),
        )

    return run


def _fn_adv(args, ctx):
    _need(args, 1, "adv")
    dollar = ctx.fields.get("dollar_volume")
    if dollar is None:
        raise ExpressionError("adv needs close and volume on the panel")
    return ts_mean(dollar, _scalar(args[0], "window"))


def _fn_returns(args, ctx):
    _need(args, 1, "returns")
    series = _number(args[0], ctx.shape)
    return series / ts_delay(series, 1) - 1.0


_FUNCTIONS = {
    "rank": _fn_rank,
    "zscore": _fn_zscore,
    "scale": _fn_scale,
    "normalize": _fn_normalize,
    "winsorize": _fn_winsorize,
    "group_neutralize": _fn_group_neutralize,
    "group_rank": _fn_group_rank,
    "abs": _fn_abs,
    "log": _fn_log,
    "sign": _fn_sign,
    "signed_power": _fn_signed_power,
    "min": _fn_min,
    "max": _fn_max,
    "if_else": _fn_if,
    "add": _fn_add,
    "sub": _fn_sub,
    "mul": _fn_mul,
    "div": _fn_div,
    "ts_mean": _ts1(ts_mean),
    "ts_std_dev": _ts1(ts_std_dev),
    "ts_delta": _ts1(ts_delta),
    "ts_delay": _ts1(ts_delay),
    "ts_rank": _ts1(ts_rank),
    "ts_sum": _ts1(ts_sum),
    "ts_product": _ts1(ts_product),
    "ts_corr": _ts2(ts_corr),
    "ts_covariance": _ts2(ts_covariance),
    "ts_zscore": _ts1(ts_zscore),
    "ts_decay_linear": _ts1(ts_decay_linear),
    "ts_min": _ts1(ts_min),
    "ts_max": _ts1(ts_max),
    "ts_argmax": _ts1(ts_argmax),
    "ts_argmin": _ts1(ts_argmin),
    "adv": _fn_adv,
    "returns": _fn_returns,
}
