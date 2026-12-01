"""Source lists and a liquidity cut that moves with the data.

US names come from the current S&P 500 table. Taiwan names come from the
current TWSE listed-company file. Both are cached on disk. A top-N
universe then keeps the N names with the highest 20-day average dollar
volume, and that ranking is redone at each month-end or quarter-end.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_TWSE_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
_USER_AGENT = "Mozilla/5.0 (compatible; backtest-system/1.0)"
_MAX_AGE_SECONDS = 7 * 24 * 3600
_RANK_WINDOW = 20

# TWSE 產業別代碼.
_TW_INDUSTRY = {
    "01": "水泥",
    "02": "食品",
    "03": "塑膠",
    "04": "紡織纖維",
    "05": "電機機械",
    "06": "電器電纜",
    "08": "玻璃陶瓷",
    "09": "造紙",
    "10": "鋼鐵",
    "11": "橡膠",
    "12": "汽車",
    "14": "建材營造",
    "15": "航運",
    "16": "觀光餐旅",
    "17": "金融保險",
    "18": "貿易百貨",
    "20": "其他",
    "21": "化學",
    "22": "生技醫療",
    "23": "油電燃氣",
    "24": "半導體",
    "25": "電腦及週邊",
    "26": "光電",
    "27": "通信網路",
    "28": "電子零組件",
    "29": "電子通路",
    "30": "資訊服務",
    "31": "其他電子",
    "32": "文化創意",
    "33": "農業科技",
    "34": "電子商務",
    "35": "綠能環保",
    "36": "數位雲端",
    "37": "運動休閒",
    "38": "居家生活",
    "91": "其他",
}
_TW_ELECTRONICS = {"24", "25", "26", "27", "28", "29", "30", "31", "35", "36"}

_COUNTS = {
    "top30": 30,
    "top50": 50,
    "top100": 100,
    "top500": 500,
    "tw50": 50,
    "tw150": 150,
    "tw200": 200,
    "tw": 200,
}


class UniverseError(ValueError):
    """The region, the universe name, or the constituent list is unusable."""


def universe_size(region: str, universe: str) -> int:
    region_key = _region(region)
    name = universe.strip().lower()
    if name == "liquid":
        return 200 if region_key == "tw" else 500
    if name not in _COUNTS:
        known = ", ".join(sorted([* _COUNTS, "liquid"]))
        raise UniverseError(f"unknown universe {universe!r}. Expected one of: {known}.")
    return _COUNTS[name]


def resolve_universe(region: str, universe: str, symbols: list[str] | None = None):
    """Source rows and how many liquid names to keep.

    The second value is None when the caller already listed the names
    (or pointed at a CSV). Those rows are the universe on every day.
    """
    region_key = _region(region)
    if symbols:
        rows = []
        for raw in symbols:
            symbol = _clean_symbol(raw, region_key if raw.strip().upper().endswith((".TW", ".TWO")) else None)
            if not symbol:
                continue
            rows.append(_row_for_symbol(symbol))
        if not rows:
            raise UniverseError("symbol list is empty")
        return rows, None

    custom = _read_csv(region_key, universe)
    if custom is not None:
        return custom, None

    return load_constituents(region_key), universe_size(region_key, universe)


def currency_for(region: str) -> str:
    return "TWD" if _region(region) == "tw" else "USD"


def load_constituents(region: str) -> list[tuple[str, str, str, str]]:
    """Current constituents, from the local cache when it is still fresh."""
    region_key = _region(region)
    path = _cache_path(region_key)
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < _MAX_AGE_SECONDS
    if fresh:
        return _read_constituent_file(path)
    try:
        rows = _fetch_constituents(region_key)
    except Exception as exc:
        if path.exists():
            return _read_constituent_file(path)
        raise UniverseError(f"讀不到成分股名單 ({region_key})") from exc
    if len(rows) < 30:
        if path.exists():
            return _read_constituent_file(path)
        raise UniverseError(f"成分股名單太短 ({region_key})")
    _write_constituents(path, rows)
    return rows


def parse_sp500_frame(frame: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    columns = {str(c).strip().lower(): c for c in frame.columns}
    symbol_col = columns.get("symbol")
    sector_col = columns.get("gics sector")
    industry_col = columns.get("gics sub-industry")
    if symbol_col is None:
        raise UniverseError("S&P 500 table has no Symbol column")
    rows = []
    seen = set()
    for _, rec in frame.iterrows():
        symbol = _yahoo_us(rec[symbol_col])
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        sector = _text(rec[sector_col]) if sector_col is not None else "Unclassified"
        industry = _text(rec[industry_col]) if industry_col is not None else sector
        rows.append((symbol, sector, industry, industry))
    return rows


def parse_twse_payload(payload) -> list[tuple[str, str, str, str]]:
    rows = []
    seen = set()
    for rec in payload:
        code = str(rec.get("公司代號", "")).strip()
        if not (code.isdigit() and len(code) == 4):
            continue
        symbol = f"{code}.TW"
        if symbol in seen:
            continue
        seen.add(symbol)
        industry_code = str(rec.get("產業別", "")).strip()
        industry = _TW_INDUSTRY.get(industry_code, "其他")
        sector = "電子" if industry_code in _TW_ELECTRONICS else ("金融" if industry_code == "17" else "其他")
        rows.append((symbol, sector, industry, industry))
    return rows


def liquidity_mask(dollar_volume, dates, n: int, frequency: str = "M", window: int = _RANK_WINDOW) -> np.ndarray:
    """True on the days a name is inside that period's top N.

    The rank uses the 20-day average dollar volume known at the close of
    the last session of the month or quarter, and that set is kept until
    the next rebalance close.
    """
    dollar = np.asarray(dollar_volume, dtype=float)
    if dollar.ndim != 2:
        raise UniverseError("dollar volume must be a date by instrument matrix")
    index = _naive_index(dates)
    if len(index) != dollar.shape[0]:
        raise UniverseError("dates and dollar volume have different lengths")
    mask = np.zeros(dollar.shape, dtype=bool)
    count = int(n)
    if count < 1 or len(index) == 0:
        return mask
    adv = _rolling_mean(dollar, int(window))
    periods = index.to_period(_frequency(frequency))
    rebalance = set(pd.Series(np.arange(len(index)), index=periods).groupby(level=0).max().tolist())
    current = None
    for i in range(len(index)):
        if i in rebalance:
            current = _top(adv[i], count)
        if current is not None:
            mask[i] = current
    return mask


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    if window < 1 or values.shape[0] < window:
        return out
    view = sliding_window_view(values, window_shape=window, axis=0)
    finite = np.isfinite(view)
    filled = np.where(finite, view, 0.0)
    mean = filled.sum(axis=-1) / window
    out[window - 1 :] = np.where(finite.all(axis=-1), mean, np.nan)
    return out


def _top(scores: np.ndarray, n: int) -> np.ndarray:
    finite = np.isfinite(scores)
    chosen = np.zeros(scores.shape, dtype=bool)
    if not finite.any():
        return chosen
    rank_key = np.where(finite, scores, -np.inf)
    order = np.argsort(-rank_key, kind="mergesort")
    take = order[: min(n, int(finite.sum()))]
    chosen[take] = True
    chosen &= finite
    return chosen


def _fetch_constituents(region: str):
    if region == "us":
        html = _http_text(_SP500_URL)
        tables = pd.read_html(io.StringIO(html))
        if not tables:
            raise UniverseError("S&P 500 page has no table")
        return parse_sp500_frame(tables[0])
    payload = json.loads(_http_text(_TWSE_URL))
    return parse_twse_payload(payload)


def _http_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def _cache_path(region: str) -> Path:
    root = os.environ.get("BACKTEST_DATA_CACHE_DIR", "data_cache")
    return Path(root) / "universes" / f"{region}_constituents.csv"


def _read_constituent_file(path: Path):
    frame = pd.read_csv(path)
    return _rows_from_frame(frame, path)


def _write_constituents(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["symbol", "sector", "industry", "subindustry"])
    frame.to_csv(path, index=False)


def _read_csv(region: str, universe: str):
    root = Path(__file__).resolve().parents[3]
    path = root / "data" / "universes" / f"{region}_{universe.strip().lower()}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return _rows_from_frame(frame, path)


def _rows_from_frame(frame: pd.DataFrame, path: Path):
    columns = {str(c).lower(): c for c in frame.columns}
    if "symbol" not in columns:
        raise UniverseError(f"{path} needs a symbol column")
    rows = []
    for _, rec in frame.iterrows():
        symbol = _clean_symbol(str(rec[columns["symbol"]]))
        if not symbol or symbol == "NAN":
            continue
        sector = _cell(rec, columns, "sector")
        industry = _cell(rec, columns, "industry")
        sub = _cell(rec, columns, "subindustry") or industry
        rows.append((symbol, sector, industry, sub))
    if not rows:
        raise UniverseError(f"{path} has no symbols")
    return rows


def _row_for_symbol(symbol: str):
    for region in ("us", "tw"):
        path = _cache_path(region)
        if not path.exists():
            continue
        for row in _read_constituent_file(path):
            if row[0] == symbol:
                return row
    return symbol, "Unclassified", "Unclassified", "Unclassified"


def _region(region: str) -> str:
    key = region.strip().lower()
    if key not in {"us", "tw"}:
        raise UniverseError(f"region must be us or tw, got {region!r}")
    return key


def _frequency(value: str) -> str:
    key = str(value).strip().upper()
    if key in {"M", "MONTH", "MONTHLY"}:
        return "M"
    if key in {"Q", "QUARTER", "QUARTERLY"}:
        return "Q"
    raise UniverseError("rank frequency must be M or Q")


def _clean_symbol(symbol: str, region: str | None = None) -> str:
    text = symbol.strip().upper()
    if text.endswith(".TW") or text.endswith(".TWO"):
        head, _dot, tail = text.rpartition(".")
        return f"{head}.{tail}"
    if region == "tw" and text.isdigit():
        return f"{text}.TW"
    return _yahoo_us(text)


def _yahoo_us(symbol) -> str:
    text = str(symbol).strip().upper().replace(".", "-")
    if text in {"", "NAN", "NONE"}:
        return ""
    return text


def _text(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unclassified"
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "Unclassified"
    return text


def _cell(rec, columns, name: str) -> str:
    if name not in columns:
        return "Unclassified"
    return _text(rec[columns[name]])


def _naive_index(values) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if index.tz is not None:
        index = pd.DatetimeIndex(index.strftime("%Y-%m-%d"))
    return index.normalize()
