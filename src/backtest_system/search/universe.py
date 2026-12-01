"""Search universe, tradability flags, and a Parquet price cache.

Individual Taiwan stocks stay in the grid when a caller asks for them.
Reports mark them untradable. Taiwan ETFs, Taiwan futures, and US names
are tradable. Crypto is research-only. The loader does not drop a name
because of that flag.

A failed download does not mix live bars with invented ones. The whole
panel becomes the fixed-seed synthetic set and is labeled ``SYNTHETIC``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_system.engine.costs import detect_market
from backtest_system.providers.base import DataProviderConfigError

SYNTHETIC = "SYNTHETIC"
_SEED = 20260315


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    market: str
    kind: str
    tradable: bool
    research_only: bool
    note: str
    commission_bps: float | None = None
    slippage_bps: float | None = None

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "market": self.market,
            "kind": self.kind,
            "tradable": self.tradable,
            "research_only": self.research_only,
            "note": self.note,
            "commission_bps": self.commission_bps,
            "slippage_bps": self.slippage_bps,
        }


# Twelve names. The product with the full parameter grid is past a million trials.
DEFAULT_UNIVERSE: tuple[AssetSpec, ...] = (
    AssetSpec("SPY", "US", "us_etf", True, False, "美股 ETF"),
    AssetSpec("QQQ", "US", "us_etf", True, False, "美股 ETF"),
    AssetSpec("IWM", "US", "us_etf", True, False, "美股 ETF"),
    AssetSpec("TLT", "US", "us_etf", True, False, "美股 ETF"),
    AssetSpec("AAPL", "US", "us_stock", True, False, "美股"),
    AssetSpec("MSFT", "US", "us_stock", True, False, "美股"),
    AssetSpec("0050.TW", "TW", "tw_etf", True, False, "台股 ETF，可交易"),
    AssetSpec("0056.TW", "TW", "tw_etf", True, False, "台股 ETF，可交易"),
    AssetSpec(
        "^TWII",
        "FUTURES",
        "tw_futures_proxy",
        True,
        False,
        "加權股價指數，當作台指期的價格代理。費用走期貨費率，乘數是 1，不是一口 200 點的保證金模型。",
        1.0,
        1.0,
    ),
    AssetSpec("2330.TW", "TW", "tw_stock", False, False, "台股個股。Leo 不能交易個股，只留在研究宇宙裡。"),
    AssetSpec("BTC-USD", "US", "crypto", False, True, "加密貨幣，只做研究", 10.0, 10.0),
    AssetSpec("ETH-USD", "US", "crypto", False, True, "加密貨幣，只做研究", 10.0, 10.0),
)

QUICK_SYMBOLS: tuple[str, ...] = ("SPY", "0050.TW", "^TWII", "2330.TW", "BTC-USD")

_BY_SYMBOL = {spec.symbol.upper(): spec for spec in DEFAULT_UNIVERSE}


@dataclass
class PricePanel:
    frames: dict[str, pd.DataFrame]
    specs: tuple[AssetSpec, ...]
    source: str
    synthetic: bool
    reason: str
    fingerprint: str

    def spec_for(self, symbol: str) -> AssetSpec:
        return _BY_SYMBOL.get(symbol.upper(), classify(symbol))


def classify(symbol: str, market: str | None = None) -> AssetSpec:
    """Tradability for a symbol that is not in the default table."""
    ticker = str(symbol).strip()
    upper = ticker.upper()
    if upper in _BY_SYMBOL and market is None:
        return _BY_SYMBOL[upper]
    if upper.endswith("-USD") or upper.endswith("-USDT"):
        return AssetSpec(ticker, "US", "crypto", False, True, "加密貨幣，只做研究", 10.0, 10.0)
    resolved = detect_market(ticker, market)
    if resolved == "FUTURES":
        return AssetSpec(ticker, "FUTURES", "futures", True, False, "期貨，可交易", 1.0, 1.0)
    if resolved == "TW":
        code = upper[:-4] if upper.endswith(".TWO") else upper[:-3] if upper.endswith(".TW") else upper
        if code.startswith("00"):
            return AssetSpec(ticker, "TW", "tw_etf", True, False, "台股 ETF，可交易")
        return AssetSpec(ticker, "TW", "tw_stock", False, False, "台股個股。Leo 不能交易個股。")
    return AssetSpec(ticker, "US", "us", True, False, "美股或美股 ETF，可交易")


def specs_for(symbols: list[str] | tuple[str, ...] | None) -> tuple[AssetSpec, ...]:
    if not symbols:
        return DEFAULT_UNIVERSE
    return tuple(classify(symbol) for symbol in symbols)


def load_prices(
    specs: tuple[AssetSpec, ...],
    start: str,
    end: str,
    cache_dir: str | Path,
    *,
    force_synthetic: bool = False,
    provider=None,
) -> PricePanel:
    """Read the consolidated Parquet cache, else the price provider, else synthetic bars."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    symbols = tuple(spec.symbol for spec in specs)
    live_key = _cache_key(symbols, start, end, "live-v1")
    syn_key = _cache_key(symbols, start, end, "synthetic-v1")
    live_path = cache / f"panel_{live_key}.parquet"
    live_meta = cache / f"panel_{live_key}.json"
    if not force_synthetic and live_path.exists() and live_meta.exists():
        return _read_cache(live_path, live_meta, specs)

    if not force_synthetic:
        try:
            frames, source_name = _fetch(specs, start, end, provider)
        except DataProviderConfigError:
            raise
        except Exception as exc:
            frames = None
            reason = f"{exc.__class__.__name__}: {exc}"
        else:
            panel = _panel(frames, specs, source=source_name, synthetic=False, reason="")
            _write_cache(live_path, live_meta, panel)
            return panel
    else:
        reason = "force_synthetic"
        frames = None

    syn_path = cache / f"panel_{syn_key}.parquet"
    syn_meta = cache / f"panel_{syn_key}.json"
    if syn_path.exists() and syn_meta.exists():
        return _read_cache(syn_path, syn_meta, specs)
    synthetic_frames = synthetic_ohlcv(symbols, start, end, seed=_SEED)
    panel = _panel(synthetic_frames, specs, source=SYNTHETIC, synthetic=True, reason=reason)
    _write_cache(syn_path, syn_meta, panel)
    return panel


def synthetic_ohlcv(symbols, start: str, end: str, seed: int = _SEED) -> dict[str, pd.DataFrame]:
    """Business-day geometric Brownian paths. Same seed, same bars."""
    index = pd.bdate_range(start, end, inclusive="left")
    if len(index) < 5:
        raise ValueError("synthetic window needs at least five business days")
    shared = np.random.default_rng(seed)
    factor = shared.normal(0.00015, 0.008, size=len(index))
    frames = {}
    for symbol in symbols:
        digest = int(hashlib.sha256(f"{seed}|{symbol}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(digest)
        shock = rng.normal(0.00005, 0.012, size=len(index))
        rets = 0.55 * factor + shock
        close = 100.0 * np.exp(np.cumsum(rets))
        gap = rng.normal(0.0, 0.0015, size=len(index))
        open_ = np.empty(len(index), dtype=np.float64)
        open_[0] = close[0]
        open_[1:] = close[:-1] * (1.0 + gap[1:])
        wick = np.abs(rng.normal(0.0, 0.002, size=len(index)))
        high = np.maximum(open_, close) * (1.0 + wick)
        low = np.minimum(open_, close) * (1.0 - wick)
        low = np.maximum(low, 1e-6)
        frame = pd.DataFrame(
            {
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": close,
                "Volume": np.full(len(index), 1_000_000.0),
            },
            index=pd.DatetimeIndex(index, name="Date"),
        )
        frames[str(symbol)] = frame
    return frames


def fingerprint_frames(frames: dict[str, pd.DataFrame]) -> str:
    digest = hashlib.sha256()
    for symbol in sorted(frames):
        frame = frames[symbol]
        close = np.ascontiguousarray(np.round(frame["Close"].to_numpy(dtype=np.float64), 8))
        digest.update(symbol.encode())
        digest.update(str(len(frame)).encode())
        digest.update(str(frame.index[0]).encode())
        digest.update(str(frame.index[-1]).encode())
        digest.update(close.tobytes())
    return digest.hexdigest()


def _fetch(specs, start, end, provider):
    if provider is None:
        from backtest_system.providers import get_provider

        provider = get_provider()
    frames = {}
    for spec in specs:
        frame = provider.fetch_ohlcv(spec.symbol, start, end)
        frame = _clean(frame)
        if frame.empty:
            raise RuntimeError(f"no bars for {spec.symbol}")
        frames[spec.symbol] = frame
    return frames, str(getattr(provider, "name", "provider"))


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = frame.copy()
    if getattr(out.index, "tz", None) is not None:
        out.index = pd.DatetimeIndex(out.index.strftime("%Y-%m-%d"))
    out.index = pd.DatetimeIndex(pd.to_datetime(out.index)).tz_localize(None).normalize()
    for column in ("Open", "High", "Low", "Close"):
        if column not in out.columns:
            out[column] = np.nan
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = out.loc[np.isfinite(out["Close"].to_numpy(dtype=float)) & (out["Close"].to_numpy(dtype=float) > 0)]
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def _panel(frames, specs, *, source, synthetic, reason) -> PricePanel:
    ordered = {}
    for spec in specs:
        if spec.symbol not in frames:
            raise KeyError(spec.symbol)
        ordered[spec.symbol] = frames[spec.symbol]
    return PricePanel(
        frames=ordered,
        specs=tuple(specs),
        source=source,
        synthetic=bool(synthetic),
        reason=reason,
        fingerprint=fingerprint_frames(ordered),
    )


def _cache_key(symbols, start, end, kind: str) -> str:
    raw = "|".join([kind, start, end, *symbols])
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _write_cache(path: Path, meta_path: Path, panel: PricePanel) -> None:
    rows = []
    for symbol, frame in panel.frames.items():
        piece = frame.copy()
        piece.insert(0, "symbol", symbol)
        piece.insert(0, "date", piece.index.astype(str))
        rows.append(piece.reset_index(drop=True))
    table = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(path)
    payload = {
        "source": panel.source,
        "synthetic": panel.synthetic,
        "reason": panel.reason,
        "fingerprint": panel.fingerprint,
        "symbols": [spec.symbol for spec in panel.specs],
    }
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(payload, indent=2))
    tmp_meta.replace(meta_path)


def _read_cache(path: Path, meta_path: Path, specs) -> PricePanel:
    table = pd.read_parquet(path)
    meta = json.loads(meta_path.read_text())
    frames = {}
    for symbol, piece in table.groupby("symbol", sort=False):
        frame = piece.copy()
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame["date"]))
        frame.index.name = "Date"
        keep = [column for column in ("Open", "High", "Low", "Close", "Volume") if column in frame.columns]
        frames[str(symbol)] = frame.loc[:, keep].sort_index()
    return _panel(
        frames,
        specs,
        source=str(meta.get("source", "")),
        synthetic=bool(meta.get("synthetic", False)),
        reason=str(meta.get("reason", "")),
    )
