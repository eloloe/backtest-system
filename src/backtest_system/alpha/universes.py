"""Static research universes.

These lists are a current large-cap snapshot, ordered roughly from the
larger names toward the smaller ones. They are not historical index
membership. Sector and industry are a coarse hand label so a group
neutralization has something to subtract. This snapshot has no finer
sub-industry cut, so that column repeats the industry.

A CSV at ``data/universes/{region}_{universe}.csv`` with columns
``symbol,sector,industry,subindustry`` replaces the matching bundled list.
"""

from __future__ import annotations

from pathlib import Path

# symbol, sector, industry. Sub-industry is filled from industry.
_US: tuple[tuple[str, str, str], ...] = (
    ("AAPL", "Technology", "Hardware"),
    ("MSFT", "Technology", "Software"),
    ("NVDA", "Technology", "Semiconductors"),
    ("AMZN", "Consumer Discretionary", "Internet Retail"),
    ("GOOGL", "Communication Services", "Interactive Media"),
    ("META", "Communication Services", "Interactive Media"),
    ("BRK-B", "Financials", "Multi-Sector Holdings"),
    ("TSLA", "Consumer Discretionary", "Automobiles"),
    ("AVGO", "Technology", "Semiconductors"),
    ("LLY", "Health Care", "Pharmaceuticals"),
    ("JPM", "Financials", "Banks"),
    ("UNH", "Health Care", "Managed Care"),
    ("XOM", "Energy", "Integrated Oil"),
    ("V", "Financials", "Payments"),
    ("MA", "Financials", "Payments"),
    ("JNJ", "Health Care", "Pharmaceuticals"),
    ("COST", "Consumer Staples", "Staples Retail"),
    ("HD", "Consumer Discretionary", "Specialty Retail"),
    ("PG", "Consumer Staples", "Household Products"),
    ("NFLX", "Communication Services", "Entertainment"),
    ("BAC", "Financials", "Banks"),
    ("KO", "Consumer Staples", "Beverages"),
    ("CRM", "Technology", "Software"),
    ("WMT", "Consumer Staples", "Staples Retail"),
    ("CVX", "Energy", "Integrated Oil"),
    ("ABBV", "Health Care", "Pharmaceuticals"),
    ("PEP", "Consumer Staples", "Beverages"),
    ("MRK", "Health Care", "Pharmaceuticals"),
    ("AMD", "Technology", "Semiconductors"),
    ("CSCO", "Technology", "Communications Equipment"),
    ("ORCL", "Technology", "Software"),
    ("ADBE", "Technology", "Software"),
    ("WFC", "Financials", "Banks"),
    ("GS", "Financials", "Capital Markets"),
    ("MS", "Financials", "Capital Markets"),
    ("AXP", "Financials", "Consumer Finance"),
    ("CAT", "Industrials", "Machinery"),
    ("GE", "Industrials", "Industrial Conglomerates"),
    ("IBM", "Technology", "IT Services"),
    ("INTC", "Technology", "Semiconductors"),
    ("QCOM", "Technology", "Semiconductors"),
    ("TXN", "Technology", "Semiconductors"),
    ("AMAT", "Technology", "Semiconductor Equipment"),
    ("INTU", "Technology", "Software"),
    ("NOW", "Technology", "Software"),
    ("AMGN", "Health Care", "Biotechnology"),
    ("TMO", "Health Care", "Life Sciences Tools"),
    ("ABT", "Health Care", "Health Care Equipment"),
    ("DHR", "Health Care", "Health Care Equipment"),
    ("PFE", "Health Care", "Pharmaceuticals"),
    ("UNP", "Industrials", "Railroads"),
    ("HON", "Industrials", "Industrial Conglomerates"),
    ("UPS", "Industrials", "Air Freight"),
    ("BA", "Industrials", "Aerospace"),
    ("LMT", "Industrials", "Aerospace"),
    ("DE", "Industrials", "Machinery"),
    ("NEE", "Utilities", "Electric Utilities"),
    ("DUK", "Utilities", "Electric Utilities"),
    ("SO", "Utilities", "Electric Utilities"),
    ("LIN", "Materials", "Industrial Gases"),
    ("SHW", "Materials", "Specialty Chemicals"),
    ("AMT", "Real Estate", "Telecom REITs"),
    ("PLD", "Real Estate", "Industrial REITs"),
    ("SPG", "Real Estate", "Retail REITs"),
    ("DIS", "Communication Services", "Entertainment"),
    ("CMCSA", "Communication Services", "Media"),
    ("T", "Communication Services", "Telecom"),
    ("VZ", "Communication Services", "Telecom"),
    ("TMUS", "Communication Services", "Telecom"),
    ("MCD", "Consumer Discretionary", "Restaurants"),
    ("NKE", "Consumer Discretionary", "Textiles Apparel"),
    ("SBUX", "Consumer Discretionary", "Restaurants"),
    ("LOW", "Consumer Discretionary", "Specialty Retail"),
    ("BKNG", "Consumer Discretionary", "Hotels"),
    ("BLK", "Financials", "Asset Management"),
    ("C", "Financials", "Banks"),
    ("SCHW", "Financials", "Capital Markets"),
    ("COP", "Energy", "Oil Exploration"),
    ("SLB", "Energy", "Oil Services"),
    ("PM", "Consumer Staples", "Tobacco"),
    ("MDLZ", "Consumer Staples", "Food"),
    ("ADI", "Technology", "Semiconductors"),
    ("LRCX", "Technology", "Semiconductor Equipment"),
    ("MU", "Technology", "Semiconductors"),
    ("KLAC", "Technology", "Semiconductor Equipment"),
    ("PANW", "Technology", "Software"),
    ("SNPS", "Technology", "Software"),
    ("CDNS", "Technology", "Software"),
    ("GILD", "Health Care", "Biotechnology"),
    ("CVS", "Health Care", "Health Care Services"),
    ("MDT", "Health Care", "Health Care Equipment"),
    ("ISRG", "Health Care", "Health Care Equipment"),
    ("RTX", "Industrials", "Aerospace"),
    ("ETN", "Industrials", "Electrical Equipment"),
    ("SPGI", "Financials", "Financial Data"),
    ("CB", "Financials", "Insurance"),
    ("PGR", "Financials", "Insurance"),
    ("MMC", "Financials", "Insurance Brokers"),
    ("EOG", "Energy", "Oil Exploration"),
    ("MPC", "Energy", "Refining"),
    ("CL", "Consumer Staples", "Household Products"),
    ("MO", "Consumer Staples", "Tobacco"),
    ("APD", "Materials", "Industrial Gases"),
    ("FCX", "Materials", "Metals"),
    ("EQIX", "Real Estate", "Data Center REITs"),
    ("ACN", "Technology", "IT Services"),
    ("PYPL", "Financials", "Payments"),
    ("USB", "Financials", "Banks"),
    ("PNC", "Financials", "Banks"),
    ("AEP", "Utilities", "Electric Utilities"),
    ("TGT", "Consumer Discretionary", "Specialty Retail"),
    ("GM", "Consumer Discretionary", "Automobiles"),
    ("F", "Consumer Discretionary", "Automobiles"),
)

_TW: tuple[tuple[str, str, str], ...] = (
    ("2330.TW", "Technology", "Semiconductors"),
    ("2317.TW", "Technology", "Electronic Manufacturing"),
    ("2454.TW", "Technology", "Semiconductors"),
    ("2308.TW", "Technology", "Electronic Equipment"),
    ("2382.TW", "Technology", "Electronic Manufacturing"),
    ("2881.TW", "Financials", "Insurance"),
    ("2882.TW", "Financials", "Insurance"),
    ("2412.TW", "Communication Services", "Telecom"),
    ("2303.TW", "Technology", "Semiconductors"),
    ("3711.TW", "Technology", "Semiconductors"),
    ("2891.TW", "Financials", "Banks"),
    ("2886.TW", "Financials", "Banks"),
    ("1301.TW", "Materials", "Chemicals"),
    ("1303.TW", "Materials", "Chemicals"),
    ("2002.TW", "Materials", "Steel"),
    ("3008.TW", "Technology", "Optical Components"),
    ("2357.TW", "Technology", "Computers"),
    ("2395.TW", "Technology", "Electronic Equipment"),
    ("3034.TW", "Technology", "Semiconductors"),
    ("2379.TW", "Technology", "Semiconductors"),
    ("5871.TW", "Financials", "Leasing"),
    ("2884.TW", "Financials", "Banks"),
    ("2885.TW", "Financials", "Brokers"),
    ("2892.TW", "Financials", "Banks"),
    ("6505.TW", "Materials", "Chemicals"),
    ("1326.TW", "Materials", "Chemicals"),
    ("1101.TW", "Materials", "Cement"),
    ("2912.TW", "Consumer Staples", "Food Retail"),
    ("1216.TW", "Consumer Staples", "Food"),
    ("2207.TW", "Consumer Discretionary", "Automobiles"),
    ("9910.TW", "Consumer Discretionary", "Footwear"),
    ("2603.TW", "Industrials", "Marine"),
    ("2609.TW", "Industrials", "Marine"),
    ("2615.TW", "Industrials", "Marine"),
    ("3045.TW", "Communication Services", "Telecom"),
    ("4904.TW", "Communication Services", "Telecom"),
)

_SIZES = {
    "top30": 30,
    "top50": 50,
    "top100": 100,
    "top500": 500,
    "liquid": 50,
    "tw50": 50,
    "tw": 50,
}


class UniverseError(ValueError):
    """The region or the universe name is not one this snapshot knows."""


def bundled_count(region: str) -> int:
    return len(_table(region))


def resolve_universe(region: str, universe: str, symbols: list[str] | None = None):
    """Rows of (symbol, sector, industry, subindustry).

    An explicit symbol list wins. Names that are not in the snapshot are
    labeled Unclassified so the run can still neutralize the rest.
    """
    region_key = _region(region)
    if symbols:
        rows = []
        for raw in symbols:
            symbol = _clean_symbol(raw)
            if not symbol:
                continue
            rows.append(_row_for(symbol))
        if not rows:
            raise UniverseError("symbol list is empty")
        return rows, [f"using {len(rows)} listed symbols"]

    custom = _read_csv(region_key, universe)
    notes = []
    if custom is not None:
        notes.append(f"universe file {custom[1].name} replaced the bundled list")
        return custom[0], notes

    table = _table(region_key)
    name = universe.strip().lower()
    if name not in _SIZES:
        known = ", ".join(sorted(_SIZES))
        raise UniverseError(f"unknown universe {universe!r}. Expected one of: {known}.")
    if region_key == "tw" and name in {"top500", "top100"}:
        notes.append(
            f"the bundled Taiwan snapshot has {len(table)} names, so {name} uses all of them"
        )
    wanted = _SIZES[name]
    chosen = table[:wanted]
    if len(chosen) < wanted:
        notes.append(
            f"bundled {region_key} snapshot has {len(table)} names, not a live membership of {wanted}"
        )
    return [_with_sub(item) for item in chosen], notes


def currency_for(region: str) -> str:
    return "TWD" if _region(region) == "tw" else "USD"


def _region(region: str) -> str:
    key = region.strip().lower()
    if key not in {"us", "tw"}:
        raise UniverseError(f"region must be us or tw, got {region!r}")
    return key


def _table(region: str):
    return _TW if region == "tw" else _US


def _with_sub(item: tuple[str, str, str]):
    symbol, sector, industry = item
    return symbol, sector, industry, industry


def _row_for(symbol: str):
    for table in (_US, _TW):
        for item in table:
            if item[0] == symbol:
                return _with_sub(item)
    return symbol, "Unclassified", "Unclassified", "Unclassified"


def _clean_symbol(symbol: str) -> str:
    text = symbol.strip().upper()
    if text.endswith(".TW") or text.endswith(".TWO"):
        head, dot, tail = text.rpartition(".")
        return f"{head}.{tail}"
    return text


def _read_csv(region: str, universe: str):
    root = Path(__file__).resolve().parents[3]
    path = root / "data" / "universes" / f"{region}_{universe.strip().lower()}.csv"
    if not path.exists():
        return None
    import pandas as pd

    frame = pd.read_csv(path)
    columns = {c.lower(): c for c in frame.columns}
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
    return rows, path


def _cell(rec, columns, name: str) -> str:
    if name not in columns:
        return "Unclassified"
    value = rec[columns[name]]
    if value is None:
        return "Unclassified"
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return "Unclassified"
    return text
