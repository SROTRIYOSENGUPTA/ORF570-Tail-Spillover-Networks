"""Firm-level S&P 500 data with Bloomberg supply-chain and ownership links.

The workbook (not distributed with this repository: Bloomberg data) has two
sheets, each holding (a) a long price table ``date, ticker, px_last,
px_volume`` on *calendar* days with weekend and holiday rows forward-filled,
and (b) beside it, separated by an empty column, a static link table
``Ticker, Top Suppliers, Top Customers, Top 20 Holders`` with one row per
firm. Links are a single snapshot, so using them for 2015-2024 returns carries
look-ahead; see the report's limitations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_XLSX_NAME = "sp500_prices 1.xlsx"
# Look in the repository root first (as in the GNN project), then the author's local copy.
_CANDIDATES = [Path(__file__).resolve().parents[1] / _XLSX_NAME,
               Path.home() / "Documents" / "GraphNeuralNetworks" / _XLSX_NAME]
DEFAULT_XLSX = next((c for c in _CANDIDATES if c.exists()), _CANDIDATES[0])


def _root(ticker: str) -> str:
    return str(ticker).split()[0]


def load_prices(path: Path = DEFAULT_XLSX) -> pd.DataFrame:
    """Wide close prices (calendar days x ticker root), cached as a pickle."""
    cache = DATA_DIR / "sp500_px.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    frames = [pd.read_excel(path, sheet_name=s, usecols=["date", "ticker", "px_last"]) for s in ("Sheet1", "Sheet2")]
    df = pd.concat(frames).dropna(subset=["ticker"])
    df["ticker"] = df["ticker"].map(_root)
    px = df.pivot_table(index="date", columns="ticker", values="px_last", aggfunc="last").sort_index()
    DATA_DIR.mkdir(exist_ok=True)
    px.to_pickle(cache)
    return px


def load_link_table(path: Path = DEFAULT_XLSX) -> pd.DataFrame:
    cache = DATA_DIR / "sp500_links.pkl"
    if cache.exists():
        L = pd.read_pickle(cache)
    else:
        cols = ["Ticker", "Top Suppliers", "Top Customers", "Top 20 Holders"]
        L = pd.concat([pd.read_excel(path, sheet_name=s, usecols=cols) for s in ("Sheet1", "Sheet2")])
        L = L[L["Ticker"].notna()].drop_duplicates("Ticker")
        DATA_DIR.mkdir(exist_ok=True)
        L.to_pickle(cache)
    L = L.copy()
    L["root"] = L["Ticker"].map(_root)
    return L.set_index("root")


def _us_roots(cell) -> list[str]:
    if not isinstance(cell, str):
        return []
    out = []
    for tok in cell.split(","):
        parts = tok.strip().split()
        if len(parts) >= 2 and parts[1] == "US":
            out.append(parts[0])
    return out


def supply_chain_edges(L: pd.DataFrame, universe: list[str]) -> set[tuple[str, str]]:
    """Directed supplier -> customer pairs with both firms in ``universe``."""
    U = set(universe)
    edges = set()
    for me, row in L.iterrows():
        if me not in U:
            continue
        for s in _us_roots(row["Top Suppliers"]):
            if s in U and s != me:
                edges.add((s, me))
        for c in _us_roots(row["Top Customers"]):
            if c in U and c != me:
                edges.add((me, c))
    return edges


def holder_sets(L: pd.DataFrame, universe: list[str]) -> dict[str, frozenset]:
    out = {}
    for t in universe:
        cell = L.loc[t, "Top 20 Holders"] if t in L.index else None
        out[t] = frozenset(h.strip() for h in cell.split(",")) if isinstance(cell, str) else frozenset()
    return out


def _longest_zero_run(s: pd.Series) -> int:
    z = (s == 0).astype(int)
    groups = (z.diff() != 0).cumsum()
    return int(z.groupby(groups).sum().max())


def daily_returns(
    px: pd.DataFrame, trading_days: pd.DatetimeIndex, start="2015-01-01", end="2024-12-31", max_stale_run: int = 10
) -> pd.DataFrame:
    """Percent returns on actual trading days.

    Keeps firms with complete data and drops firms whose price is unchanged
    for ``max_stale_run`` or more consecutive trading days: the workbook
    forward-fills prices, so a long flat stretch (e.g. a delisting period)
    is stale data, not zero returns. In this sample that removes one firm
    (SMCI, 349 flat days during its 2018-2019 Nasdaq delisting).
    """
    days = trading_days[(trading_days >= start) & (trading_days <= end)]
    P = px.reindex(days)
    R = 100 * P.pct_change().iloc[1:]
    R = R.loc[:, R.notna().all()]
    stale = R.apply(_longest_zero_run) >= max_stale_run
    return R.loc[:, ~stale]
