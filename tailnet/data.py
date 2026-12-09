"""Daily Fama-French industry portfolios and market returns (Ken French data library).

Downloaded on first use into ``data/`` (git-ignored). Returns are in percent.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ind12": "12_Industry_Portfolios_daily_CSV.zip",
    "ind49": "49_Industry_Portfolios_daily_CSV.zip",
    "ff3": "F-F_Research_Data_Factors_daily_CSV.zip",
}


def parse_first_daily_block(text: str) -> pd.DataFrame:
    """First block of 8-digit-dated rows after its header line (value-weighted for industry files)."""
    header, rows = None, []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            if len(cells) > 1 and cells[0] == "" and any(cells[1:]):
                header = cells[1:]
            continue
        if len(cells[0]) == 8 and cells[0].isdigit():
            rows.append(cells)
        elif rows:
            break
    if header is None or not rows:
        raise ValueError("no daily block found")
    df = pd.DataFrame([r[1 : len(header) + 1] for r in rows], columns=header, dtype=float)
    df.index = pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    df.index.name = "date"
    return df.replace([-99.99, -999.0], np.nan)


def _fetch(name: str) -> str:
    req = urllib.request.Request(BASE + FILES[name], headers={"User-Agent": "tailnet-research-client"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        return zf.read(zf.namelist()[0]).decode("latin-1")


def load(name: str, refresh: bool = False) -> pd.DataFrame:
    cache = DATA_DIR / f"{name}_daily.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    df = parse_first_daily_block(_fetch(name))
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(cache)
    return df


def market_returns(refresh: bool = False) -> pd.Series:
    """Daily total market return (Mkt-RF + RF), percent."""
    ff = load("ff3", refresh)
    return (ff["Mkt-RF"] + ff["RF"]).rename("market")


def industries(n: int = 12, refresh: bool = False) -> pd.DataFrame:
    return load(f"ind{n}", refresh).dropna(axis=1, how="any")
