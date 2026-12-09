import pandas as pd

from tailnet.data import parse_first_daily_block
from tailnet.firms import _us_roots, supply_chain_edges

SAMPLE = """header text

  Average Value Weighted Returns -- Daily
,NoDur,Durbl
19260701,   0.02,  -99.99
19260702,   0.29,   1.07

  Average Equal Weighted Returns -- Daily
,NoDur,Durbl
19260701,   9.99,   9.99
"""


def test_parse_first_daily_block():
    df = parse_first_daily_block(SAMPLE)
    assert list(df.columns) == ["NoDur", "Durbl"] and len(df) == 2
    assert pd.isna(df.iloc[0, 1]) and df.index[1] == pd.Timestamp("1926-07-02")


def test_supply_chain_parsing():
    assert _us_roots("ADI US Equity, IMI LN Equity, FLEX US Equity") == ["ADI", "FLEX"]
    L = pd.DataFrame({"Top Suppliers": ["ADI US Equity", None], "Top Customers": [None, "AAPL US Equity, XX US Equity"]},
                     index=["AAPL", "ADI"])
    assert supply_chain_edges(L, ["AAPL", "ADI"]) == {("ADI", "AAPL")}
