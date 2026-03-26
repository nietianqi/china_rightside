from __future__ import annotations

import pandas as pd

from china_rightside.utils.normalizer import normalize_dataframe


def test_normalize_dataframe_columns_and_numbers() -> None:
    raw = pd.DataFrame(
        {
            "\u4ee3\u7801": ["000001"],
            "\u540d\u79f0": ["sample"],
            "\u6700\u65b0\u4ef7": ["10.23"],
            "\u6da8\u8dcc\u5e45": ["2.5%"],
            "\u6210\u4ea4\u989d": ["3.2\u4ebf"],
        }
    )
    out = normalize_dataframe(raw)
    assert set(["code", "name", "latest_price", "pct_chg", "amount"]).issubset(out.columns)
    assert abs(out.loc[0, "pct_chg"] - 0.025) < 1e-9
    assert abs(out.loc[0, "amount"] - 320000000) < 1
