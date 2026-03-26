from __future__ import annotations

import pandas as pd

from china_rightside.modules.total_ranker import TotalRanker
from china_rightside.config import WeightsConfig


def test_total_ranker_basic_ordering() -> None:
    ranker = TotalRanker(WeightsConfig())
    df = pd.DataFrame(
        [
            {
                "code": "000001",
                "name": "A",
                "industry": "X",
                "latest_price": 10,
                "technical_score": 80,
                "fundamental_score": 70,
                "valuation_score": 60,
                "catalyst_score": 50,
                "fair_value_bear": 9,
                "fair_value_base": 11,
                "fair_value_bull": 13,
                "fair_value_mid": 11,
                "upside_to_mid": 0.1,
                "technical_reasons": ["t1"],
                "fundamental_reasons": ["f1"],
                "valuation_reason": ["v1"],
                "catalyst_reasons": ["c1"],
                "technical_risks": [],
                "fundamental_risks": [],
                "valuation_risks": [],
                "catalyst_risks": [],
                "valuation_confidence": 0.7,
            },
            {
                "code": "000002",
                "name": "B",
                "industry": "X",
                "latest_price": 8,
                "technical_score": 40,
                "fundamental_score": 30,
                "valuation_score": 20,
                "catalyst_score": 10,
                "fair_value_bear": 7,
                "fair_value_base": 7.5,
                "fair_value_bull": 8,
                "fair_value_mid": 7.5,
                "upside_to_mid": -0.06,
                "technical_reasons": [],
                "fundamental_reasons": [],
                "valuation_reason": [],
                "catalyst_reasons": [],
                "technical_risks": ["r1"],
                "fundamental_risks": [],
                "valuation_risks": [],
                "catalyst_risks": [],
                "valuation_confidence": 0.3,
            },
        ]
    )

    out = ranker.rank(df)
    assert out.iloc[0]["code"] == "000001"
    assert out.iloc[1]["code"] == "000002"
    assert "t1" in out.iloc[0]["selected_reasons"]
