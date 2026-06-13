from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.risk import estimate_risk


def sample_returns() -> pd.DataFrame:
    values = np.column_stack(
        [
            np.linspace(-0.01, 0.02, 80),
            np.linspace(0.015, -0.005, 80),
            np.sin(np.linspace(0, 8, 80)) * 0.01,
        ]
    )
    return pd.DataFrame(values, columns=["A", "B", "C"])


class CapClient:
    def __init__(self, caps: list[float]) -> None:
        self.caps = np.asarray(caps, dtype=float)

    def market_caps(self, _tickers: list[str]) -> tuple[np.ndarray, list[str]]:
        return self.caps.copy(), []


def test_all_missing_market_caps_use_equal_weights() -> None:
    risk = estimate_risk(sample_returns(), client=CapClient([0.0, 0.0, 0.0]))

    assert np.allclose(risk.market_weights.to_numpy(), np.full(3, 1 / 3))
    assert any("equal weights" in warning for warning in risk.warnings)


def test_partial_missing_market_caps_use_median_imputation() -> None:
    risk = estimate_risk(sample_returns(), client=CapClient([100.0, 0.0, 300.0]))

    assert np.allclose(risk.market_weights.to_numpy(), np.array([1 / 6, 1 / 3, 1 / 2]))
    assert any("median available value" in warning for warning in risk.warnings)
