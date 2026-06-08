from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from backend.app.data import YFinanceClient
from backend.app.models import SimulationInput
from backend.app.simulator import run_simulation


def test_run_simulation_end_to_end_with_synthetic_yfinance_data() -> None:
    dates = pd.bdate_range("2018-01-01", "2025-01-10")
    step = np.arange(len(dates), dtype=float)
    prices = pd.DataFrame(
        {
            "AAA": 100 * np.exp(0.00022 * step) * (1 + 0.012 * np.sin(step / 23)),
            "BBB": 90 * np.exp(0.00016 * step) * (1 + 0.010 * np.cos(step / 29)),
            "CCC": 80 * np.exp(0.00012 * step) * (1 + 0.008 * np.sin(step / 31)),
            "MKT": 120 * np.exp(0.00018 * step) * (1 + 0.011 * np.cos(step / 27)),
        },
        index=dates,
    )
    raw = pd.concat({"Adj Close": prices}, axis=1)

    class Ticker:
        def __init__(self, ticker: str) -> None:
            self.info = {"marketCap": {"AAA": 3000, "BBB": 2000, "CCC": 1000}.get(ticker, 5000)}

    client = YFinanceClient(
        download_func=lambda *_args, **_kwargs: raw,
        ticker_factory=Ticker,
        retries=0,
    )
    request = SimulationInput(
        tickers=["AAA", "BBB", "CCC"],
        market_factor="MKT",
        start_date=date(2025, 1, 1),
        objective_date=date(2025, 3, 1),
        cvar_alpha=0.5,
        initial_holdings={"AAA": 1000, "BBB": 500},
        per_cadence_contribution=100,
        random_seed=123,
    )

    result = run_simulation(request, client=client)

    assert result.diagnostics.horizon_months == 2
    assert result.diagnostics.scenario_engine == "stationary_bootstrap"
    assert result.diagnostics.scenario_count >= 1000
    assert result.diagnostics.diversification_mode == "hhi_default"
    assert {summary.key for summary in result.optimizations} == {"minimum_risk", "target_return", "benchmark"}
    for summary in result.optimizations:
        assert np.isclose(sum(item.weight for item in summary.allocations), 1.0)
        assert np.isfinite(summary.stats.mean_terminal_wealth)

