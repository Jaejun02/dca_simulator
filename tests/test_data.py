from __future__ import annotations

import pandas as pd
import pytest

from backend.app.data import (
    DataDownloadError,
    YFinanceClient,
    build_target_dates,
    clean_daily_price_data,
    map_to_trading_days,
)


def test_build_target_dates_fixed_day_clips_month_end() -> None:
    dates = build_target_dates(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-29"), "date", 31)

    assert list(dates.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-02-29"]


def test_map_to_trading_days_nearest_with_tolerance() -> None:
    data_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-02-05"]))
    target_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]))

    mapped, months = map_to_trading_days(data_dates, target_dates, policy="nearest", max_break=4)

    assert list(mapped.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-02-05"]
    assert list(months.astype(str)) == ["2024-01", "2024-02"]


def test_clean_daily_price_data_removes_jump_reversal() -> None:
    prices = pd.DataFrame(
        {"SPY": [100.0, 1000.0, 100.5, 101.0]},
        index=pd.date_range("2024-01-01", periods=4, freq="D"),
    )

    cleaned = clean_daily_price_data(prices)

    assert len(cleaned) == 3
    assert pd.Timestamp("2024-01-02") not in cleaned.index


def test_yfinance_download_failure_retries_then_raises() -> None:
    def broken_download(*_args, **_kwargs):
        raise RuntimeError("network down")

    client = YFinanceClient(download_func=broken_download, retries=1, retry_delay_seconds=0)

    with pytest.raises(DataDownloadError, match="network down"):
        client.download_adjusted_prices(["SPY"])


def test_yfinance_missing_adjusted_close_raises() -> None:
    raw = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))
    client = YFinanceClient(download_func=lambda *_args, **_kwargs: raw, retries=0)

    with pytest.raises(DataDownloadError, match="Adjusted close"):
        client.download_adjusted_prices(["SPY"])


def test_yfinance_download_uses_non_repair_path_first() -> None:
    calls: list[bool] = []
    raw = pd.DataFrame({"Adj Close": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))

    def download(*_args, **kwargs):
        calls.append(kwargs["repair"])
        return raw

    client = YFinanceClient(download_func=download, retries=0)

    prices, warnings = client.download_adjusted_prices(["SPY"])

    assert calls == [False]
    assert prices["SPY"].tolist() == [1.0, 2.0]
    assert warnings == []


def test_yfinance_partial_missing_ticker_raises() -> None:
    columns = pd.MultiIndex.from_product([["Adj Close"], ["SPY"]])
    raw = pd.DataFrame([[100.0], [101.0]], columns=columns, index=pd.date_range("2024-01-01", periods=2))
    client = YFinanceClient(download_func=lambda *_args, **_kwargs: raw, retries=0)

    with pytest.raises(DataDownloadError, match="AGG"):
        client.download_adjusted_prices(["SPY", "AGG"])


def test_market_cap_fallback_warns() -> None:
    class Ticker:
        def __init__(self, ticker: str) -> None:
            self.info = {"marketCap": 1000 if ticker == "SPY" else 0}

    client = YFinanceClient(ticker_factory=Ticker)

    caps, warnings = client.market_caps(["SPY", "AGG"])

    assert caps.tolist() == [1000.0, 0.0]
    assert any("AGG" in warning for warning in warnings)


def test_market_caps_use_fund_assets_for_etfs() -> None:
    class Ticker:
        def __init__(self, ticker: str) -> None:
            self.info = {"marketCap": None, "totalAssets": 5000 if ticker == "SPY" else 3000}

    client = YFinanceClient(ticker_factory=Ticker)

    caps, warnings = client.market_caps(["SPY", "AGG"])

    assert caps.tolist() == [5000.0, 3000.0]
    assert warnings == []
