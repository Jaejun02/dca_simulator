from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

from backend.app.constants import HARD_ERROR_THRESHOLD, MAX_STALE_PRICE_DAYS, RECOVERY_DIFFERENCE_THRESHOLD
from backend.app.models import DateMappingPolicy, InvestmentDateRule, SimulationInput

INVT_DATE_RULE_MAP = {
    "business_month_start": "BMS",
    "business_month_end": "BME",
}


class DataDownloadError(RuntimeError):
    """Raised when market data cannot be retrieved or validated."""


@dataclass
class PreparedReturns:
    universe_returns: pd.DataFrame
    market_returns: pd.Series
    monthly_prices: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


class YFinanceClient:
    def __init__(
        self,
        download_func: Callable[..., pd.DataFrame] | None = None,
        ticker_factory: Callable[[str], object] | None = None,
        retries: int = 2,
        retry_delay_seconds: float = 0.7,
    ) -> None:
        self._download = download_func or yf.download
        self._ticker_factory = ticker_factory or yf.Ticker
        self.retries = retries
        self.retry_delay_seconds = retry_delay_seconds

    def download_adjusted_prices(self, tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
        expected = _dedupe(tickers)
        self._validate_active_metadata(expected)
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                raw = self._download_prices(expected, repair=False)
                prices = _extract_adjusted_close(raw, expected)
                return prices, []
            except Exception as exc:  # noqa: BLE001 - yfinance raises many exception shapes.
                last_error = exc
                try:
                    raw = self._download_prices(expected, repair=True)
                    prices = _extract_adjusted_close(raw, expected)
                    return prices, ["Primary yfinance download failed; used yfinance repair mode fallback."]
                except Exception as repair_exc:  # noqa: BLE001 - keep the original retry loop simple.
                    last_error = repair_exc
                if attempt < self.retries:
                    time.sleep(self.retry_delay_seconds)
        detail = str(last_error) if last_error else "Unknown yfinance error."
        raise DataDownloadError(f"Unable to download adjusted price data from yfinance: {detail}")

    def _download_prices(self, tickers: list[str], repair: bool) -> pd.DataFrame:
        return self._download(
            tickers,
            period="max",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=True,
            repair=repair,
        )

    def market_caps(self, tickers: list[str]) -> tuple[np.ndarray, list[str]]:
        caps: list[float] = []
        warnings: list[str] = []
        for ticker in tickers:
            cap = 0.0
            try:
                info = self._ticker_info(ticker)
                cap = _first_positive_number(info, ("marketCap", "totalAssets", "netAssets", "totalNetAssets"))
            except Exception:  # noqa: BLE001 - missing metadata should not stop simulation.
                cap = 0.0
            if cap <= 0:
                warnings.append(f"Market capitalization or fund assets were unavailable for {ticker}; using fallback weighting.")
            caps.append(cap)
        return np.asarray(caps, dtype=float), warnings

    def _ticker_info(self, ticker: str) -> dict[str, object]:
        info = getattr(self._ticker_factory(ticker), "info", {}) or {}
        return info if isinstance(info, dict) else {}

    def _validate_active_metadata(self, tickers: list[str]) -> None:
        for ticker in tickers:
            try:
                info = self._ticker_info(ticker)
            except Exception:  # noqa: BLE001 - price freshness remains the authoritative fallback.
                continue
            if _metadata_indicates_inactive(info):
                raise DataDownloadError(f"{ticker} appears inactive or delisted according to yfinance metadata.")


def prepare_returns(request: SimulationInput, client: YFinanceClient | None = None) -> PreparedReturns:
    client = client or YFinanceClient()
    download_tickers = _dedupe([*request.tickers, request.market_factor])
    daily_prices, warnings = client.download_adjusted_prices(download_tickers)
    monthly_prices = monthly_prices_from_daily(
        daily_prices,
        request.investment_date_rule,
        request.investment_date,
        request.date_mapping_policy,
    )
    monthly_returns = np.log(monthly_prices / monthly_prices.shift(1)).dropna()
    if request.market_factor not in monthly_returns.columns:
        raise DataDownloadError(f"Market factor {request.market_factor} is missing from the processed data.")
    return PreparedReturns(
        universe_returns=monthly_returns[request.tickers].copy(),
        market_returns=monthly_returns[request.market_factor].copy(),
        monthly_prices=monthly_prices,
        warnings=warnings,
    )


def _dedupe(tickers: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for ticker in tickers:
        normalized = ticker.strip().upper()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _first_positive_number(info: dict[str, object], keys: tuple[str, ...]) -> float:
    for key in keys:
        raw_value = info.get(key)
        try:
            value = float(raw_value) if pd.notna(raw_value) else 0.0
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    return 0.0


def _metadata_indicates_inactive(info: dict[str, object]) -> bool:
    false_flag_keys = ("active", "isActive")
    for key in false_flag_keys:
        if _is_explicit_false(info.get(key)):
            return True

    quote_type = str(info.get("quoteType", "")).strip().upper()
    if quote_type in {"NONE", "INVALID"}:
        return True

    inactive_markers = ("inactive", "delisted", "suspended")
    for key, value in info.items():
        if not isinstance(value, str):
            continue
        normalized_key = str(key).lower()
        if "status" not in normalized_key and "state" not in normalized_key:
            continue
        normalized_value = value.strip().lower()
        if any(marker in normalized_value for marker in inactive_markers):
            return True
    return False


def _is_explicit_false(value: object) -> bool:
    if value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"false", "no", "0"}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value == 0
    return False


def _extract_adjusted_close(raw: pd.DataFrame, expected_tickers: list[str]) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise DataDownloadError("yfinance returned no price rows.")

    if isinstance(raw.columns, pd.MultiIndex):
        level_values = [list(raw.columns.get_level_values(idx)) for idx in range(raw.columns.nlevels)]
        if "Adj Close" in level_values[0]:
            prices = raw["Adj Close"].copy()
        elif raw.columns.nlevels > 1 and "Adj Close" in level_values[1]:
            prices = raw.xs("Adj Close", level=1, axis=1).copy()
        else:
            raise DataDownloadError("Adjusted close data is unavailable in the yfinance response.")
    else:
        if "Adj Close" not in raw.columns:
            raise DataDownloadError("Adjusted close data is unavailable in the yfinance response.")
        if len(expected_tickers) == 1:
            prices = raw["Adj Close"].to_frame(name=expected_tickers[0])
        else:
            prices = raw["Adj Close"].copy()

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=expected_tickers[0])
    prices = prices.sort_index()
    prices.columns = [str(col).upper() for col in prices.columns]
    prices = prices.reindex(columns=expected_tickers)
    missing = prices.columns[prices.notna().sum() == 0].tolist()
    if missing:
        raise DataDownloadError(f"No adjusted price data available for: {', '.join(missing)}")
    _validate_price_freshness(prices)
    return prices


def _validate_price_freshness(prices: pd.DataFrame) -> None:
    last_valid_dates = {
        str(ticker): pd.Timestamp(prices[ticker].last_valid_index())
        for ticker in prices.columns
        if prices[ticker].last_valid_index() is not None
    }
    if not last_valid_dates:
        return

    latest_available_date = max(last_valid_dates.values())
    stale_cutoff = latest_available_date - pd.Timedelta(days=MAX_STALE_PRICE_DAYS)
    stale_tickers = {
        ticker: last_date for ticker, last_date in last_valid_dates.items() if last_date < stale_cutoff
    }
    if not stale_tickers:
        return

    ticker, last_date = min(stale_tickers.items(), key=lambda item: item[1])
    raise DataDownloadError(
        f"{ticker} has no adjusted close after {_format_date(last_date)} while the latest available data is "
        f"{_format_date(latest_available_date)}. It may be inactive, delisted, or unsupported."
    )


def _format_date(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).date().isoformat()


def clean_daily_price_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df[df > 0].copy()
    for col in cleaned.columns:
        cur_col = cleaned[col].copy()
        for idx in range(1, len(cur_col) - 1):
            if cur_col.iloc[idx - 1 : idx + 2].isna().any():
                continue
            yesterday = cur_col.iloc[idx - 1]
            today = cur_col.iloc[idx]
            tomorrow = cur_col.iloc[idx + 1]
            jump_from_prev = abs(np.log(today / yesterday)) >= HARD_ERROR_THRESHOLD
            jump_to_next = abs(np.log(tomorrow / today)) >= HARD_ERROR_THRESHOLD
            recovery = (
                np.log(today / yesterday) * np.log(tomorrow / today) < 0
                and abs(tomorrow / yesterday - 1) <= RECOVERY_DIFFERENCE_THRESHOLD
            )
            if (jump_from_prev or jump_to_next) and recovery:
                cur_col.iloc[idx] = np.nan
        cleaned[col] = cur_col
    return cleaned.dropna().copy()


def build_target_dates(
    start: pd.Timestamp,
    end: pd.Timestamp,
    rule: InvestmentDateRule,
    day: int | None = None,
) -> pd.DatetimeIndex:
    if rule in INVT_DATE_RULE_MAP:
        return pd.date_range(start.normalize(), end.normalize(), freq=INVT_DATE_RULE_MAP[rule])
    if day is None:
        raise ValueError("Investment date must be provided when rule is 'date'.")
    months = pd.date_range(start.normalize(), end.normalize(), freq="MS")
    return pd.to_datetime([min(ms + pd.offsets.Day(day - 1), ms + pd.offsets.MonthEnd(0)) for ms in months])


def map_to_trading_days(
    data_dates: pd.DatetimeIndex,
    target_dates: pd.DatetimeIndex,
    policy: DateMappingPolicy = "nearest",
    max_break: int = 4,
) -> tuple[pd.DatetimeIndex, pd.PeriodIndex]:
    mapping_method = {"nearest": "nearest", "previous": "pad", "next": "backfill"}[policy]
    mapped_indices = data_dates.get_indexer(
        target_dates,
        method=mapping_method,
        tolerance=pd.Timedelta(days=max_break),
    )
    valid = mapped_indices != -1
    return data_dates[mapped_indices[valid]], target_dates[valid].to_period("M")


def monthly_prices_from_daily(
    daily_prices: pd.DataFrame,
    rule: InvestmentDateRule,
    day: int | None,
    policy: DateMappingPolicy,
) -> pd.DataFrame:
    daily_prices = clean_daily_price_data(daily_prices)
    if daily_prices.empty:
        raise DataDownloadError("No daily price rows remain after cleaning.")
    start = pd.Timestamp(daily_prices.index.min())
    end = pd.Timestamp(daily_prices.index.max())
    target_dates = build_target_dates(start, end, rule, day)
    mapped_dates, mapped_target_months = map_to_trading_days(daily_prices.index, target_dates, policy=policy)
    if len(mapped_dates) == 0:
        raise DataDownloadError("No monthly target dates could be mapped to valid trading days within the 4-day tolerance.")
    monthly_prices = daily_prices.loc[mapped_dates].copy()
    monthly_prices.index = mapped_target_months
    monthly_prices = monthly_prices.reindex(
        pd.period_range(start=monthly_prices.index.min(), end=monthly_prices.index.max(), freq="M")
    )
    is_valid = monthly_prices.notna().all(axis=1)
    idx = len(is_valid) - 1
    while idx >= 0 and is_valid.iloc[idx]:
        idx -= 1
    monthly_prices = monthly_prices.iloc[idx + 1 :].copy()
    if monthly_prices.shape[0] < 61:
        raise DataDownloadError("Not enough continuous monthly data after processing; at least 61 months are required.")
    return monthly_prices
