from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.covariance import LedoitWolf

from backend.app.constants import (
    BETA_ABS_FLOOR,
    BETA_WAIVER_THRESHOLD,
    KURTOSIS_GATE_THRESHOLD,
    MAX_CAP,
    MAX_SHRINKAGE_RATIO,
    MAX_SHRINKAGE_SAMPLES,
    MIN_SHRINKAGE_RATIO,
    MIN_SHRINKAGE_SAMPLES,
    RISK_AVERSION_FLOOR,
    SHARPE_RATIO,
    SHIFT_THRESHOLD1,
    SHIFT_THRESHOLD2,
)
from backend.app.data import YFinanceClient


@dataclass
class WinsorizationDiagnostic:
    ticker: str
    applied: bool
    capped_count: int = 0
    reason: str = ""


@dataclass
class WinsorizationResult:
    returns: pd.DataFrame
    diagnostics: list[WinsorizationDiagnostic]
    stress_months: int


@dataclass
class RiskEstimate:
    mean: pd.Series
    covariance: pd.DataFrame
    covariance_shrinkage: float
    mean_shrinkage_ratio: float
    market_weights: pd.Series
    risk_aversion: float
    warnings: list[str] = field(default_factory=list)


def apply_adaptive_winsorization(lrets_universe: pd.DataFrame, lrets_market: pd.Series) -> WinsorizationResult:
    s_mkt = _safe_mad(lrets_market)
    c_q99 = float(np.quantile(np.abs(lrets_market), 0.99))
    c_stress = max(c_q99, 3 * s_mkt)
    stress_months = np.abs(lrets_market) > c_stress

    lrets_winsor = lrets_universe.copy()
    diagnostics: list[WinsorizationDiagnostic] = []
    for ticker in lrets_winsor.columns:
        lrets_asset = lrets_winsor[ticker].copy()
        try:
            alpha, beta = _fit_robust_line(lrets_market, lrets_asset)
        except Exception:  # noqa: BLE001 - if regression is unstable, keep raw returns.
            diagnostics.append(WinsorizationDiagnostic(ticker=ticker, applied=False, reason="robust regression failed"))
            continue

        eps = lrets_asset - (lrets_market * beta + alpha)
        eps_nonstress = eps.loc[~stress_months]
        s_eps = _safe_mad(eps_nonstress)
        if s_eps <= 0:
            diagnostics.append(WinsorizationDiagnostic(ticker=ticker, applied=False, reason="zero residual scale"))
            continue

        kurtosis_res = float(stats.kurtosis(eps_nonstress, fisher=True, nan_policy="omit"))
        kurtosis_gate = (kurtosis_res > KURTOSIS_GATE_THRESHOLD) or (len(eps_nonstress) < 60)
        num_out = int(np.sum(np.abs(eps_nonstress) > 6 * s_eps))
        six_sigma_gate = num_out >= max(2, int(np.floor(len(eps_nonstress) * MAX_CAP)))
        if (not kurtosis_gate) or (not six_sigma_gate):
            diagnostics.append(WinsorizationDiagnostic(ticker=ticker, applied=False, reason="gates did not pass"))
            continue

        cap = max(6 * s_eps, float(np.quantile(np.abs(eps_nonstress), 1 - MAX_CAP)))
        eps_nonstress_winsor = eps_nonstress.clip(lower=-cap, upper=cap)
        eps_winsor = eps.copy()
        eps_winsor.loc[~stress_months] = eps_nonstress_winsor
        lrets_asset_winsor = lrets_market * beta + alpha + eps_winsor

        median_check = abs(float(eps_nonstress_winsor.median() - eps_nonstress.median())) <= SHIFT_THRESHOLD1 * s_eps
        s_eps_winsor = _safe_mad(eps_nonstress_winsor)
        volatility_check = abs((s_eps_winsor - s_eps) / s_eps) <= SHIFT_THRESHOLD2
        alpha_winsor, beta_winsor = _fit_robust_line(lrets_market, lrets_asset_winsor)
        beta_check = abs(beta_winsor - beta) <= SHIFT_THRESHOLD1 * abs(beta) + BETA_ABS_FLOOR
        beta_waiver = (_r_squared(lrets_market, lrets_asset_winsor, alpha_winsor, beta_winsor) - _r_squared(lrets_market, lrets_asset, alpha, beta)) > BETA_WAIVER_THRESHOLD

        if (not median_check) or (not volatility_check) or (not (beta_check or beta_waiver)):
            diagnostics.append(WinsorizationDiagnostic(ticker=ticker, applied=False, reason="integrity check failed"))
            continue

        capped_count = int(np.sum(np.abs(eps_nonstress) > cap))
        lrets_winsor[ticker] = lrets_asset_winsor
        diagnostics.append(WinsorizationDiagnostic(ticker=ticker, applied=True, capped_count=capped_count))

    return WinsorizationResult(returns=lrets_winsor, diagnostics=diagnostics, stress_months=int(stress_months.sum()))


def estimate_risk(lrets_winsor: pd.DataFrame, client: YFinanceClient | None = None) -> RiskEstimate:
    client = client or YFinanceClient()
    lw = LedoitWolf().fit(lrets_winsor)
    covariance = pd.DataFrame(lw.covariance_, index=lrets_winsor.columns, columns=lrets_winsor.columns)
    mkt_caps, warnings = client.market_caps(list(lrets_winsor.columns))
    market_weights = _market_weights_from_caps(mkt_caps, warnings)

    port_var_month = float(market_weights.T @ covariance.to_numpy() @ market_weights)
    port_sig_annual = float(np.sqrt(max(0.0, 12 * port_var_month)))
    risk_aversion = max(RISK_AVERSION_FLOOR, SHARPE_RATIO / port_sig_annual) if port_sig_annual > 0 else RISK_AVERSION_FLOOR
    market_eq_returns = pd.Series(
        risk_aversion * covariance.to_numpy() @ market_weights,
        index=lrets_winsor.columns,
    )

    n_samples = lrets_winsor.shape[0]
    shrink_ratio = _mean_shrinkage_ratio(n_samples)
    mean_returns = lrets_winsor.mean()
    mean_bl = (1 - shrink_ratio) * mean_returns + shrink_ratio * market_eq_returns

    return RiskEstimate(
        mean=mean_bl,
        covariance=covariance,
        covariance_shrinkage=float(lw.shrinkage_),
        mean_shrinkage_ratio=float(shrink_ratio),
        market_weights=pd.Series(market_weights, index=lrets_winsor.columns),
        risk_aversion=float(risk_aversion),
        warnings=warnings,
    )


def _fit_robust_line(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    params = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit().params
    return float(params.iloc[0]), float(params.iloc[1])


def _safe_mad(series: pd.Series) -> float:
    value = float(stats.median_abs_deviation(series, scale="normal", nan_policy="omit"))
    return value if np.isfinite(value) else 0.0


def _r_squared(x: pd.Series, y: pd.Series, alpha: float, beta: float) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        return 0.0
    fitted = beta * x + alpha
    return float(1 - np.sum((y - fitted) ** 2) / ss_tot)


def _market_weights_from_caps(mkt_caps: np.ndarray, warnings: list[str]) -> np.ndarray:
    caps = np.asarray(mkt_caps, dtype=float).copy()
    valid = np.isfinite(caps) & (caps > 0)
    if np.all(valid):
        return caps / float(caps.sum())
    if not np.any(valid):
        warnings.append("No market capitalization data was available; using equal weights for the equilibrium prior.")
        return np.full(len(caps), 1 / len(caps))

    fallback_cap = float(np.median(caps[valid]))
    missing_count = int((~valid).sum())
    caps[~valid] = fallback_cap
    warnings.append(
        f"Market capitalization or fund assets were missing for {missing_count} asset(s); "
        f"using the median available value ({fallback_cap:.2f}) for the equilibrium prior."
    )
    return caps / float(caps.sum())


def _mean_shrinkage_ratio(n_samples: int) -> float:
    numerator = 1 / n_samples - 1 / MAX_SHRINKAGE_SAMPLES
    denominator = 1 / MIN_SHRINKAGE_SAMPLES - 1 / MAX_SHRINKAGE_SAMPLES
    t = min(1.0, max(0.0, numerator / denominator))
    return MIN_SHRINKAGE_RATIO + (MAX_SHRINKAGE_RATIO - MIN_SHRINKAGE_RATIO) * t
