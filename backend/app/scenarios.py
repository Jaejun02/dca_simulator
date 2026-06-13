from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from backend.app.constants import (
    DOF_POOL_QUANTILE,
    KAPPA_MIN,
    KURTOSIS_THRESHOLD,
    MAX_BLOCK_LENGTH,
    MAX_DOF,
    MAX_SCENARIO_NUM,
    MIN_BLOCK_LENGTH,
    MIN_BOOTSTRAP_WINDOW,
    MIN_DOF,
    MIN_TAIL_SCENARIO_NUM,
)
from backend.app.risk import RiskEstimate


@dataclass
class ScenarioMatrixResult:
    a: np.ndarray
    b: np.ndarray
    convergence_values: np.ndarray
    engine: str
    scenario_count: int
    converged: bool
    cvar_half: np.ndarray
    cvar_full: np.ndarray
    cvar_diff: np.ndarray
    warnings: list[str]


def calculate_horizon(start_date: str, objective_date: str) -> int:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(objective_date)
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if start + pd.DateOffset(months=months) > end:
        months -= 1
    if months <= 0:
        raise ValueError("Objective date must leave at least one contribution month.")
    return int(months)


def monthly_contribution_schedule(horizon: int, cadence: int, amount: float) -> np.ndarray:
    schedule = np.zeros(horizon, dtype=float)
    schedule[::cadence] = amount
    return schedule


def compute_A_B(simulations: np.ndarray, monthly_contributions: np.ndarray, h0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    simulations = np.asarray(simulations, dtype=float)
    n, horizon, assets = simulations.shape
    monthly_contributions = np.asarray(monthly_contributions, dtype=float)
    h0 = np.asarray(h0, dtype=float)
    if monthly_contributions.shape[0] != horizon:
        raise ValueError("Monthly contribution schedule must match the simulation horizon.")
    if h0.shape[0] != assets:
        raise ValueError("Initial holdings must match the number of simulated assets.")
    g_full = np.exp(simulations.sum(axis=1))
    a = (g_full * h0[np.newaxis, :]).sum(axis=1)
    g_suffix = np.exp(simulations[:, ::-1, :].cumsum(axis=1)[:, ::-1, :])
    b = (g_suffix * monthly_contributions[np.newaxis, :, np.newaxis]).sum(axis=1)
    return a, b


def convergence_terminal_wealth(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if b_arr.ndim != 2:
        raise ValueError("Contribution potential matrix must be two-dimensional.")
    if a_arr.shape[0] != b_arr.shape[0]:
        raise ValueError("Legacy wealth vector must match contribution potential scenarios.")
    equal_weights = np.full(b_arr.shape[1], 1.0 / b_arr.shape[1], dtype=float)
    return a_arr + b_arr @ equal_weights


def minimum_scenario_count(cvar_alpha: float) -> int:
    tail_probability = round(1.0 - cvar_alpha, 12)
    if tail_probability <= 0:
        raise ValueError("CVaR alpha must be below 1.0.")
    return max(1000, int(np.ceil(MIN_TAIL_SCENARIO_NUM / tail_probability)))


class ScenarioGenerator:
    def __init__(
        self,
        lrets_winsor: pd.DataFrame,
        risk: RiskEstimate,
        horizon: int,
        random_seed: int,
    ) -> None:
        self.lrets_winsor = lrets_winsor
        self.risk = risk
        self.horizon = horizon
        self.rng = np.random.default_rng(seed=random_seed)
        self.assets = lrets_winsor.shape[1]
        self.short_horizon = horizon <= 36
        self._bootstrap_window = self._build_bootstrap_window()
        self._break_prob = 1 / min(MAX_BLOCK_LENGTH, max(MIN_BLOCK_LENGTH, int(horizon / 2)))
        self._corr = self._build_correlation()
        self._nu_copula = self._copula_degrees_of_freedom()
        self._adaptive_dist = self._build_adaptive_distributions()

    @property
    def engine_name(self) -> str:
        return "stationary_bootstrap" if self.short_horizon else "t_copula"

    def generate(self) -> np.ndarray:
        return self._generate_bootstrap() if self.short_horizon else self._generate_copula()

    def _build_bootstrap_window(self) -> pd.DataFrame:
        t_window = min(self.lrets_winsor.shape[0], max(MIN_BOOTSTRAP_WINDOW, self.horizon * 3))
        return self.lrets_winsor.tail(t_window).copy()

    def _generate_bootstrap(self) -> np.ndarray:
        sampled = []
        while len(sampled) < self.horizon:
            cur_idx = int(self.rng.integers(0, self._bootstrap_window.shape[0]))
            sampled.append(self._bootstrap_window.iloc[cur_idx])
            while self.rng.binomial(1, self._break_prob) == 0 and len(sampled) < self.horizon:
                cur_idx = (cur_idx + 1) % self._bootstrap_window.shape[0]
                sampled.append(self._bootstrap_window.iloc[cur_idx])
        return np.asarray(sampled, dtype=float)

    def _build_correlation(self) -> np.ndarray:
        cov = self.risk.covariance.to_numpy(dtype=float)
        scale = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        corr = cov / np.outer(scale, scale)
        corr = np.nan_to_num((corr + corr.T) / 2, nan=0.0, posinf=0.0, neginf=0.0)
        corr = np.clip(corr, -0.999, 0.999)
        np.fill_diagonal(corr, 1.0)
        return corr + np.eye(corr.shape[0]) * 1e-10

    def _copula_degrees_of_freedom(self) -> float:
        kurtosis_values = [stats.kurtosis(self.lrets_winsor[col], fisher=True) for col in self.lrets_winsor.columns]
        k_pool = float(np.quantile(kurtosis_values, DOF_POOL_QUANTILE))
        if k_pool <= 0:
            return float(MAX_DOF)
        return float(min(MAX_DOF, max(MIN_DOF, 6 / max(k_pool, KAPPA_MIN) + 4)))

    def _build_adaptive_distributions(self) -> list[tuple[str, float, float, float | None]]:
        data_length = self.lrets_winsor.shape[0]
        kurtosis_threshold = KURTOSIS_THRESHOLD * np.sqrt(24 / data_length)
        dists: list[tuple[str, float, float, float | None]] = []
        for ticker in self.lrets_winsor.columns:
            k_ticker = float(stats.kurtosis(self.lrets_winsor[ticker], fisher=True))
            loc = float(self.risk.mean[ticker])
            sigma = float(np.sqrt(max(self.risk.covariance.loc[ticker, ticker], 1e-12)))
            if k_ticker > kurtosis_threshold:
                nu = float(min(MAX_DOF, max(MIN_DOF, 6 / max(k_ticker, KAPPA_MIN) + 4)))
                scale = sigma * np.sqrt((nu - 2) / nu)
                dists.append(("student_t", loc, scale, nu))
            else:
                dists.append(("normal", loc, sigma, None))
        return dists

    def _generate_copula(self) -> np.ndarray:
        y = self.rng.multivariate_normal(mean=np.zeros(self.assets), cov=self._corr, size=self.horizon)
        w = self.rng.chisquare(df=self._nu_copula, size=self.horizon)
        t_values = y / np.sqrt(w[:, np.newaxis] / self._nu_copula)
        uniforms = np.clip(stats.t.cdf(t_values, df=self._nu_copula), 1e-12, 1 - 1e-12)
        scenario = np.zeros_like(uniforms)
        for idx, (kind, loc, scale, nu) in enumerate(self._adaptive_dist):
            if kind == "student_t":
                scenario[:, idx] = stats.t.ppf(uniforms[:, idx], df=nu, loc=loc, scale=scale)
            else:
                scenario[:, idx] = stats.norm.ppf(uniforms[:, idx], loc=loc, scale=scale)
        return scenario


def generate_scenario_matrices(
    lrets_winsor: pd.DataFrame,
    risk: RiskEstimate,
    horizon: int,
    monthly_contributions: np.ndarray,
    h0: np.ndarray,
    cvar_alpha: float,
    random_seed: int,
    progress: callable | None = None,
    max_scenarios: int = MAX_SCENARIO_NUM,
) -> ScenarioMatrixResult:
    generator = ScenarioGenerator(lrets_winsor, risk, horizon, random_seed)
    min_scenarios = minimum_scenario_count(cvar_alpha)
    cur_scenario_num = min_scenarios
    a_values: list[float] = []
    b_values: list[np.ndarray] = []
    warnings: list[str] = []

    while True:
        for _ in range(cur_scenario_num - len(a_values)):
            scenario = generator.generate()
            a_single, b_single = _compute_single_A_B(scenario, monthly_contributions, h0)
            a_values.append(a_single)
            b_values.append(b_single)
        convergence_arr = convergence_terminal_wealth(
            np.asarray(a_values, dtype=float),
            np.asarray(b_values, dtype=float),
        )[:, np.newaxis]
        cvar_half = get_cvar_estimate(convergence_arr[: cur_scenario_num // 2, :], alpha=cvar_alpha)
        cvar_full = get_cvar_estimate(convergence_arr, alpha=cvar_alpha)
        diff = np.abs(cvar_half - cvar_full)
        converged = bool(np.all(diff <= 0.01 * np.maximum(1.0, np.abs(cvar_full))))
        if progress is not None:
            progress(f"Generated {cur_scenario_num:,} {generator.engine_name.replace('_', ' ')} scenarios.")
        if converged:
            break
        if cur_scenario_num >= max_scenarios:
            warnings.append("Scenario convergence did not reach the 1% CVaR stability target before the maximum scenario count.")
            break
        cur_scenario_num = min(cur_scenario_num * 2, max_scenarios)

    return ScenarioMatrixResult(
        a=np.asarray(a_values, dtype=float),
        b=np.asarray(b_values, dtype=float),
        convergence_values=convergence_terminal_wealth(
            np.asarray(a_values, dtype=float),
            np.asarray(b_values, dtype=float),
        ),
        engine=generator.engine_name,
        scenario_count=len(a_values),
        converged=converged,
        cvar_half=cvar_half,
        cvar_full=cvar_full,
        cvar_diff=diff,
        warnings=warnings,
    )


def get_cvar_estimate(exp_rets: np.ndarray, alpha: float) -> np.ndarray:
    exp_rets = np.asarray(exp_rets, dtype=float)
    var_estimates = np.quantile(exp_rets, 1 - alpha, axis=0)
    cvar_values = []
    for idx in range(exp_rets.shape[1]):
        tail = exp_rets[:, idx][exp_rets[:, idx] <= var_estimates[idx]]
        cvar_values.append(float(np.mean(tail)) if len(tail) else float(var_estimates[idx]))
    return np.asarray(cvar_values, dtype=float)


def _compute_single_A_B(scenario: np.ndarray, monthly_contributions: np.ndarray, h0: np.ndarray) -> tuple[float, np.ndarray]:
    g_full = np.exp(scenario.sum(axis=0))
    a = float((g_full * h0).sum())
    g_suffix = np.exp(scenario[::-1, :].cumsum(axis=0)[::-1, :])
    b = (g_suffix * monthly_contributions[:, np.newaxis]).sum(axis=0)
    return a, b
