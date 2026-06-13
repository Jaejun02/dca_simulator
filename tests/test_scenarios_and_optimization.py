from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

import pytest

import backend.app.optimization as optimization
import backend.app.scenarios as scenarios
from backend.app.optimization import diversified_baseline_weights, feasible_baseline_weights, portfolio_stats, solve_optimizations
from backend.app.risk import RiskEstimate
from backend.app.scenarios import (
    calculate_horizon,
    compute_A_B,
    convergence_terminal_wealth,
    generate_scenario_matrices,
    get_cvar_estimate,
    minimum_scenario_count,
    monthly_contribution_schedule,
)


def test_calculate_horizon_counts_whole_months() -> None:
    assert calculate_horizon("2025-12-05", "2026-12-05") == 12
    assert calculate_horizon("2025-12-05", "2026-12-04") == 11


def test_monthly_contribution_schedule_respects_cadence() -> None:
    schedule = monthly_contribution_schedule(5, 2, 100)

    assert schedule.tolist() == [100.0, 0.0, 100.0, 0.0, 100.0]


def test_compute_A_B_for_zero_return_paths() -> None:
    simulations = np.zeros((2, 3, 2))
    contributions = np.array([100.0, 100.0, 100.0])
    h0 = np.array([10.0, 20.0])

    a, b = compute_A_B(simulations, contributions, h0)

    assert a.tolist() == [30.0, 30.0]
    assert b.tolist() == [[300.0, 300.0], [300.0, 300.0]]


def test_convergence_terminal_wealth_reflects_contribution_cadence() -> None:
    simulations = np.zeros((1, 3, 2))
    h0 = np.array([0.0, 0.0])
    monthly_a, monthly_b = compute_A_B(simulations, np.array([100.0, 100.0, 100.0]), h0)
    quarterly_a, quarterly_b = compute_A_B(simulations, np.array([100.0, 0.0, 0.0]), h0)

    monthly_values = convergence_terminal_wealth(monthly_a, monthly_b)
    quarterly_values = convergence_terminal_wealth(quarterly_a, quarterly_b)

    assert monthly_values.tolist() == [300.0]
    assert quarterly_values.tolist() == [100.0]
    assert not np.allclose(monthly_values, quarterly_values)


def test_minimum_scenario_count_avoids_float_off_by_one() -> None:
    assert minimum_scenario_count(0.50) == 1000
    assert minimum_scenario_count(0.80) == 2500
    assert minimum_scenario_count(0.90) == 5000
    assert minimum_scenario_count(0.95) == 10000


def test_cvar_estimate_uses_lower_tail() -> None:
    values = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [4.0, 0.0]])

    cvar = get_cvar_estimate(values, alpha=0.75)

    assert cvar.tolist() == [1.0, 0.0]


def test_feasible_baseline_weights_respects_min_max() -> None:
    weights = feasible_baseline_weights(
        ["A", "B", "C"],
        minimum_weights={"A": 0.2},
        maximum_weights={"C": 0.3},
    )

    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] >= 0.2
    assert weights[2] <= 0.3


def test_portfolio_stats_reports_tail_wealth() -> None:
    a = np.zeros(4)
    b = np.array([[100, 90], [110, 80], [120, 70], [130, 60]], dtype=float)
    weights = np.array([1.0, 0.0])

    stats = portfolio_stats(a, b, weights, alpha=0.75)

    assert stats.mean_terminal_wealth == 115.0
    assert stats.tail_wealth_cvar == 100.0


def test_solve_optimizations_returns_three_summaries() -> None:
    rng = np.random.default_rng(7)
    tickers = ["A", "B", "C", "D"]
    a = np.full(30, 1000.0)
    b = rng.normal(loc=400.0, scale=25.0, size=(30, 4))

    summaries, warnings, n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1400.0,
        cvar_limit_ratio=None,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    assert len(summaries) == 3
    assert n_min_eff == 3
    assert warnings == []
    for summary in summaries:
        assert np.isclose(sum(item.weight for item in summary.allocations), 1.0)
        assert summary.hhi <= 1 / n_min_eff + 1e-6
        assert summary.cvar_limit_satisfied is None
        assert summary.cvar_limit_tail_wealth is None


def test_cvar_limit_status_is_true_when_satisfied() -> None:
    tickers = ["A", "B", "C", "D"]
    a = np.full(30, 1000.0)
    b = np.full((30, 4), 100.0)

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1000.0,
        cvar_limit_ratio=0.05,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    assert warnings == []
    for summary in summaries:
        assert summary.cvar_limit_satisfied is True
        assert summary.cvar_limit_tail_wealth == 950.0


def test_user_weight_limits_are_combined_with_hhi() -> None:
    tickers = ["A", "B", "C", "D"]
    a = np.full(20, 1000.0)
    b = np.tile(np.array([[500.0, 100.0, 90.0, 80.0]]), (20, 1))

    summaries, warnings, n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1500.0,
        cvar_limit_ratio=None,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights={"A": 0.2},
        maximum_weights={"A": 0.5},
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    assert warnings == []
    target = next(summary for summary in summaries if summary.key == "target_return")
    assert target.hhi <= 1 / n_min_eff + 1e-6
    assert 0.2 <= target.allocations[0].weight <= 0.5


def test_min_effective_assets_override_relaxes_three_asset_hhi() -> None:
    tickers = ["A", "B", "C"]
    a = np.zeros(40)
    b = np.tile(np.array([[1000.0, 100.0, 100.0]]), (40, 1))

    default_summaries, default_warnings, default_n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.8,
        capital_base=1000.0,
        cvar_limit_ratio=None,
        cvar_gamma=0.5,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )
    override_summaries, override_warnings, override_n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.8,
        capital_base=1000.0,
        cvar_limit_ratio=None,
        cvar_gamma=0.5,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=2,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    default_target = next(summary for summary in default_summaries if summary.key == "target_return")
    override_target = next(summary for summary in override_summaries if summary.key == "target_return")
    assert default_warnings == []
    assert override_warnings == []
    assert default_n_min_eff == 3
    assert override_n_min_eff == 2
    assert np.allclose([item.weight for item in default_target.allocations], np.full(3, 1 / 3), atol=1e-5)
    assert override_target.allocations[0].weight > 0.45
    assert override_target.hhi <= 1 / override_n_min_eff + 1e-6


def test_unconstrained_minimum_risk_falls_back_if_cvar_is_worse_than_benchmark(monkeypatch) -> None:
    def bad_minimum_risk(*_args, **_kwargs) -> optimization.OptimizationResult:
        return optimization.OptimizationResult(
            weights=np.array([0.5, 1 / 6, 1 / 6, 1 / 6]),
            info={"status": "optimal", "solver_used": "mock"},
        )

    monkeypatch.setattr(optimization, "minimize_cvar_weights", bad_minimum_risk)
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(100)
    b = np.zeros((100, 4))
    b[:95, 0] = 2000.0
    b[95:, 0] = 0.0
    b[:, 1:] = 400.0

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.95,
        capital_base=400.0,
        cvar_limit_ratio=None,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    minimum_risk = next(summary for summary in summaries if summary.key == "minimum_risk")
    assert minimum_risk.used_fallback is True
    assert minimum_risk.status == "fallback"
    assert [round(item.weight, 6) for item in minimum_risk.allocations] == [0.25, 0.25, 0.25, 0.25]
    assert any("unconstrained CVaR minimization" in warning for warning in warnings)


def test_minimum_risk_with_cvar_limit_does_not_apply_benchmark_fallback(monkeypatch) -> None:
    def bad_minimum_risk(*_args, **_kwargs) -> optimization.OptimizationResult:
        return optimization.OptimizationResult(
            weights=np.array([0.5, 1 / 6, 1 / 6, 1 / 6]),
            info={"status": "optimal", "solver_used": "mock"},
        )

    monkeypatch.setattr(optimization, "minimize_cvar_weights", bad_minimum_risk)
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(100)
    b = np.zeros((100, 4))
    b[:95, 0] = 2000.0
    b[95:, 0] = 0.0
    b[:, 1:] = 400.0

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.95,
        capital_base=400.0,
        cvar_limit_ratio=0.1,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    minimum_risk = next(summary for summary in summaries if summary.key == "minimum_risk")
    assert minimum_risk.used_fallback is False
    assert minimum_risk.status == "optimal"
    assert [round(item.weight, 6) for item in minimum_risk.allocations] == [0.5, 0.166667, 0.166667, 0.166667]
    assert not any("unconstrained CVaR minimization" in warning for warning in warnings)
    assert any("Minimum Risk has higher tail loss than the benchmark" in warning for warning in warnings)


def test_minimum_risk_reports_unachievable_cvar_limit_without_fallback() -> None:
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(30)
    b = np.full((30, 4), 100.0)

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1000.0,
        cvar_limit_ratio=0.05,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    minimum_risk = next(summary for summary in summaries if summary.key == "minimum_risk")
    assert minimum_risk.used_fallback is False
    assert minimum_risk.cvar_limit_satisfied is False
    assert minimum_risk.cvar_limit_tail_wealth == 950.0
    assert any("lowest-CVaR allocation" in warning for warning in warnings)


def test_minimum_risk_cvar_warning_reflects_fallback(monkeypatch) -> None:
    def failing_minimum_risk(*_args, **_kwargs) -> optimization.OptimizationResult:
        raise RuntimeError("forced min failure")

    monkeypatch.setattr(optimization, "minimize_cvar_weights", failing_minimum_risk)
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(30)
    b = np.full((30, 4), 100.0)

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1000.0,
        cvar_limit_ratio=0.05,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    minimum_risk = next(summary for summary in summaries if summary.key == "minimum_risk")
    assert minimum_risk.used_fallback is True
    assert any("Minimum Risk fallback allocation does not satisfy" in warning for warning in warnings)
    assert not any("Minimum Risk is the lowest-CVaR allocation" in warning for warning in warnings)


def test_target_return_can_keep_higher_cvar_than_benchmark_with_warning() -> None:
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(100)
    b = np.zeros((100, 4))
    b[:95, 0] = 2000.0
    b[95:, 0] = 0.0
    b[:, 1:] = 400.0

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.95,
        capital_base=400.0,
        cvar_limit_ratio=None,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    target = next(summary for summary in summaries if summary.key == "target_return")
    benchmark = next(summary for summary in summaries if summary.key == "benchmark")
    assert target.used_fallback is False
    assert target.stats.loss_cvar > benchmark.stats.loss_cvar
    assert any("Target Return has higher tail loss than the benchmark" in warning for warning in warnings)


def test_solve_cvxpy_problem_reports_infeasible_status() -> None:
    x = cp.Variable()
    problem = cp.Problem(cp.Minimize(x), [x >= 1.0, x <= 0.0])

    with pytest.raises(optimization.OptimizationStatusError, match="infeasible"):
        optimization.solve_cvxpy_problem(problem, solver="CLARABEL")


def test_hard_cvar_cap_fallback_warning_is_explicit() -> None:
    tickers = ["A", "B", "C", "D"]
    a = np.zeros(30)
    b = np.full((30, 4), 100.0)

    summaries, warnings, _n_min_eff = solve_optimizations(
        tickers=tickers,
        a=a,
        b=b,
        cvar_alpha=0.9,
        capital_base=1000.0,
        cvar_limit_ratio=0.05,
        cvar_gamma=2.0,
        entropy_tau=0.0,
        minimum_weights=None,
        maximum_weights=None,
        requested_min_effective_assets=None,
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    target = next(summary for summary in summaries if summary.key == "target_return")
    assert target.used_fallback is True
    assert target.cvar_limit_satisfied is False
    assert any("could not satisfy the requested CVaR limit" in warning for warning in warnings)
    assert any("Target Return allocation does not satisfy the requested CVaR limit" in warning for warning in warnings)
    assert not any("No compatible CVXPY solver" in warning for warning in warnings)


def test_high_alpha_runs_initial_batch_even_above_max_scenarios(monkeypatch) -> None:
    monkeypatch.setattr(scenarios, "MIN_TAIL_SCENARIO_NUM", 2)
    returns = pd.DataFrame(
        np.zeros((61, 2)),
        columns=["A", "B"],
        index=pd.period_range("2019-01", periods=61, freq="M"),
    )
    risk = RiskEstimate(
        mean=pd.Series([0.0, 0.0], index=["A", "B"]),
        covariance=pd.DataFrame(np.eye(2) * 0.01, index=["A", "B"], columns=["A", "B"]),
        covariance_shrinkage=0.0,
        mean_shrinkage_ratio=0.0,
        market_weights=pd.Series([0.5, 0.5], index=["A", "B"]),
        risk_aversion=1.0,
    )

    result = generate_scenario_matrices(
        lrets_winsor=returns,
        risk=risk,
        horizon=1,
        monthly_contributions=np.array([100.0]),
        h0=np.array([0.0, 0.0]),
        cvar_alpha=0.999,
        random_seed=123,
        max_scenarios=100,
    )

    assert result.scenario_count == 2000
    assert result.scenario_count > 100


def test_scenario_convergence_uses_dca_terminal_wealth(monkeypatch) -> None:
    captured_values: list[np.ndarray] = []
    original_get_cvar = scenarios.get_cvar_estimate

    def capture_get_cvar(values: np.ndarray, alpha: float) -> np.ndarray:
        captured_values.append(np.asarray(values, dtype=float).copy())
        return original_get_cvar(values, alpha)

    monkeypatch.setattr(scenarios, "get_cvar_estimate", capture_get_cvar)
    returns = pd.DataFrame(
        np.zeros((61, 2)),
        columns=["A", "B"],
        index=pd.period_range("2019-01", periods=61, freq="M"),
    )
    risk = RiskEstimate(
        mean=pd.Series([0.0, 0.0], index=["A", "B"]),
        covariance=pd.DataFrame(np.eye(2) * 0.01, index=["A", "B"], columns=["A", "B"]),
        covariance_shrinkage=0.0,
        mean_shrinkage_ratio=0.0,
        market_weights=pd.Series([0.5, 0.5], index=["A", "B"]),
        risk_aversion=1.0,
    )

    result = generate_scenario_matrices(
        lrets_winsor=returns,
        risk=risk,
        horizon=2,
        monthly_contributions=np.array([100.0, 0.0]),
        h0=np.array([10.0, 20.0]),
        cvar_alpha=0.5,
        random_seed=123,
    )

    expected = result.a + result.b @ np.array([0.5, 0.5])
    assert np.allclose(result.convergence_values, expected)
    assert np.allclose(captured_values[-1].flatten(), expected)
    assert not np.allclose(result.convergence_values, 1.0)


def test_weight_limits_conflicting_with_hhi_are_rejected() -> None:
    with pytest.raises(ValueError, match="conflict with the HHI diversification rule"):
        diversified_baseline_weights(
            ["A", "B", "C", "D"],
            n_min_eff=3,
            minimum_weights={"A": 0.9},
        )
