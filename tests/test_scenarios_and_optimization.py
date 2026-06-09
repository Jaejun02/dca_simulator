from __future__ import annotations

import numpy as np

import pytest

from backend.app.optimization import diversified_baseline_weights, feasible_baseline_weights, portfolio_stats, solve_optimizations
from backend.app.scenarios import calculate_horizon, compute_A_B, get_cvar_estimate, monthly_contribution_schedule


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
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    assert len(summaries) == 3
    assert n_min_eff == 3
    assert warnings == []
    for summary in summaries:
        assert np.isclose(sum(item.weight for item in summary.allocations), 1.0)
        assert summary.hhi <= 1 / n_min_eff + 1e-6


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
        solver="CLARABEL",
        per_cadence_contribution=100.0,
    )

    assert warnings == []
    target = next(summary for summary in summaries if summary.key == "target_return")
    assert target.hhi <= 1 / n_min_eff + 1e-6
    assert 0.2 <= target.allocations[0].weight <= 0.5


def test_weight_limits_conflicting_with_hhi_are_rejected() -> None:
    with pytest.raises(ValueError, match="conflict with the HHI diversification rule"):
        diversified_baseline_weights(
            ["A", "B", "C", "D"],
            n_min_eff=3,
            minimum_weights={"A": 0.9},
        )
