from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from backend.app.models import AllocationItem, OptimizationSummary, PortfolioStats


@dataclass
class OptimizationResult:
    weights: np.ndarray
    info: dict[str, float | str | None]
    used_fallback: bool = False


class OptimizationStatusError(cp.SolverError):
    def __init__(self, solver_name: str, status: str) -> None:
        self.solver_name = solver_name
        self.status = status
        super().__init__(f"solver {solver_name} returned status {status}")


class NoCompatibleSolverError(cp.SolverError):
    pass


def min_effective_assets(asset_count: int) -> int:
    return min(max(3, int(np.ceil(asset_count / 2))), asset_count)


def solve_optimizations(
    tickers: list[str],
    a: np.ndarray,
    b: np.ndarray,
    cvar_alpha: float,
    capital_base: float,
    cvar_limit_ratio: float | None,
    cvar_gamma: float,
    entropy_tau: float,
    minimum_weights: dict[str, float] | None,
    maximum_weights: dict[str, float] | None,
    requested_min_effective_assets: int | None,
    solver: str,
    per_cadence_contribution: float,
) -> tuple[list[OptimizationSummary], list[str], int]:
    n_min_eff = requested_min_effective_assets or min_effective_assets(len(tickers))
    warnings: list[str] = []
    tail_wealth_limit = capital_base * (1 - cvar_limit_ratio) if cvar_limit_ratio is not None else None
    benchmark_weights = diversified_baseline_weights(tickers, n_min_eff, minimum_weights, maximum_weights)
    benchmark = _summary(
        key="benchmark",
        label="Benchmark",
        tickers=tickers,
        weights=benchmark_weights,
        a=a,
        b=b,
        alpha=cvar_alpha,
        per_cadence_contribution=per_cadence_contribution,
        cvar_limit_tail_wealth=tail_wealth_limit,
    )
    benchmark_loss_cvar = benchmark.stats.loss_cvar

    cvar_cap = -tail_wealth_limit if tail_wealth_limit is not None else None
    min_result = _safe_optimize(
        "minimum_risk",
        minimize_cvar_weights,
        tickers,
        a,
        b,
        cvar_alpha,
        capital_base,
        n_min_eff,
        minimum_weights,
        maximum_weights,
        solver,
        entropy_tau,
        cvar_cap,
        cvar_gamma,
        benchmark_weights,
        warnings,
    )
    target_result = _safe_optimize(
        "target_return",
        maximize_cvar_weights,
        tickers,
        a,
        b,
        cvar_alpha,
        capital_base,
        n_min_eff,
        minimum_weights,
        maximum_weights,
        solver,
        entropy_tau,
        cvar_cap,
        cvar_gamma,
        benchmark_weights,
        warnings,
    )

    min_summary = _summary(
        key="minimum_risk",
        label="Minimum Risk",
        tickers=tickers,
        weights=min_result.weights,
        a=a,
        b=b,
        alpha=cvar_alpha,
        per_cadence_contribution=per_cadence_contribution,
        cvar_limit_tail_wealth=tail_wealth_limit,
        solver_used=str(min_result.info.get("solver_used")) if min_result.info.get("solver_used") else None,
        status=str(min_result.info.get("status")) if min_result.info.get("status") else None,
        used_fallback=min_result.used_fallback,
    )
    if (
        cvar_limit_ratio is None
        and not min_summary.used_fallback
        and min_summary.stats.loss_cvar > benchmark_loss_cvar + 1e-6
    ):
        warnings.append(
            "Minimum Risk produced higher tail loss than the benchmark in an unconstrained CVaR minimization; "
            "using benchmark fallback."
        )
        min_summary = _summary(
            key="minimum_risk",
            label="Minimum Risk",
            tickers=tickers,
            weights=benchmark_weights,
            a=a,
            b=b,
            alpha=cvar_alpha,
            per_cadence_contribution=per_cadence_contribution,
            cvar_limit_tail_wealth=tail_wealth_limit,
            status="fallback",
            used_fallback=True,
        )

    target_summary = _summary(
        key="target_return",
        label="Target Return",
        tickers=tickers,
        weights=target_result.weights,
        a=a,
        b=b,
        alpha=cvar_alpha,
        per_cadence_contribution=per_cadence_contribution,
        cvar_limit_tail_wealth=tail_wealth_limit,
        solver_used=str(target_result.info.get("solver_used")) if target_result.info.get("solver_used") else None,
        status=str(target_result.info.get("status")) if target_result.info.get("status") else None,
        used_fallback=target_result.used_fallback,
    )

    summaries = [min_summary, target_summary, benchmark]
    if tail_wealth_limit is not None:
        _warn_if_cvar_limit_not_met(min_summary, tail_wealth_limit, warnings)
        _warn_if_cvar_limit_not_met(target_summary, tail_wealth_limit, warnings)
    for summary in summaries[:2]:
        if summary.stats.loss_cvar > benchmark_loss_cvar + 1e-6:
            warnings.append(f"{summary.label} has higher tail loss than the benchmark; review constraints and inputs.")
    return summaries, warnings, n_min_eff


def feasible_baseline_weights(
    tickers: list[str],
    minimum_weights: dict[str, float] | None = None,
    maximum_weights: dict[str, float] | None = None,
) -> np.ndarray:
    minimum = np.asarray([float((minimum_weights or {}).get(ticker, 0.0)) for ticker in tickers], dtype=float)
    maximum = np.asarray([float((maximum_weights or {}).get(ticker, 1.0)) for ticker in tickers], dtype=float)
    if np.any(minimum < 0) or np.any(maximum < 0) or np.any(minimum > maximum):
        raise ValueError("Weight constraints are infeasible.")
    if minimum.sum() > 1 + 1e-9 or maximum.sum() < 1 - 1e-9:
        raise ValueError("Weight constraints cannot sum to 100%.")
    weights = minimum.copy()
    remaining = 1.0 - weights.sum()
    while remaining > 1e-12:
        capacity = maximum - weights
        active = capacity > 1e-12
        if not np.any(active):
            break
        addition = min(remaining / active.sum(), float(capacity[active].min()))
        weights[active] += addition
        remaining = 1.0 - weights.sum()
    return weights / weights.sum()


def diversified_baseline_weights(
    tickers: list[str],
    n_min_eff: int,
    minimum_weights: dict[str, float] | None = None,
    maximum_weights: dict[str, float] | None = None,
) -> np.ndarray:
    minimum = np.asarray([float((minimum_weights or {}).get(ticker, 0.0)) for ticker in tickers], dtype=float)
    maximum = np.asarray([float((maximum_weights or {}).get(ticker, 1.0)) for ticker in tickers], dtype=float)
    weights = cp.Variable(len(tickers))
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(weights)),
        [
            weights >= minimum,
            weights <= maximum,
            weights >= 0,
            cp.sum(weights) == 1.0,
        ],
    )
    try:
        solve_cvxpy_problem(problem, solver="CLARABEL")
    except OptimizationStatusError as exc:
        raise ValueError(
            "Weight constraints are infeasible before optimization "
            f"(solver {exc.solver_name} status: {exc.status})."
        ) from exc
    if weights.value is None:
        raise ValueError("Weight constraints are infeasible before optimization.")
    baseline = np.asarray(weights.value, dtype=float).flatten()
    hhi = float(np.sum(baseline**2))
    if hhi > 1.0 / float(n_min_eff) + 1e-6:
        raise ValueError(
            "Weight constraints conflict with the HHI diversification rule. "
            f"Minimum achievable effective assets is {1 / hhi:.2f}, but at least {n_min_eff} are required."
        )
    return baseline / baseline.sum()


def terminal_wealth(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=float) + np.asarray(b, dtype=float) @ np.asarray(weights, dtype=float)


def portfolio_stats(a: np.ndarray, b: np.ndarray, weights: np.ndarray, alpha: float) -> PortfolioStats:
    wealth = terminal_wealth(a, b, weights)
    losses = -wealth
    var_loss = float(np.quantile(losses, alpha))
    tail_losses = losses[losses >= var_loss]
    loss_cvar = float(np.mean(tail_losses)) if len(tail_losses) else var_loss
    return PortfolioStats(
        mean_terminal_wealth=float(np.mean(wealth)),
        median_terminal_wealth=float(np.median(wealth)),
        p05_terminal_wealth=float(np.quantile(wealth, 0.05)),
        tail_wealth_cvar=-loss_cvar,
        loss_cvar=loss_cvar,
    )


def minimize_cvar_weights(
    a: np.ndarray,
    b: np.ndarray,
    cvar_alpha: float,
    wealth_scale: float,
    n_min_eff: int,
    tickers: list[str],
    minimum_weights: dict[str, float] | None,
    maximum_weights: dict[str, float] | None,
    solver: str,
    entropy_tau: float,
    _cvar_cap: float | None = None,
    _cvar_gamma: float = 2.0,
) -> OptimizationResult:
    a_scaled, b_scaled = np.asarray(a) / wealth_scale, np.asarray(b) / wealth_scale
    n, assets = b_scaled.shape
    w = cp.Variable(assets, nonneg=True)
    z = cp.Variable()
    u = cp.Variable(n, nonneg=True)
    wealth = a_scaled + b_scaled @ w
    losses = -wealth
    constraints = _constraints(w, u, losses, z, n_min_eff, tickers, minimum_weights, maximum_weights)
    cvar = z + (1.0 / ((1.0 - cvar_alpha) * n)) * cp.sum(u)
    entropy = cp.sum(cp.entr(w)) if entropy_tau > 0 else 0
    problem = cp.Problem(cp.Minimize(cvar - entropy_tau * entropy), constraints)
    _, solver_used = solve_cvxpy_problem(problem, solver=solver)
    weights = np.array(w.value).flatten()
    return OptimizationResult(
        weights=weights,
        info={"status": problem.status, "solver_used": solver_used, "cvar_value": float(cvar.value * wealth_scale)},
    )


def maximize_cvar_weights(
    a: np.ndarray,
    b: np.ndarray,
    cvar_alpha: float,
    wealth_scale: float,
    n_min_eff: int,
    tickers: list[str],
    minimum_weights: dict[str, float] | None,
    maximum_weights: dict[str, float] | None,
    solver: str,
    entropy_tau: float,
    cvar_cap: float | None = None,
    cvar_gamma: float = 2.0,
) -> OptimizationResult:
    a_scaled, b_scaled = np.asarray(a) / wealth_scale, np.asarray(b) / wealth_scale
    cap_scaled = cvar_cap / wealth_scale if cvar_cap is not None else None
    n, assets = b_scaled.shape
    w = cp.Variable(assets, nonneg=True)
    z = cp.Variable()
    u = cp.Variable(n, nonneg=True)
    wealth = a_scaled + b_scaled @ w
    losses = -wealth
    constraints = _constraints(w, u, losses, z, n_min_eff, tickers, minimum_weights, maximum_weights)
    cvar = z + (1.0 / ((1.0 - cvar_alpha) * n)) * cp.sum(u)
    entropy = cp.sum(cp.entr(w)) if entropy_tau > 0 else 0
    mean_wealth = cp.sum(wealth) / n
    if cap_scaled is not None:
        constraints.append(cvar <= cap_scaled)
        objective = cp.Maximize(mean_wealth + entropy_tau * entropy)
    else:
        objective = cp.Maximize(mean_wealth - cvar_gamma * cvar + entropy_tau * entropy)
    problem = cp.Problem(objective, constraints)
    _, solver_used = solve_cvxpy_problem(problem, solver=solver)
    weights = np.array(w.value).flatten()
    return OptimizationResult(
        weights=weights,
        info={
            "status": problem.status,
            "solver_used": solver_used,
            "cvar_value": float(cvar.value * wealth_scale),
            "mean_wealth_value": float(mean_wealth.value * wealth_scale),
        },
    )


def solve_cvxpy_problem(problem: cp.Problem, solver: str = "CLARABEL", max_iter: int = 50_000) -> tuple[float, str]:
    preferred = str(solver).upper()
    fallback_solvers = [preferred] + [name for name in ("CLARABEL", "ECOS", "SCS") if name != preferred]
    installed = set(cp.installed_solvers())
    last_error: Exception | None = None
    last_status: tuple[str, str] | None = None
    for solver_name in fallback_solvers:
        if solver_name not in installed:
            continue
        try:
            if solver_name == "CLARABEL":
                result = problem.solve(solver=solver_name, max_iter=max_iter)
            elif solver_name == "SCS":
                result = problem.solve(solver=solver_name, max_iters=max_iter, eps=1e-5)
            else:
                result = problem.solve(solver=solver_name, max_iters=max_iter)
        except cp.SolverError as exc:
            last_error = exc
            continue
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            return float(result), solver_name
        last_status = (solver_name, str(problem.status or "unknown"))
    if last_status is not None:
        solver_name, status = last_status
        raise OptimizationStatusError(solver_name=solver_name, status=status)
    if last_error is not None:
        raise last_error
    raise NoCompatibleSolverError(
        "No compatible CVXPY solver is installed. "
        f"Tried {', '.join(fallback_solvers)}; installed solvers are {', '.join(sorted(installed)) or 'none'}."
    )


def _constraints(
    w: cp.Variable,
    u: cp.Variable,
    losses: cp.Expression,
    z: cp.Variable,
    n_min_eff: int,
    tickers: list[str],
    minimum_weights: dict[str, float] | None,
    maximum_weights: dict[str, float] | None,
) -> list[cp.Constraint]:
    constraints: list[cp.Constraint] = [
        u >= losses - z * np.ones(losses.shape[0]),
        u >= 0,
        cp.sum(w) == 1.0,
        cp.sum_squares(w) <= 1.0 / float(n_min_eff),
    ]
    if minimum_weights is not None:
        constraints.append(w >= np.asarray([minimum_weights.get(ticker, 0.0) for ticker in tickers], dtype=float))
    if maximum_weights is not None:
        constraints.append(w <= np.asarray([maximum_weights.get(ticker, 1.0) for ticker in tickers], dtype=float))
    return constraints


def _safe_optimize(
    key: str,
    optimizer: callable,
    tickers: list[str],
    a: np.ndarray,
    b: np.ndarray,
    cvar_alpha: float,
    capital_base: float,
    n_min_eff: int,
    minimum_weights: dict[str, float] | None,
    maximum_weights: dict[str, float] | None,
    solver: str,
    entropy_tau: float,
    cvar_cap: float | None,
    cvar_gamma: float,
    benchmark_weights: np.ndarray,
    warnings: list[str],
) -> OptimizationResult:
    try:
        result = optimizer(
            a,
            b,
            cvar_alpha,
            capital_base,
            n_min_eff,
            tickers,
            minimum_weights,
            maximum_weights,
            solver,
            entropy_tau,
            cvar_cap,
            cvar_gamma,
        )
        if np.sum(result.weights**2) > 1 / n_min_eff + 1e-6:
            warnings.append(
                f"{_optimization_label(key)} solver output violated the HHI diversification constraint; "
                "using benchmark fallback."
            )
            return OptimizationResult(weights=benchmark_weights, info={"status": "fallback"}, used_fallback=True)
        return result
    except OptimizationStatusError as exc:
        if cvar_cap is not None and key == "target_return":
            warnings.append(
                "Target Return optimization could not satisfy the requested CVaR limit with the current assets "
                f"and constraints (solver {exc.solver_name} status: {exc.status}); using benchmark fallback."
            )
        else:
            warnings.append(
                f"{_optimization_label(key)} optimization did not find a feasible optimum under the current "
                f"weight and diversification constraints (solver {exc.solver_name} status: {exc.status}); "
                "using benchmark fallback."
            )
        return OptimizationResult(weights=benchmark_weights, info={"status": "fallback"}, used_fallback=True)
    except Exception as exc:  # noqa: BLE001 - UI should receive a fallback, not a blank result.
        warnings.append(f"{_optimization_label(key)} optimization failed ({exc}); using benchmark fallback.")
        return OptimizationResult(weights=benchmark_weights, info={"status": "fallback"}, used_fallback=True)


def _optimization_label(key: str) -> str:
    return {"minimum_risk": "Minimum Risk", "target_return": "Target Return"}.get(key, key)


def _summary(
    key: str,
    label: str,
    tickers: list[str],
    weights: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    alpha: float,
    per_cadence_contribution: float,
    cvar_limit_tail_wealth: float | None = None,
    solver_used: str | None = None,
    status: str | None = None,
    used_fallback: bool = False,
) -> OptimizationSummary:
    hhi = float(np.sum(weights**2))
    stats = portfolio_stats(a, b, weights, alpha)
    cvar_limit_satisfied = (
        None
        if cvar_limit_tail_wealth is None
        else bool(stats.tail_wealth_cvar >= cvar_limit_tail_wealth - 1e-6)
    )
    return OptimizationSummary(
        key=key,
        label=label,
        allocations=[
            AllocationItem(ticker=ticker, weight=float(weight), contribution_amount=float(weight * per_cadence_contribution))
            for ticker, weight in zip(tickers, weights, strict=True)
        ],
        stats=stats,
        effective_assets=float(1 / hhi) if hhi > 0 else 0.0,
        hhi=hhi,
        cvar_limit_satisfied=cvar_limit_satisfied,
        cvar_limit_tail_wealth=cvar_limit_tail_wealth,
        solver_used=solver_used,
        status=status,
        used_fallback=used_fallback,
    )


def _warn_if_cvar_limit_not_met(
    summary: OptimizationSummary,
    tail_wealth_limit: float,
    warnings: list[str],
) -> None:
    if summary.cvar_limit_satisfied is not False:
        return
    if summary.key == "minimum_risk":
        if summary.used_fallback:
            warnings.append(
                f"Minimum Risk fallback allocation does not satisfy the requested CVaR limit of "
                f"{tail_wealth_limit:.2f} tail wealth."
            )
        else:
            warnings.append(
                "Minimum Risk is the lowest-CVaR allocation found under the current weight and diversification "
                f"constraints, but it does not satisfy the requested CVaR limit of {tail_wealth_limit:.2f} tail wealth."
            )
    elif summary.key == "target_return":
        warnings.append(
            f"Target Return allocation does not satisfy the requested CVaR limit of "
            f"{tail_wealth_limit:.2f} tail wealth."
        )
