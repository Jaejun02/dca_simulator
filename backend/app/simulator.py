from __future__ import annotations

import numpy as np

from backend.app.data import YFinanceClient, prepare_returns
from backend.app.models import Diagnostics, SimulationInput, SimulationResult
from backend.app.optimization import solve_optimizations
from backend.app.risk import apply_adaptive_winsorization, estimate_risk
from backend.app.scenarios import calculate_horizon, generate_scenario_matrices, monthly_contribution_schedule


def run_simulation(
    request: SimulationInput,
    client: YFinanceClient | None = None,
    progress: callable | None = None,
) -> SimulationResult:
    warnings: list[str] = []
    if progress is not None:
        progress("Downloading adjusted price history.")
    prepared = prepare_returns(request, client=client)
    warnings.extend(prepared.warnings)

    if progress is not None:
        progress("Cleaning returns and estimating risk model.")
    winsor = apply_adaptive_winsorization(prepared.universe_returns, prepared.market_returns)
    risk = estimate_risk(winsor.returns, client=client)
    warnings.extend(risk.warnings)

    horizon = calculate_horizon(str(request.start_date), str(request.objective_date))
    monthly_contributions = monthly_contribution_schedule(
        horizon,
        request.cadence,
        request.per_cadence_contribution,
    )
    h0 = np.asarray([(request.initial_holdings or {}).get(ticker, 0.0) for ticker in request.tickers], dtype=float)
    capital_base = float(h0.sum() + monthly_contributions.sum())

    if progress is not None:
        progress("Generating market scenarios.")
    scenarios = generate_scenario_matrices(
        winsor.returns,
        risk,
        horizon,
        monthly_contributions,
        h0,
        request.cvar_alpha,
        request.random_seed,
        progress=progress,
    )
    warnings.extend(scenarios.warnings)

    if progress is not None:
        progress("Solving contribution allocations.")
    optimizations, optimization_warnings, n_min_eff, enforce_hhi = solve_optimizations(
        request.tickers,
        scenarios.a,
        scenarios.b,
        request.cvar_alpha,
        capital_base,
        request.cvar_limit_ratio,
        request.cvar_gamma,
        request.entropy_tau,
        request.minimum_weights,
        request.maximum_weights,
        request.solver,
        request.per_cadence_contribution,
    )
    warnings.extend(optimization_warnings)

    return SimulationResult(
        input=request,
        optimizations=optimizations,
        diagnostics=Diagnostics(
            horizon_months=horizon,
            data_months=int(winsor.returns.shape[0]),
            scenario_engine=scenarios.engine,
            scenario_count=scenarios.scenario_count,
            scenario_converged=scenarios.converged,
            cvar_alpha=request.cvar_alpha,
            min_effective_assets=n_min_eff,
            diversification_mode="hhi_default" if enforce_hhi else "user_weight_limits",
            covariance_shrinkage=risk.covariance_shrinkage,
            mean_shrinkage_ratio=risk.mean_shrinkage_ratio,
            winsorized_assets=[diag.ticker for diag in winsor.diagnostics if diag.applied],
            stress_months=winsor.stress_months,
        ),
        warnings=warnings,
    )
