from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.models import (
    AllocationItem,
    Diagnostics,
    OptimizationSummary,
    PortfolioStats,
    SimulationInput,
    SimulationResult,
)


def test_health_and_defaults() -> None:
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}
    defaults = client.get("/api/defaults")

    assert defaults.status_code == 200
    assert "SPY" in defaults.json()["tickers"]


def test_run_api_with_mocked_simulator(monkeypatch) -> None:
    def fake_run(request: SimulationInput, progress=None) -> SimulationResult:
        if progress is not None:
            progress("mock progress")
        stats = PortfolioStats(
            mean_terminal_wealth=1100.0,
            median_terminal_wealth=1090.0,
            p05_terminal_wealth=950.0,
            tail_wealth_cvar=940.0,
            loss_cvar=-940.0,
        )
        optimization = OptimizationSummary(
            key="benchmark",
            label="Benchmark",
            allocations=[AllocationItem(ticker=request.tickers[0], weight=1.0, contribution_amount=100.0)],
            stats=stats,
            effective_assets=1.0,
            hhi=1.0,
        )
        return SimulationResult(
            input=request,
            optimizations=[optimization],
            diagnostics=Diagnostics(
                horizon_months=12,
                data_months=120,
                scenario_engine="stationary_bootstrap",
                scenario_count=1000,
                scenario_converged=True,
                cvar_alpha=request.cvar_alpha,
                min_effective_assets=1,
                diversification_mode="hhi_default",
                covariance_shrinkage=0.2,
                mean_shrinkage_ratio=0.3,
                winsorized_assets=[],
                stress_months=1,
            ),
            warnings=["mock warning"],
        )

    monkeypatch.setattr("backend.app.runs.run_simulation", fake_run)
    client = TestClient(app)
    payload = SimulationInput(tickers=["SPY"], market_factor="VTI").model_dump(mode="json")

    created = client.post("/api/runs", json=payload)

    assert created.status_code == 200
    run_id = created.json()["run_id"]
    record = client.get(f"/api/runs/{run_id}")
    assert record.status_code == 200
    body = record.json()
    assert body["status"] == "completed"
    assert body["result"]["warnings"] == ["mock warning"]
