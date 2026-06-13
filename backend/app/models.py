from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.constants import DEFAULT_MARKET_FACTOR, DEFAULT_TICKERS, RANDOM_SEED

InvestmentDateRule = Literal["business_month_start", "business_month_end", "date"]
DateMappingPolicy = Literal["nearest", "previous", "next"]
RunState = Literal["pending", "running", "completed", "failed"]


def default_start_date() -> date:
    return date.today()


def default_objective_date() -> date:
    today = default_start_date()
    try:
        return today.replace(year=today.year + 15)
    except ValueError:
        return today.replace(year=today.year + 15, day=28)


class SimulationInput(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: list(DEFAULT_TICKERS), min_length=1)
    market_factor: str = DEFAULT_MARKET_FACTOR
    investment_date_rule: InvestmentDateRule = "business_month_start"
    investment_date: int | None = Field(default=None, ge=1, le=31)
    date_mapping_policy: DateMappingPolicy = "nearest"
    cvar_alpha: float = Field(default=0.95, gt=0.0, lt=1.0)
    cvar_limit_ratio: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Optional maximum tail-loss fraction. Use 0.15 for a 15% CVaR loss limit.",
    )
    start_date: date = Field(default_factory=default_start_date)
    objective_date: date = Field(default_factory=default_objective_date)
    initial_holdings: dict[str, float] | None = None
    cadence: Literal[1, 2, 3] = 1
    per_cadence_contribution: float = Field(default=1000.0, gt=0.0)
    minimum_weights: dict[str, float] | None = None
    maximum_weights: dict[str, float] | None = None
    min_effective_assets: int | None = Field(default=None, ge=1)
    entropy_tau: float = Field(default=0.0, ge=0.0, le=0.05)
    cvar_gamma: float = Field(default=2.0, gt=0.0)
    random_seed: int = RANDOM_SEED
    solver: str = "CLARABEL"

    @field_validator("tickers", mode="before")
    @classmethod
    def parse_tickers(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.replace("\n", ",").split(",")]
        return value

    @field_validator("tickers")
    @classmethod
    def normalize_tickers(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        tickers: list[str] = []
        for ticker in value:
            normalized = ticker.strip().upper()
            if not normalized:
                continue
            if normalized not in seen:
                seen.add(normalized)
                tickers.append(normalized)
        if not tickers:
            raise ValueError("At least one ticker is required.")
        return tickers

    @field_validator("market_factor")
    @classmethod
    def normalize_market_factor(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("Market factor is required.")
        return normalized

    @field_validator("initial_holdings", "minimum_weights", "maximum_weights")
    @classmethod
    def normalize_mapping(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        normalized: dict[str, float] = {}
        for key, amount in value.items():
            ticker = key.strip().upper()
            if not ticker:
                continue
            if amount < 0:
                raise ValueError("Holdings and weight constraints cannot be negative.")
            normalized[ticker] = float(amount)
        return normalized or None

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "SimulationInput":
        if self.objective_date <= self.start_date:
            raise ValueError("Objective date must be after start date.")
        if self.investment_date_rule == "date" and self.investment_date is None:
            raise ValueError("Investment date is required when using the fixed-date rule.")
        known = set(self.tickers)
        for label, mapping in (
            ("initial holdings", self.initial_holdings),
            ("minimum weights", self.minimum_weights),
            ("maximum weights", self.maximum_weights),
        ):
            unknown = sorted(set(mapping or {}) - known)
            if unknown:
                raise ValueError(f"Unknown tickers in {label}: {', '.join(unknown)}")
        if self.minimum_weights and sum(self.minimum_weights.values()) > 1.0 + 1e-9:
            raise ValueError("Minimum weights cannot sum above 100%.")
        if self.maximum_weights and sum(self.maximum_weights.get(ticker, 1.0) for ticker in self.tickers) < 1.0 - 1e-9:
            raise ValueError("Maximum weights must allow weights to sum to 100%.")
        if self.minimum_weights and self.maximum_weights:
            for ticker in known:
                min_weight = self.minimum_weights.get(ticker, 0.0)
                max_weight = self.maximum_weights.get(ticker, 1.0)
                if min_weight > max_weight:
                    raise ValueError(f"Minimum weight exceeds maximum weight for {ticker}.")
        if self.min_effective_assets is not None and self.min_effective_assets > len(self.tickers):
            raise ValueError("Minimum effective assets cannot exceed the number of tickers.")
        return self


class AllocationItem(BaseModel):
    ticker: str
    weight: float
    contribution_amount: float


class PortfolioStats(BaseModel):
    mean_terminal_wealth: float
    median_terminal_wealth: float
    p05_terminal_wealth: float
    tail_wealth_cvar: float
    loss_cvar: float


class OptimizationSummary(BaseModel):
    key: Literal["minimum_risk", "target_return", "benchmark"]
    label: str
    allocations: list[AllocationItem]
    stats: PortfolioStats
    effective_assets: float
    hhi: float
    cvar_limit_satisfied: bool | None = None
    cvar_limit_tail_wealth: float | None = None
    solver_used: str | None = None
    status: str | None = None
    used_fallback: bool = False


class Diagnostics(BaseModel):
    horizon_months: int
    data_months: int
    scenario_engine: Literal["stationary_bootstrap", "t_copula"]
    scenario_count: int
    scenario_converged: bool
    cvar_alpha: float
    min_effective_assets: int
    diversification_mode: Literal["hhi"]
    covariance_shrinkage: float
    mean_shrinkage_ratio: float
    winsorized_assets: list[str]
    stress_months: int


class SimulationResult(BaseModel):
    input: SimulationInput
    optimizations: list[OptimizationSummary]
    diagnostics: Diagnostics
    warnings: list[str] = Field(default_factory=list)


class RunCreateResponse(BaseModel):
    run_id: str
    status: RunState


class RunRecord(BaseModel):
    run_id: str
    status: RunState
    input: SimulationInput
    message: str
    created_at: datetime
    updated_at: datetime
    result: SimulationResult | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
