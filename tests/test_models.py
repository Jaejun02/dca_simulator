from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.models import SimulationInput


def test_weight_cap_sum_infeasibility_is_validated_before_solving() -> None:
    with pytest.raises(ValidationError, match="Minimum weights cannot sum above 100%"):
        SimulationInput(
            tickers=["AAA", "BBB"],
            minimum_weights={"AAA": 0.6, "BBB": 0.6},
        )

    with pytest.raises(ValidationError, match="Maximum weights must allow weights to sum to 100%"):
        SimulationInput(
            tickers=["AAA", "BBB"],
            maximum_weights={"AAA": 0.4, "BBB": 0.4},
        )


def test_partial_max_weight_caps_leave_unspecified_assets_uncapped() -> None:
    request = SimulationInput(
        tickers=["AAA", "BBB", "CCC"],
        maximum_weights={"AAA": 0.3},
    )

    assert request.maximum_weights == {"AAA": 0.3}


def test_min_effective_assets_override_validation() -> None:
    assert SimulationInput(tickers=["AAA", "BBB", "CCC"]).min_effective_assets is None
    assert SimulationInput(tickers=["AAA", "BBB", "CCC"], min_effective_assets=2).min_effective_assets == 2

    with pytest.raises(ValidationError, match="Minimum effective assets cannot exceed"):
        SimulationInput(tickers=["AAA", "BBB", "CCC"], min_effective_assets=4)
