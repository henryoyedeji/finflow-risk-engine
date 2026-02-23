"""Comprehensive tests for the RiskEngine class."""

from __future__ import annotations

import numpy as np
import pytest

from finflow.data import sample_portfolio
from finflow.models import Asset, Portfolio, RiskMetrics
from finflow.risk_engine import RiskEngine


@pytest.fixture()
def engine() -> RiskEngine:
    return RiskEngine(seed=42)


@pytest.fixture()
def portfolio() -> Portfolio:
    return sample_portfolio()


# --------------------------------------------------------------------------
# VaR tests
# --------------------------------------------------------------------------


class TestCalculateVar:
    """Tests for Value at Risk calculation."""

    def test_historical_var_positive(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        var = engine.calculate_var(portfolio, confidence=0.95, method="historical")
        assert var >= 0, "VaR must be non-negative (loss convention)."

    def test_parametric_var_positive(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        var = engine.calculate_var(portfolio, confidence=0.95, method="parametric")
        assert var >= 0

    def test_monte_carlo_var_positive(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        var = engine.calculate_var(portfolio, confidence=0.95, method="monte_carlo")
        assert var >= 0

    def test_higher_confidence_higher_var(
        self, engine: RiskEngine, portfolio: Portfolio
    ) -> None:
        var_95 = engine.calculate_var(portfolio, confidence=0.95, method="historical")
        var_99 = engine.calculate_var(portfolio, confidence=0.99, method="historical")
        assert var_99 >= var_95, "99% VaR should be >= 95% VaR."

    def test_invalid_method_raises(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        with pytest.raises(ValueError, match="Unknown VaR method"):
            engine.calculate_var(portfolio, method="invalid")  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# CVaR tests
# --------------------------------------------------------------------------


class TestCalculateCvar:
    """Tests for Conditional VaR / Expected Shortfall."""

    def test_cvar_exceeds_var(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        var = engine.calculate_var(portfolio, confidence=0.95)
        cvar = engine.calculate_cvar(portfolio, confidence=0.95)
        assert cvar >= var, "CVaR must be >= VaR by definition."

    def test_cvar_positive(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        cvar = engine.calculate_cvar(portfolio, confidence=0.95)
        assert cvar >= 0


# --------------------------------------------------------------------------
# Ratio tests
# --------------------------------------------------------------------------


class TestRatios:
    """Tests for Sharpe and Sortino ratios."""

    def test_sharpe_ratio_is_finite(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        sr = engine.sharpe_ratio(portfolio, risk_free_rate=0.02)
        assert np.isfinite(sr)

    def test_sortino_ratio_is_finite(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        sr = engine.sortino_ratio(portfolio, risk_free_rate=0.02)
        assert np.isfinite(sr)

    def test_higher_risk_free_lowers_sharpe(
        self, engine: RiskEngine, portfolio: Portfolio
    ) -> None:
        sr_low = engine.sharpe_ratio(portfolio, risk_free_rate=0.01)
        sr_high = engine.sharpe_ratio(portfolio, risk_free_rate=0.10)
        assert sr_low > sr_high, "Higher risk-free rate should reduce Sharpe ratio."


# --------------------------------------------------------------------------
# Monte Carlo tests
# --------------------------------------------------------------------------


class TestMonteCarlo:
    """Tests for Monte Carlo simulation."""

    def test_output_shape(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        result = engine.monte_carlo_simulation(
            portfolio, n_simulations=100, time_horizon=10
        )
        assert result.shape == (100, 10)

    def test_reproducibility(self, portfolio: Portfolio) -> None:
        e1 = RiskEngine(seed=99)
        e2 = RiskEngine(seed=99)
        r1 = e1.monte_carlo_simulation(portfolio, n_simulations=50, time_horizon=5)
        r2 = e2.monte_carlo_simulation(portfolio, n_simulations=50, time_horizon=5)
        np.testing.assert_array_equal(r1, r2)


# --------------------------------------------------------------------------
# Full report tests
# --------------------------------------------------------------------------


class TestFullRiskReport:
    """Tests for the consolidated risk report."""

    def test_returns_risk_metrics(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        report = engine.full_risk_report(portfolio)
        assert isinstance(report, RiskMetrics)

    def test_all_fields_finite(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        report = engine.full_risk_report(portfolio)
        for field_name in (
            "var_95",
            "var_99",
            "cvar_95",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "beta",
            "tracking_error",
        ):
            value = getattr(report, field_name)
            assert np.isfinite(value), f"{field_name} is not finite: {value}"

    def test_max_drawdown_between_0_and_1(
        self, engine: RiskEngine, portfolio: Portfolio
    ) -> None:
        report = engine.full_risk_report(portfolio)
        assert 0 <= report.max_drawdown <= 1, "Max drawdown should be in [0, 1]."

    def test_summary_string(self, engine: RiskEngine, portfolio: Portfolio) -> None:
        report = engine.full_risk_report(portfolio)
        summary = report.summary()
        assert "VaR 95%" in summary
        assert "Sharpe Ratio" in summary
