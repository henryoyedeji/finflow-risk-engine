"""Tests for portfolio optimization utilities."""

from __future__ import annotations

import numpy as np
import pytest

from finflow.data import sample_portfolio
from finflow.models import Asset
from finflow.portfolio import efficient_frontier, max_sharpe_portfolio, optimize_weights


@pytest.fixture()
def assets() -> list[Asset]:
    return sample_portfolio().assets


# --------------------------------------------------------------------------
# optimize_weights
# --------------------------------------------------------------------------


class TestOptimizeWeights:
    """Tests for minimum-variance optimization."""

    def test_weights_sum_to_one(self, assets: list[Asset]) -> None:
        w = optimize_weights(assets)
        assert abs(np.sum(w) - 1.0) < 1e-6

    def test_weights_non_negative(self, assets: list[Asset]) -> None:
        w = optimize_weights(assets)
        assert np.all(w >= -1e-8), "Long-only constraint violated."

    def test_constrained_return(self, assets: list[Asset]) -> None:
        target = 0.11
        w = optimize_weights(assets, target_return=target)
        achieved = float(np.dot(w, [a.expected_return for a in assets]))
        assert abs(achieved - target) < 1e-4, (
            f"Expected return {achieved:.4f} doesn't match target {target}."
        )

    def test_empty_assets_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            optimize_weights([])


# --------------------------------------------------------------------------
# efficient_frontier
# --------------------------------------------------------------------------


class TestEfficientFrontier:
    """Tests for efficient frontier generation."""

    def test_returns_list_of_tuples(self, assets: list[Asset]) -> None:
        frontier = efficient_frontier(assets, n_points=10)
        assert isinstance(frontier, list)
        assert all(isinstance(pt, tuple) and len(pt) == 2 for pt in frontier)

    def test_frontier_monotonically_increasing_vol(self, assets: list[Asset]) -> None:
        frontier = efficient_frontier(assets, n_points=20)
        vols = [pt[0] for pt in frontier]
        for i in range(1, len(vols)):
            assert vols[i] >= vols[i - 1] - 1e-8, "Frontier should be sorted by volatility."

    def test_frontier_length(self, assets: list[Asset]) -> None:
        frontier = efficient_frontier(assets, n_points=30)
        # May be fewer if some optimizations fail, but at least half should succeed
        assert len(frontier) >= 15


# --------------------------------------------------------------------------
# max_sharpe_portfolio
# --------------------------------------------------------------------------


class TestMaxSharpePortfolio:
    """Tests for maximum Sharpe ratio portfolio."""

    def test_weights_sum_to_one(self, assets: list[Asset]) -> None:
        w = max_sharpe_portfolio(assets, risk_free_rate=0.02)
        assert abs(np.sum(w) - 1.0) < 1e-6

    def test_sharpe_better_than_equal_weight(self, assets: list[Asset]) -> None:
        """The max-Sharpe portfolio should have a Sharpe >= equal-weight Sharpe."""
        from finflow.portfolio import _covariance_matrix, _portfolio_return, _portfolio_volatility

        n = len(assets)
        rf = 0.02
        exp_ret = np.array([a.expected_return for a in assets])
        cov = _covariance_matrix(assets)

        equal_w = np.ones(n) / n
        equal_sharpe = (_portfolio_return(equal_w, exp_ret) - rf) / _portfolio_volatility(
            equal_w, cov
        )

        opt_w = max_sharpe_portfolio(assets, risk_free_rate=rf)
        opt_sharpe = (_portfolio_return(opt_w, exp_ret) - rf) / _portfolio_volatility(opt_w, cov)

        assert opt_sharpe >= equal_sharpe - 1e-6
