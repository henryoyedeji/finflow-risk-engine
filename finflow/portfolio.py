"""Portfolio optimization utilities using mean-variance framework."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

if TYPE_CHECKING:
    from finflow.models import Asset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRADING_DAYS: int = 252


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _covariance_matrix(assets: list[Asset]) -> np.ndarray:
    """Build an annualized covariance matrix from asset volatilities.

    Uses a constant pairwise correlation of 0.3 (a reasonable prior when
    historical data is unavailable).
    """
    n = len(assets)
    daily_vols = np.array([a.volatility for a in assets]) / np.sqrt(_TRADING_DAYS)
    corr = np.full((n, n), 0.3)
    np.fill_diagonal(corr, 1.0)
    # Annualize: multiply daily covariance by trading days
    cov = np.outer(daily_vols, daily_vols) * corr * _TRADING_DAYS
    return cov


def _portfolio_return(weights: np.ndarray, expected_returns: np.ndarray) -> float:
    """Expected portfolio return given weights and per-asset returns."""
    return float(weights @ expected_returns)


def _portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Annualized portfolio volatility (standard deviation)."""
    return float(np.sqrt(weights @ cov @ weights))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def optimize_weights(
    assets: list[Asset],
    target_return: float | None = None,
) -> np.ndarray:
    """Find the minimum-variance portfolio, optionally constrained to *target_return*.

    Parameters
    ----------
    assets:
        List of :class:`Asset` instances defining the investable universe.
    target_return:
        If provided, the optimizer constrains the expected portfolio return
        to equal this value (Markowitz mean-variance).  If ``None``, the
        global minimum-variance portfolio is returned.

    Returns
    -------
    np.ndarray
        Optimal weight vector of length ``len(assets)``.
    """
    n = len(assets)
    if n == 0:
        raise ValueError("Asset list must not be empty.")

    expected_returns = np.array([a.expected_return for a in assets])
    cov = _covariance_matrix(assets)

    # Initial guess: equal-weight
    x0 = np.ones(n) / n

    # Weights must be between 0 and 1 (long-only)
    bounds = [(0.0, 1.0)] * n

    # Weights sum to 1
    constraints: list[dict] = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ]

    if target_return is not None:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w, tr=target_return: _portfolio_return(w, expected_returns) - tr,
            }
        )

    result = minimize(
        fun=lambda w: _portfolio_volatility(w, cov),
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    # Clip tiny negative values caused by floating-point noise
    weights = np.clip(result.x, 0.0, 1.0)
    weights /= weights.sum()
    return weights


def efficient_frontier(
    assets: list[Asset],
    n_points: int = 50,
) -> list[tuple[float, float]]:
    """Generate *n_points* on the efficient frontier.

    Returns a list of ``(volatility, return)`` tuples ordered by increasing
    volatility.
    """
    expected_returns = np.array([a.expected_return for a in assets])
    min_ret = float(np.min(expected_returns))
    max_ret = float(np.max(expected_returns))

    cov = _covariance_matrix(assets)
    frontier: list[tuple[float, float]] = []

    for target in np.linspace(min_ret, max_ret, n_points):
        try:
            w = optimize_weights(assets, target_return=float(target))
            vol = _portfolio_volatility(w, cov)
            ret = _portfolio_return(w, expected_returns)
            frontier.append((vol, ret))
        except RuntimeError:
            continue

    return sorted(frontier, key=lambda x: x[0])


def max_sharpe_portfolio(
    assets: list[Asset],
    risk_free_rate: float = 0.02,
) -> np.ndarray:
    """Find the portfolio that maximizes the Sharpe ratio.

    Optimizes *negative Sharpe* (to use a minimizer) over the weight simplex.

    Parameters
    ----------
    assets:
        Investable asset universe.
    risk_free_rate:
        Annualized risk-free rate.

    Returns
    -------
    np.ndarray
        Optimal weight vector.
    """
    n = len(assets)
    if n == 0:
        raise ValueError("Asset list must not be empty.")

    expected_returns = np.array([a.expected_return for a in assets])
    cov = _covariance_matrix(assets)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = _portfolio_return(w, expected_returns)
        vol = _portfolio_volatility(w, cov)
        if vol == 0:
            return 0.0
        return -(ret - risk_free_rate) / vol

    x0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    result = minimize(
        fun=neg_sharpe,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    weights = np.clip(result.x, 0.0, 1.0)
    weights /= weights.sum()
    return weights
