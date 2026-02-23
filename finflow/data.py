"""Mock data generators for testing and demonstration."""

from __future__ import annotations

import numpy as np

from finflow.models import Asset, Portfolio

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRADING_DAYS: int = 252

# ---------------------------------------------------------------------------
# Sample tickers with realistic annualized parameters
# ---------------------------------------------------------------------------

_SAMPLE_ASSETS: list[dict[str, object]] = [
    {"ticker": "AAPL", "weight": 0.25, "expected_return": 0.12, "volatility": 0.25},
    {"ticker": "MSFT", "weight": 0.20, "expected_return": 0.10, "volatility": 0.20},
    {"ticker": "GOOGL", "weight": 0.20, "expected_return": 0.11, "volatility": 0.22},
    {"ticker": "AMZN", "weight": 0.20, "expected_return": 0.14, "volatility": 0.30},
    {"ticker": "JPM", "weight": 0.15, "expected_return": 0.09, "volatility": 0.18},
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_returns(
    n_assets: int = 5,
    n_days: int = _TRADING_DAYS,
    seed: int = 42,
) -> np.ndarray:
    """Generate correlated daily return series for *n_assets* over *n_days*.

    Returns an ``(n_days, n_assets)`` array of daily log-returns drawn from a
    multivariate normal distribution.  The correlation structure uses moderate
    positive pairwise correlations (ρ = 0.3) typical of diversified equity
    portfolios, with per-asset volatilities scaled to realistic annualized
    levels.

    Parameters
    ----------
    n_assets:
        Number of assets to simulate.
    n_days:
        Number of trading days.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape ``(n_days, n_assets)`` of daily returns.
    """
    rng = np.random.default_rng(seed)

    # Construct a plausible mean / covariance
    base_annual_return = 0.10  # 10%
    base_annual_vol = 0.20  # 20%

    daily_means = np.full(n_assets, base_annual_return / _TRADING_DAYS)
    daily_vols = np.full(n_assets, base_annual_vol / np.sqrt(_TRADING_DAYS))

    # Add slight variation per asset
    daily_means += rng.uniform(-0.0001, 0.0001, size=n_assets)
    daily_vols *= 1 + rng.uniform(-0.1, 0.1, size=n_assets)

    # Correlation matrix: moderate positive correlations
    corr = np.full((n_assets, n_assets), 0.3)
    np.fill_diagonal(corr, 1.0)

    cov = np.outer(daily_vols, daily_vols) * corr

    returns: np.ndarray = rng.multivariate_normal(mean=daily_means, cov=cov, size=n_days)
    return returns


def sample_portfolio() -> Portfolio:
    """Return a pre-built sample portfolio for demos and tests.

    The portfolio consists of five large-cap US equities with realistic
    weights, expected returns, and volatilities.
    """
    assets = [Asset(**params) for params in _SAMPLE_ASSETS]  # type: ignore[arg-type]
    return Portfolio(name="Sample US Equity Portfolio", assets=assets)
