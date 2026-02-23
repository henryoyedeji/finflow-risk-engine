"""Core risk engine for portfolio risk analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import stats

from finflow.data import generate_returns
from finflow.models import RiskMetrics

if TYPE_CHECKING:
    from finflow.models import Portfolio

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRADING_DAYS_PER_YEAR: int = 252


class RiskEngine:
    """Stateless engine that computes risk metrics for a given portfolio.

    All public methods accept a :class:`Portfolio` and return scalar
    metrics or structured :class:`RiskMetrics`.  Internally, synthetic
    return series are generated via :func:`finflow.data.generate_returns`
    so the engine is self-contained and deterministic when seeded.
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _portfolio_returns(self, portfolio: Portfolio) -> np.ndarray:
        """Compute daily portfolio returns from weighted asset returns.

        Returns a 1-D array of length *n_days*.
        """
        n_assets = len(portfolio.assets)
        asset_returns = generate_returns(
            n_assets=n_assets,
            n_days=_TRADING_DAYS_PER_YEAR * 2,
            seed=self._seed,
        )
        weights = np.array(portfolio.weights)
        return asset_returns @ weights  # (n_days,)

    def _benchmark_returns(self, portfolio: Portfolio) -> np.ndarray:
        """Equal-weight benchmark returns from the same asset universe."""
        n_assets = len(portfolio.assets)
        asset_returns = generate_returns(
            n_assets=n_assets,
            n_days=_TRADING_DAYS_PER_YEAR * 2,
            seed=self._seed,
        )
        equal_weights = np.ones(n_assets) / n_assets
        return asset_returns @ equal_weights

    # ------------------------------------------------------------------
    # Value at Risk
    # ------------------------------------------------------------------

    def calculate_var(
        self,
        portfolio: Portfolio,
        confidence: float = 0.95,
        method: Literal["historical", "parametric", "monte_carlo"] = "historical",
    ) -> float:
        """Compute Value at Risk at the given confidence level.

        Parameters
        ----------
        portfolio:
            The portfolio to evaluate.
        confidence:
            Confidence level (e.g. 0.95 for 95%).
        method:
            ``"historical"`` — empirical quantile of simulated returns.
            ``"parametric"`` — assumes normally distributed returns.
            ``"monte_carlo"`` — runs Monte Carlo simulation and takes quantile.

        Returns
        -------
        float
            The estimated daily VaR as a **positive** number representing loss.
        """
        if method == "historical":
            returns = self._portfolio_returns(portfolio)
            var = -float(np.percentile(returns, (1 - confidence) * 100))
        elif method == "parametric":
            returns = self._portfolio_returns(portfolio)
            mu = float(np.mean(returns))
            sigma = float(np.std(returns, ddof=1))
            z = stats.norm.ppf(1 - confidence)
            var = -(mu + z * sigma)
        elif method == "monte_carlo":
            simulated = self.monte_carlo_simulation(
                portfolio, n_simulations=10_000, time_horizon=1
            )
            final_returns = simulated[:, -1]
            var = -float(np.percentile(final_returns, (1 - confidence) * 100))
        else:
            raise ValueError(f"Unknown VaR method: {method!r}")

        return max(var, 0.0)

    # ------------------------------------------------------------------
    # Conditional VaR (Expected Shortfall)
    # ------------------------------------------------------------------

    def calculate_cvar(
        self,
        portfolio: Portfolio,
        confidence: float = 0.95,
    ) -> float:
        """Compute Conditional VaR (Expected Shortfall) at *confidence*.

        CVaR is the expected loss *given* that the loss exceeds VaR.

        Returns a **positive** number representing tail-average loss.
        """
        returns = self._portfolio_returns(portfolio)
        cutoff = np.percentile(returns, (1 - confidence) * 100)
        tail = returns[returns <= cutoff]
        if len(tail) == 0:
            return self.calculate_var(portfolio, confidence, method="historical")
        return max(-float(np.mean(tail)), 0.0)

    # ------------------------------------------------------------------
    # Risk-adjusted return ratios
    # ------------------------------------------------------------------

    def sharpe_ratio(
        self,
        portfolio: Portfolio,
        risk_free_rate: float = 0.02,
    ) -> float:
        """Annualized Sharpe ratio.

        .. math::
            SR = \\frac{E[R_p] - R_f}{\\sigma_p} \\cdot \\sqrt{252}

        Parameters
        ----------
        portfolio:
            Portfolio to evaluate.
        risk_free_rate:
            Annualized risk-free rate (default 2%).
        """
        returns = self._portfolio_returns(portfolio)
        daily_rf = risk_free_rate / _TRADING_DAYS_PER_YEAR
        excess = returns - daily_rf
        if np.std(excess, ddof=1) == 0:
            return 0.0
        return float(
            np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(_TRADING_DAYS_PER_YEAR)
        )

    def sortino_ratio(
        self,
        portfolio: Portfolio,
        risk_free_rate: float = 0.02,
    ) -> float:
        """Annualized Sortino ratio (penalizes only downside deviation).

        .. math::
            Sortino = \\frac{E[R_p] - R_f}{\\sigma_{down}} \\cdot \\sqrt{252}
        """
        returns = self._portfolio_returns(portfolio)
        daily_rf = risk_free_rate / _TRADING_DAYS_PER_YEAR
        excess = returns - daily_rf
        downside = excess[excess < 0]
        if len(downside) == 0 or np.std(downside, ddof=1) == 0:
            return 0.0
        downside_std = float(np.std(downside, ddof=1))
        return float(np.mean(excess) / downside_std * np.sqrt(_TRADING_DAYS_PER_YEAR))

    # ------------------------------------------------------------------
    # Monte Carlo
    # ------------------------------------------------------------------

    def monte_carlo_simulation(
        self,
        portfolio: Portfolio,
        n_simulations: int = 10_000,
        time_horizon: int = _TRADING_DAYS_PER_YEAR,
    ) -> np.ndarray:
        """Run correlated Monte Carlo simulation of portfolio returns.

        Parameters
        ----------
        portfolio:
            Portfolio whose assets define the simulation parameters.
        n_simulations:
            Number of independent simulation paths.
        time_horizon:
            Number of trading days to simulate per path.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_simulations, time_horizon)`` with cumulative
            returns for each path.
        """
        rng = np.random.default_rng(self._seed)
        n_assets = len(portfolio.assets)
        weights = np.array(portfolio.weights)

        # Build per-asset daily drift and vol from annualized figures
        daily_returns = np.array(portfolio.expected_returns) / _TRADING_DAYS_PER_YEAR
        daily_vols = np.array(portfolio.volatilities) / np.sqrt(_TRADING_DAYS_PER_YEAR)

        # Correlation matrix — default moderate positive correlations
        corr = np.full((n_assets, n_assets), 0.3)
        np.fill_diagonal(corr, 1.0)
        cov = np.outer(daily_vols, daily_vols) * corr

        # Simulate correlated returns
        sims = rng.multivariate_normal(
            mean=daily_returns,
            cov=cov,
            size=(n_simulations, time_horizon),
        )  # shape: (n_sim, horizon, n_assets)

        # Weighted portfolio returns per day, then cumulative sum
        portfolio_daily = np.einsum("ijk,k->ij", sims, weights)
        cumulative = np.cumsum(portfolio_daily, axis=1)
        return cumulative

    # ------------------------------------------------------------------
    # Max drawdown
    # ------------------------------------------------------------------

    @staticmethod
    def _max_drawdown(returns: np.ndarray) -> float:
        """Compute maximum drawdown from a 1-D return series."""
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = (running_max - cumulative) / running_max
        return float(np.max(drawdowns))

    # ------------------------------------------------------------------
    # Beta & Tracking Error
    # ------------------------------------------------------------------

    def _beta(self, portfolio: Portfolio) -> float:
        """Portfolio beta relative to the equal-weight benchmark."""
        port_ret = self._portfolio_returns(portfolio)
        bench_ret = self._benchmark_returns(portfolio)
        cov_matrix = np.cov(port_ret, bench_ret)
        bench_var = cov_matrix[1, 1]
        if bench_var == 0:
            return 1.0
        return float(cov_matrix[0, 1] / bench_var)

    def _tracking_error(self, portfolio: Portfolio) -> float:
        """Annualized tracking error vs. equal-weight benchmark."""
        port_ret = self._portfolio_returns(portfolio)
        bench_ret = self._benchmark_returns(portfolio)
        diff = port_ret - bench_ret
        return float(np.std(diff, ddof=1) * np.sqrt(_TRADING_DAYS_PER_YEAR))

    # ------------------------------------------------------------------
    # Full risk report
    # ------------------------------------------------------------------

    def full_risk_report(self, portfolio: Portfolio) -> RiskMetrics:
        """Generate a comprehensive :class:`RiskMetrics` for *portfolio*."""
        return RiskMetrics(
            var_95=self.calculate_var(portfolio, confidence=0.95, method="historical"),
            var_99=self.calculate_var(portfolio, confidence=0.99, method="historical"),
            cvar_95=self.calculate_cvar(portfolio, confidence=0.95),
            sharpe_ratio=self.sharpe_ratio(portfolio),
            sortino_ratio=self.sortino_ratio(portfolio),
            max_drawdown=self._max_drawdown(self._portfolio_returns(portfolio)),
            beta=self._beta(portfolio),
            tracking_error=self._tracking_error(portfolio),
        )
