"""Domain models for financial risk analysis."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Asset:
    """A single financial asset in a portfolio.

    Attributes:
        ticker: The asset's ticker symbol (e.g. ``"AAPL"``).
        weight: Fractional portfolio weight (0–1).
        expected_return: Annualized expected return as a decimal (e.g. 0.10 for 10%).
        volatility: Annualized volatility (standard deviation) as a decimal.
    """

    ticker: str
    weight: float
    expected_return: float
    volatility: float

    def __post_init__(self) -> None:
        if not self.ticker:
            raise ValueError("Asset ticker must be a non-empty string.")
        if self.weight < 0:
            raise ValueError(f"Weight must be non-negative, got {self.weight}.")
        if self.volatility < 0:
            raise ValueError(f"Volatility must be non-negative, got {self.volatility}.")


@dataclass(frozen=True, slots=True)
class Portfolio:
    """A collection of weighted assets forming an investment portfolio.

    Attributes:
        name: Human-readable portfolio name.
        assets: Constituent assets with weights summing to ~1.0.
        benchmark: Optional benchmark ticker for relative metrics.
    """

    name: str
    assets: list[Asset] = field(default_factory=list)
    benchmark: str | None = None

    @property
    def weights(self) -> list[float]:
        """Return asset weights as a list."""
        return [a.weight for a in self.assets]

    @property
    def expected_returns(self) -> list[float]:
        """Return expected returns as a list."""
        return [a.expected_return for a in self.assets]

    @property
    def volatilities(self) -> list[float]:
        """Return volatilities as a list."""
        return [a.volatility for a in self.assets]

    @property
    def tickers(self) -> list[str]:
        """Return ticker symbols as a list."""
        return [a.ticker for a in self.assets]


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Comprehensive risk report for a portfolio.

    Attributes:
        var_95: Value at Risk at 95% confidence (loss as positive number).
        var_99: Value at Risk at 99% confidence.
        cvar_95: Conditional VaR (Expected Shortfall) at 95%.
        sharpe_ratio: Annualized Sharpe ratio.
        sortino_ratio: Annualized Sortino ratio (downside deviation only).
        max_drawdown: Maximum peak-to-trough drawdown as a positive decimal.
        beta: Portfolio beta relative to an equal-weight benchmark.
        tracking_error: Annualized tracking error vs. benchmark.
    """

    var_95: float
    var_99: float
    cvar_95: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    beta: float
    tracking_error: float

    def summary(self) -> str:
        """Return a formatted multi-line summary of all risk metrics."""
        lines = [
            "═══ Risk Report ═══",
            f"  VaR 95%:         {self.var_95:>10.4f}",
            f"  VaR 99%:         {self.var_99:>10.4f}",
            f"  CVaR 95%:        {self.cvar_95:>10.4f}",
            f"  Sharpe Ratio:    {self.sharpe_ratio:>10.4f}",
            f"  Sortino Ratio:   {self.sortino_ratio:>10.4f}",
            f"  Max Drawdown:    {self.max_drawdown:>10.4f}",
            f"  Beta:            {self.beta:>10.4f}",
            f"  Tracking Error:  {self.tracking_error:>10.4f}",
            "═══════════════════",
        ]
        return "\n".join(lines)
