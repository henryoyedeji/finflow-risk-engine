# FinFlow Risk Engine

A production-grade financial risk analysis library for portfolio risk assessment, optimization, and Monte Carlo simulation. Built for quantitative analysts and portfolio managers who need reliable, performant risk metrics.

---

## Features

- **Value at Risk (VaR)** — Historical, parametric (variance-covariance), and Monte Carlo methods at configurable confidence levels
- **Conditional VaR (CVaR / Expected Shortfall)** — Tail-risk measurement beyond VaR
- **Sharpe & Sortino Ratios** — Risk-adjusted return metrics with customizable risk-free rates
- **Monte Carlo Simulation** — Correlated multi-asset simulations with configurable horizons
- **Portfolio Optimization** — Mean-variance optimization, efficient frontier generation, and maximum Sharpe ratio portfolios via `scipy.optimize`
- **Full Risk Reports** — Single-call comprehensive risk assessment returning structured `RiskMetrics`

## Architecture

```
finflow/
├── __init__.py          # Package entry point, version, public API
├── models.py            # Dataclass models: Asset, Portfolio, RiskMetrics
├── risk_engine.py       # Core RiskEngine — VaR, CVaR, Sharpe, Sortino, Monte Carlo
├── portfolio.py         # Portfolio optimization & efficient frontier
└── data.py              # Mock data generators for testing and demos
```

The engine is designed around a stateless `RiskEngine` class that accepts `Portfolio` objects and returns structured `RiskMetrics`. All numerical computations use NumPy and SciPy for performance and numerical stability.

## Installation

```bash
# From source
git clone https://github.com/henryoyedeji/finflow-risk-engine.git
cd finflow-risk-engine
pip install -e ".[dev]"
```

## Quick Start

```python
from finflow.data import sample_portfolio
from finflow.risk_engine import RiskEngine

# Load a sample portfolio
portfolio = sample_portfolio()

# Initialize the risk engine
engine = RiskEngine()

# Calculate Value at Risk (95% confidence)
var_95 = engine.calculate_var(portfolio, confidence=0.95, method="parametric")
print(f"VaR (95%): {var_95:.4f}")

# Full risk report
report = engine.full_risk_report(portfolio)
print(f"Sharpe Ratio:  {report.sharpe_ratio:.4f}")
print(f"Max Drawdown:  {report.max_drawdown:.4f}")
print(f"CVaR (95%):    {report.cvar_95:.4f}")
```

## Portfolio Optimization

```python
from finflow.data import sample_portfolio
from finflow.portfolio import max_sharpe_portfolio, efficient_frontier

portfolio = sample_portfolio()

# Find the maximum Sharpe ratio portfolio
optimal = max_sharpe_portfolio(portfolio.assets, risk_free_rate=0.02)
for asset, weight in zip(portfolio.assets, optimal):
    print(f"{asset.ticker}: {weight:.2%}")

# Generate efficient frontier
frontier = efficient_frontier(portfolio.assets, n_points=50)
```

## Usage Examples

### Monte Carlo Simulation

```python
from finflow.data import sample_portfolio
from finflow.risk_engine import RiskEngine

engine = RiskEngine()
portfolio = sample_portfolio()

# Run 10,000 simulations over a 1-year horizon
simulated_returns = engine.monte_carlo_simulation(
    portfolio, n_simulations=10_000, time_horizon=252
)
print(f"Simulated final returns shape: {simulated_returns.shape}")
```

### Custom Portfolio

```python
from finflow.models import Asset, Portfolio
from finflow.risk_engine import RiskEngine

assets = [
    Asset(ticker="AAPL", weight=0.4, expected_return=0.12, volatility=0.25),
    Asset(ticker="MSFT", weight=0.35, expected_return=0.10, volatility=0.20),
    Asset(ticker="GOOGL", weight=0.25, expected_return=0.11, volatility=0.22),
]

portfolio = Portfolio(name="Tech Portfolio", assets=assets)

engine = RiskEngine()
report = engine.full_risk_report(portfolio)
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check finflow/ tests/
```

## License

MIT
