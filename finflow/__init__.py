"""FinFlow Risk Engine — financial risk analysis for portfolio assessment."""

__version__ = "1.0.0"

from finflow.models import Asset, Portfolio, RiskMetrics
from finflow.risk_engine import RiskEngine

__all__ = [
    "Asset",
    "Portfolio",
    "RiskEngine",
    "RiskMetrics",
    "__version__",
]
