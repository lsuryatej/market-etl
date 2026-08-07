"""
Position Sizing and Portfolio Construction
=============================================

Two questions, two modules:

    sizing:       How much capital does *one* position get?
    construction: How does capital split across *many* positions?

See each module's docstring for the reasoning behind its choices --
particularly `sizing.kelly_fraction` (why full Kelly is dangerous) and
`construction.covariance_matrix` (why shrinkage, not sample covariance).
"""

from .construction import (
    covariance_matrix,
    equal_weight,
    inverse_volatility,
    maximum_sharpe,
    minimum_variance,
    risk_contributions,
    risk_parity,
)
from .sizing import (
    fixed_fractional,
    fractional_kelly,
    kelly_fraction,
    kelly_from_returns,
    volatility_target,
)

__all__ = [
    "fixed_fractional",
    "volatility_target",
    "kelly_fraction",
    "fractional_kelly",
    "kelly_from_returns",
    "equal_weight",
    "inverse_volatility",
    "risk_parity",
    "risk_contributions",
    "minimum_variance",
    "maximum_sharpe",
    "covariance_matrix",
]
