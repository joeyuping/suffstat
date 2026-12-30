"""Additive models fitted from sufficient statistics.

A model here is fitted from sums over its rows and from nothing else. On a
declared grid those sums are exact, so the same rows in any order give the
same model, two sites' sums add to the pooled fit, and a record is removed
by subtraction.

    Additive   one site; the design is read from its rows
    Declared   the design is declared in a `Schema`, so sites that fit apart
               merge exactly
    LogOdds    a binary target on the log-odds scale, on one site or
               federated over many in four rounds

    Terms      a fitted `Additive` as readable curves and surfaces
    diagnose   a report on what a fitted `Additive` says about the data
"""

from .additive import Additive
from .declared import Declared, Schema, Var
from .lattice import Lattice, Overflow, declared_range
from .logodds import LogOdds
from .posterior import Posterior
from .report import diagnose
from .statistic import Statistic
from .terms import Terms

__version__ = "0.1.0"

__all__ = ["Additive", "Declared", "Lattice", "LogOdds", "Overflow",
           "Posterior", "Schema", "Statistic", "Terms", "Var",
           "declared_range", "diagnose"]
