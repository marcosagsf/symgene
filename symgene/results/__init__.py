"""Result containers and analysis tools.

Public surface (unchanged from the former ``symgene/results.py`` module):

- :class:`PopulationResult` — per-population results, symbolic export, plots.
- :class:`SymGeneResult` — dict of population results, save/load, Pareto.

The implementation is split across cohesive submodules:
``symbolic`` (SymPy/LaTeX export), ``plotting`` (matplotlib diagnostics),
``population_result`` (the :class:`PopulationResult` container), and
``collection`` (:class:`SymGeneResult` and (de)serialization).
"""
from symgene.results import symbolic, plotting  # noqa: F401  (submodules)
from symgene.results.population_result import PopulationResult
from symgene.results.collection import SymGeneResult

__all__ = ["PopulationResult", "SymGeneResult"]
