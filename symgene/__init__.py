__version__ = "0.2.2"

from symgene.primitive_set import PrimitiveSet
from symgene.population import Population
from symgene.evolver import SymGeneEvolver
from symgene.regressor import SymGeneRegressor
from symgene.classifier import SymGeneClassifier
from symgene.results import SymGeneResult

def save_result(result: SymGeneResult, path: str) -> None:
    """Serialize a SymGeneResult to disk. Convenience wrapper for result.save()."""
    result.save(path)

def load_result(path: str) -> SymGeneResult:
    """Deserialize a SymGeneResult from disk. Convenience wrapper for SymGeneResult.load()."""
    return SymGeneResult.load(path)
from symgene.fitness import FitnessEvaluator
from symgene.advisor import (
    AIGuidedEvolver,
    StagnationTrigger,
    DiversityTrigger,
    BloatTrigger,
    LowPerformanceTrigger,
    EvolutionMonitor,
)

__all__ = [
    "PrimitiveSet",
    "Population",
    "SymGeneEvolver",
    "SymGeneRegressor",
    "SymGeneClassifier",
    "SymGeneResult",
    "FitnessEvaluator",
    "AIGuidedEvolver",
    "StagnationTrigger",
    "DiversityTrigger",
    "BloatTrigger",
    "LowPerformanceTrigger",
    "EvolutionMonitor",
    "save_result",
    "load_result",
]
