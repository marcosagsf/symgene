from symgene.surrogate.base import SurrogateBase, SurrogateResult
from symgene.surrogate.mggp_surrogate import SymGeneSurrogate
from symgene.surrogate.mlp_surrogate import MLPSurrogate
from symgene.surrogate.torch_surrogate import TorchSurrogate
from symgene.surrogate.keras_surrogate import KerasSurrogate

__all__ = ["SurrogateBase", "SurrogateResult", "SymGeneSurrogate",
           "MLPSurrogate", "TorchSurrogate", "KerasSurrogate"]
