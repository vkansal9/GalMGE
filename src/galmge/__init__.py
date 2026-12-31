"""galmge: Multi-Gaussian Expansion photometry for all types of galaxies."""
from .api import MODELS, Result, fit_galaxy
from .core import Engine

__version__ = "0.1.2"
__all__ = ["fit_galaxy", "Result", "Engine", "MODELS"]
