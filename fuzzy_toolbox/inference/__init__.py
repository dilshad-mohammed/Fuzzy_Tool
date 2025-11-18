"""
Fuzzy Inference Module

This module provides fuzzy inference systems for control and decision-making.

Available inference systems:
- MamdaniInference: Traditional Mamdani fuzzy inference with fuzzy consequents
- SugenoInference: Sugeno (Takagi-Sugeno-Kang) inference with functional consequents
"""

from .mamdani import MamdaniInference
from .sugeno import SugenoInference

__all__ = ['MamdaniInference', 'SugenoInference']
