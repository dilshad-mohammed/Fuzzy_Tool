"""
Fuzzy Logic Toolbox
A comprehensive toolkit for fuzzy logic operations and inference.
"""

__version__ = "0.1.0"

from .membership import (
    triangular, trapezoidal, gaussian, singleton, custom_from_points,
    trimf, trapmf, gaussmf
)
from .fuzzyset import FuzzySet
from .operations import (
    equality, complement, intersection_min, union_max,
    algebraic_product, algebraic_sum, algebraic_difference,
    bounded_sum, bounded_difference, scalar_multiply, power,
    cartesian_product, AND, OR, NOT
)
from .composition import (
    compose_relations, compose_relations_vectorized, compose
)
from .rules import (
    Rule, RuleBase, Condition, Consequent, Operator, RuleType
)
from .defuzz import (
    defuzz, centroid, cog, centre_of_gravity, bisector, mom, som, lom,
    center_of_sum, center_of_area, lambda_cut_method, weighted_average_method
)
from .inference import MamdaniInference, SugenoInference
from .viz import (
    plot_mfs, plot_relation, plot_fuzzy_set, plot_inference_result
)
from .core import (
    create_universe, build_variable, evaluate_case, create_fuzzy_variable
)

__all__ = [
    'triangular', 'trapezoidal', 'gaussian', 'singleton', 'custom_from_points',
    'trimf', 'trapmf', 'gaussmf',
    'FuzzySet',
    'equality', 'complement', 'intersection_min', 'union_max',
    'algebraic_product', 'algebraic_sum', 'algebraic_difference',
    'bounded_sum', 'bounded_difference', 'scalar_multiply', 'power',
    'cartesian_product', 'AND', 'OR', 'NOT',
    'compose_relations', 'compose_relations_vectorized', 'compose',
    'Rule', 'RuleBase', 'Condition', 'Consequent', 'Operator', 'RuleType',
    'defuzz', 'centroid', 'cog', 'centre_of_gravity', 'bisector', 'mom', 'som', 'lom',
    'center_of_sum', 'center_of_area', 'lambda_cut_method', 'weighted_average_method',
    'MamdaniInference',
    'SugenoInference',
    'plot_mfs', 'plot_relation', 'plot_fuzzy_set', 'plot_inference_result',
    'create_universe', 'build_variable', 'evaluate_case', 'create_fuzzy_variable',
]
