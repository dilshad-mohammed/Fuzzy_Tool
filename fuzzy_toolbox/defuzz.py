"""
Defuzzification Module

This module provides various defuzzification methods for converting
fuzzy sets into crisp values.

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
from typing import Union, Tuple, Optional
from .fuzzyset import FuzzySet


def centroid(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None
) -> float:
    """
    Center of Gravity (COG) / Centroid defuzzification method.
    
    Computes the weighted average of the membership function:
    COG = Σ(x_i * μ(x_i)) / Σ(μ(x_i))
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Raises
    ------
    ValueError
        If membership function has no support (all zeros)
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 11)
    >>> mu = np.array([0, 0, 0.3, 0.7, 1.0, 0.7, 0.3, 0, 0, 0, 0])
    >>> centroid(universe, mu)
    4.0
    
    >>> from fuzzy_toolbox import FuzzySet
    >>> fs = FuzzySet.from_triangular(universe, 3, 5, 7)
    >>> centroid(fs)
    5.0
    """
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    # Check for empty support
    if np.sum(m) == 0:
        raise ValueError("Cannot defuzzify: membership function has no support (all zeros)")
    
    # Compute centroid
    return float(np.sum(u * m) / np.sum(m))


def bisector(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None
) -> float:
    """
    Bisector defuzzification method.
    
    Finds the value that divides the area under the membership function
    into two equal parts.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 101)
    >>> mu = np.array([0]*30 + [1]*41 + [0]*30)
    >>> bisector(universe, mu)
    5.0
    """
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    if np.sum(m) == 0:
        raise ValueError("Cannot defuzzify: membership function has no support")
    
    # Compute cumulative area
    cumulative = np.cumsum(m)
    total_area = cumulative[-1]
    half_area = total_area / 2
    
    # Find bisector point
    idx = np.argmin(np.abs(cumulative - half_area))
    return float(u[idx])


def mom(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None
) -> float:
    """
    Mean of Maximum (MOM) defuzzification method.
    
    Returns the average of all universe values where the membership
    function achieves its maximum value.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
    >>> mom(universe, mu)
    5.0
    """
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    if np.sum(m) == 0:
        raise ValueError("Cannot defuzzify: membership function has no support")
    
    # Find maximum membership
    max_mu = np.max(m)
    
    # Get all values where membership is maximum
    max_indices = np.where(m == max_mu)[0]
    
    # Return mean of those values
    return float(np.mean(u[max_indices]))


def som(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None
) -> float:
    """
    Smallest of Maximum (SOM) defuzzification method.
    
    Returns the smallest universe value where the membership function
    achieves its maximum value.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
    >>> som(universe, mu)
    4.0
    """
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    if np.sum(m) == 0:
        raise ValueError("Cannot defuzzify: membership function has no support")
    
    max_mu = np.max(m)
    max_indices = np.where(m == max_mu)[0]
    return float(u[max_indices[0]])


def lom(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None
) -> float:
    """
    Largest of Maximum (LOM) defuzzification method.
    
    Returns the largest universe value where the membership function
    achieves its maximum value.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    >>> mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
    >>> lom(universe, mu)
    6.0
    """
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    if np.sum(m) == 0:
        raise ValueError("Cannot defuzzify: membership function has no support")
    
    max_mu = np.max(m)
    max_indices = np.where(m == max_mu)[0]
    return float(u[max_indices[-1]])


def center_of_sum(
    fuzzy_sets: list,
    universe: Optional[np.ndarray] = None
) -> float:
    """
    Center of Sum (COS) defuzzification method.
    
    Computes the centroid of the union (max aggregation) of multiple fuzzy sets.
    This is the standard Mamdani defuzzification when aggregating multiple rules.
    
    COS = Σ(x_i * max(μ₁(x_i), μ₂(x_i), ...)) / Σ(max(μ₁(x_i), μ₂(x_i), ...))
    
    Parameters
    ----------
    fuzzy_sets : list of FuzzySet or list of (universe, mu) tuples
        Multiple fuzzy sets to aggregate and defuzzify
    universe : np.ndarray, optional
        Common universe (required if fuzzy_sets are tuples)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Raises
    ------
    ValueError
        If fuzzy sets have no support or incompatible universes
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 11)
    >>> mu1 = np.array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0, 0])
    >>> mu2 = np.array([0, 0, 0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])
    >>> center_of_sum([(universe, mu1), (universe, mu2)])
    4.5
    
    >>> from fuzzy_toolbox import FuzzySet
    >>> fs1 = FuzzySet.from_triangular(universe, 0, 2, 4)
    >>> fs2 = FuzzySet.from_triangular(universe, 6, 8, 10)
    >>> center_of_sum([fs1, fs2])
    5.0
    """
    if not fuzzy_sets:
        raise ValueError("Cannot defuzzify: no fuzzy sets provided")
    
    # Extract universe and membership functions
    if isinstance(fuzzy_sets[0], FuzzySet):
        u = fuzzy_sets[0].universe
        memberships = [fs.mu for fs in fuzzy_sets]
        
        # Verify all use same universe
        for fs in fuzzy_sets[1:]:
            if not np.array_equal(fs.universe, u):
                raise ValueError("All fuzzy sets must have the same universe")
    else:
        # Tuples of (universe, mu)
        if universe is None:
            u = fuzzy_sets[0][0]
        else:
            u = np.asarray(universe)
        memberships = [np.asarray(mu) for _, mu in fuzzy_sets]
    
    # Aggregate using max (union)
    aggregated = np.maximum.reduce(memberships)
    
    # Defuzzify using centroid
    return centroid(u, aggregated)


def center_of_area(
    fuzzy_sets: list,
    universe: Optional[np.ndarray] = None
) -> float:
    """
    Center of Area (COA) defuzzification method.
    
    Computes the weighted centroid where each fuzzy set contributes
    independently. Unlike center_of_sum which takes the max, this sums
    the individual centroids weighted by their areas.
    
    COA = Σ(A_i * COG_i) / Σ(A_i)
    
    where A_i is the area under fuzzy set i, and COG_i is its centroid.
    
    Parameters
    ----------
    fuzzy_sets : list of FuzzySet or list of (universe, mu) tuples
        Multiple fuzzy sets to defuzzify
    universe : np.ndarray, optional
        Common universe (required if fuzzy_sets are tuples)
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Raises
    ------
    ValueError
        If all fuzzy sets have no support
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 11)
    >>> mu1 = np.array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0, 0])
    >>> mu2 = np.array([0, 0, 0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])
    >>> center_of_area([(universe, mu1), (universe, mu2)])
    4.0
    """
    if not fuzzy_sets:
        raise ValueError("Cannot defuzzify: no fuzzy sets provided")
    
    # Extract universe and membership functions
    if isinstance(fuzzy_sets[0], FuzzySet):
        u = fuzzy_sets[0].universe
        memberships = [fs.mu for fs in fuzzy_sets]
    else:
        if universe is None:
            u = fuzzy_sets[0][0]
        else:
            u = np.asarray(universe)
        memberships = [np.asarray(mu) for _, mu in fuzzy_sets]
    
    total_weighted_centroid = 0.0
    total_area = 0.0
    
    for mu in memberships:
        area = np.sum(mu)
        if area > 0:
            cog = np.sum(u * mu) / area
            total_weighted_centroid += area * cog
            total_area += area
    
    if total_area == 0:
        raise ValueError("Cannot defuzzify: all fuzzy sets have no support")
    
    return float(total_weighted_centroid / total_area)


def lambda_cut_method(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None,
    lambda_value: float = 0.5,
    return_interval: bool = False
) -> Union[float, Tuple[float, float]]:
    """
    Lambda-cut (α-cut) defuzzification method.
    
    Finds the interval of universe values where membership >= lambda_value,
    then returns either the interval or its midpoint.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    lambda_value : float, optional
        Cut level between 0 and 1 (default: 0.5)
    return_interval : bool, optional
        If True, return (min, max) interval; if False, return midpoint (default: False)
    
    Returns
    -------
    float or tuple of float
        Midpoint of lambda-cut interval, or (min, max) if return_interval=True
    
    Raises
    ------
    ValueError
        If lambda_value is invalid or no values meet the cut criterion
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 101)
    >>> mu = np.concatenate([np.zeros(30), np.linspace(0, 1, 20), 
    ...                      np.ones(21), np.linspace(1, 0, 20), np.zeros(10)])
    >>> lambda_cut_method(universe, mu, lambda_value=0.5)
    5.0
    >>> lambda_cut_method(universe, mu, lambda_value=0.5, return_interval=True)
    (3.5, 6.5)
    
    >>> from fuzzy_toolbox import FuzzySet
    >>> fs = FuzzySet.from_triangular(universe, 2, 5, 8)
    >>> lambda_cut_method(fs, lambda_value=0.5)
    5.0
    """
    if not 0 <= lambda_value <= 1:
        raise ValueError(f"lambda_value must be between 0 and 1, got {lambda_value}")
    
    if isinstance(universe, FuzzySet):
        u = universe.universe
        m = universe.mu
    else:
        u = np.asarray(universe)
        m = np.asarray(mu)
    
    # Find indices where membership >= lambda_value
    cut_indices = np.where(m >= lambda_value)[0]
    
    if len(cut_indices) == 0:
        raise ValueError(
            f"No values in universe have membership >= {lambda_value}. "
            f"Maximum membership is {np.max(m):.3f}"
        )
    
    # Get interval bounds
    min_val = float(u[cut_indices[0]])
    max_val = float(u[cut_indices[-1]])
    
    if return_interval:
        return (min_val, max_val)
    else:
        return (min_val + max_val) / 2.0


def weighted_average_method(
    values: Union[np.ndarray, list],
    weights: Union[np.ndarray, list]
) -> float:
    """
    Weighted average defuzzification method.
    
    Primarily used for Sugeno fuzzy inference systems where the output
    is computed as a weighted average of crisp consequent values.
    
    y = Σ(w_i * v_i) / Σ(w_i)
    
    Parameters
    ----------
    values : array-like
        Crisp values (rule outputs for Sugeno)
    weights : array-like
        Weights (firing strengths) corresponding to each value
    
    Returns
    -------
    float
        Weighted average of values
    
    Raises
    ------
    ValueError
        If values and weights have different lengths or sum of weights is zero
    
    Examples
    --------
    >>> weighted_average_method([10, 20, 30], [0.1, 0.5, 0.2])
    20.0
    >>> weighted_average_method([5, 15], [0.8, 0.2])
    7.0
    
    Notes
    -----
    This is the standard defuzzification for Takagi-Sugeno-Kang (TSK)
    fuzzy inference systems. The weights are typically rule firing strengths,
    and values are the outputs of zero-order or first-order consequents.
    """
    v = np.asarray(values)
    w = np.asarray(weights)
    
    if len(v) != len(w):
        raise ValueError(
            f"Values and weights must have same length. "
            f"Got {len(v)} values and {len(w)} weights."
        )
    
    if len(v) == 0:
        raise ValueError("Cannot compute weighted average: empty inputs")
    
    sum_weights = np.sum(w)
    
    if sum_weights == 0:
        raise ValueError(
            "Cannot compute weighted average: sum of weights is zero"
        )
    
    # Ensure numerical stability for very small weights
    if sum_weights < 1e-10:
        raise ValueError(
            f"Sum of weights too small for stable computation: {sum_weights}"
        )
    
    return float(np.sum(w * v) / sum_weights)


def defuzz(
    universe: Union[np.ndarray, FuzzySet],
    mu: Optional[np.ndarray] = None,
    method: str = 'centroid'
) -> float:
    """
    General defuzzification function.
    
    Converts a fuzzy set into a crisp value using the specified method.
    
    Parameters
    ----------
    universe : np.ndarray or FuzzySet
        Universe of discourse or FuzzySet object
    mu : np.ndarray, optional
        Membership values (required if universe is array)
    method : str, optional
        Defuzzification method (default: 'centroid')
        Options: 'centroid', 'cog', 'centre_of_gravity', 'bisector', 
                 'mom', 'som', 'lom', 'lambda_cut'
    
    Returns
    -------
    float
        Crisp defuzzified value
    
    Raises
    ------
    ValueError
        If method is unknown or membership function has no support
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 10, 11)
    >>> mu = np.array([0, 0, 0.3, 0.7, 1.0, 0.7, 0.3, 0, 0, 0, 0])
    >>> defuzz(universe, mu, method='centroid')
    4.0
    >>> defuzz(universe, mu, method='mom')
    4.0
    >>> defuzz(universe, mu, method='bisector')
    4.0
    >>> defuzz(universe, mu, method='lambda_cut')
    4.0
    """
    method = method.lower()
    
    if method in ['centroid', 'cog', 'centre_of_gravity']:
        return centroid(universe, mu)
    elif method == 'bisector':
        return bisector(universe, mu)
    elif method == 'mom':
        return mom(universe, mu)
    elif method == 'som':
        return som(universe, mu)
    elif method == 'lom':
        return lom(universe, mu)
    elif method in ['lambda_cut', 'alpha_cut']:
        return lambda_cut_method(universe, mu)
    else:
        raise ValueError(
            f"Unknown defuzzification method: '{method}'. "
            f"Valid methods: 'centroid', 'cog', 'centre_of_gravity', 'bisector', "
            f"'mom', 'som', 'lom', 'lambda_cut'"
        )


# Aliases for convenience
cog = centroid
centre_of_gravity = centroid


__all__ = [
    'defuzz',
    'centroid',
    'cog',
    'centre_of_gravity',
    'bisector',
    'mom',
    'som',
    'lom',
    'center_of_sum',
    'center_of_area',
    'lambda_cut_method',
    'weighted_average_method',
]
