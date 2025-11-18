"""
Fuzzy Operations Module

This module provides fundamental fuzzy set operations that work with both FuzzySet
objects and raw universe/membership arrays. All operations implement standard
fuzzy logic semantics from fuzzy set theory.

Functions accept either:
- FuzzySet objects: operations use their universe and membership values
- Raw arrays: (universe, mu) pairs for maximum flexibility

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
from typing import Union, Tuple, Optional
from .fuzzyset import FuzzySet


def _extract_arrays(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract universe and membership arrays from FuzzySet or tuple.
    
    Parameters
    ----------
    A : FuzzySet or tuple of (universe, mu)
        Input fuzzy set or raw arrays
        
    Returns
    -------
    universe : np.ndarray
        Universe of discourse
    mu : np.ndarray
        Membership values
        
    Examples
    --------
    >>> u, mu = _extract_arrays(fuzzy_set)
    >>> u, mu = _extract_arrays((np.linspace(0, 10, 50), membership_values))
    """
    if isinstance(A, FuzzySet):
        return A.universe, A.mu
    elif isinstance(A, tuple) and len(A) == 2:
        return A[0], A[1]
    else:
        raise TypeError(f"Expected FuzzySet or (universe, mu) tuple, got {type(A)}")


def equality(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
             B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
             tolerance: float = 1e-9) -> bool:
    """
    Check if two fuzzy sets are equal within a tolerance.
    
    Two fuzzy sets are considered equal if they have the same universe
    and their membership values differ by no more than the tolerance.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    tolerance : float, optional
        Maximum allowed difference in membership values (default: 1e-9)
        
    Returns
    -------
    bool
        True if fuzzy sets are equal within tolerance
        
    Examples
    --------
    >>> from fuzzy_toolbox import FuzzySet, triangular
    >>> import numpy as np
    >>> u = np.linspace(0, 10, 50)
    >>> A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
    >>> B = FuzzySet.from_membership_function('B', u, triangular, a=2, b=5, c=8)
    >>> equality(A, B)
    True
    >>> C = FuzzySet.from_membership_function('C', u, triangular, a=3, b=5, c=7)
    >>> equality(A, C)
    False
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    # Check universe equality
    if not np.allclose(u_a, u_b, rtol=tolerance, atol=tolerance):
        return False
    
    # Check membership equality
    return np.allclose(mu_a, mu_b, rtol=tolerance, atol=tolerance)


def complement(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
               name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute the fuzzy complement (negation) of a fuzzy set.
    
    The standard fuzzy complement is defined as: μ_Ā(x) = 1 - μ_A(x)
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        Input fuzzy set
    name : str, optional
        Name for the resulting FuzzySet (only used if A is a FuzzySet)
        
    Returns
    -------
    FuzzySet or np.ndarray
        Complement fuzzy set (same type as input)
        
    Examples
    --------
    >>> from fuzzy_toolbox import FuzzySet
    >>> import numpy as np
    >>> u = np.linspace(0, 10, 50)
    >>> A = FuzzySet('Hot', u, np.array([0.0, 0.5, 1.0, 0.5, 0.0]))
    >>> not_A = complement(A, name='Not Hot')
    >>> # Result: membership values are [1.0, 0.5, 0.0, 0.5, 1.0]
    """
    if isinstance(A, FuzzySet):
        mu_complement = 1.0 - A.mu
        result_name = name if name is not None else f"NOT({A.name})"
        return FuzzySet(result_name, A.universe, mu_complement)
    else:
        universe, mu = _extract_arrays(A)
        return 1.0 - mu


def intersection_min(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                     B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                     name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy intersection using minimum t-norm.
    
    The minimum t-norm is the most common fuzzy AND operator:
    μ_{A∩B}(x) = min(μ_A(x), μ_B(x))
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Intersection fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.2, 0.6, 0.8, 0.4, 0.1]))
    >>> B = FuzzySet('B', u, np.array([0.3, 0.5, 0.7, 0.6, 0.2]))
    >>> C = intersection_min(A, B, name='A AND B')
    >>> # Result: [0.2, 0.5, 0.7, 0.4, 0.1]
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = np.minimum(mu_a, mu_b)
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name} ∩ {B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def union_max(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
              B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
              name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy union using maximum s-norm.
    
    The maximum s-norm is the most common fuzzy OR operator:
    μ_{A∪B}(x) = max(μ_A(x), μ_B(x))
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Union fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.2, 0.6, 0.8, 0.4, 0.1]))
    >>> B = FuzzySet('B', u, np.array([0.3, 0.5, 0.7, 0.6, 0.2]))
    >>> C = union_max(A, B, name='A OR B')
    >>> # Result: [0.3, 0.6, 0.8, 0.6, 0.2]
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = np.maximum(mu_a, mu_b)
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name} ∪ {B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def algebraic_product(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                      B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                      name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy intersection using algebraic product t-norm.
    
    The algebraic product is an alternative to minimum for fuzzy AND:
    μ_{A·B}(x) = μ_A(x) · μ_B(x)
    
    This operation produces more drastic results than minimum, as it
    multiplies membership values, making the result smaller.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Algebraic product fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.5, 0.8, 1.0, 0.6, 0.3]))
    >>> B = FuzzySet('B', u, np.array([0.4, 0.7, 0.9, 0.8, 0.5]))
    >>> C = algebraic_product(A, B, name='A·B')
    >>> # Result: [0.20, 0.56, 0.90, 0.48, 0.15]
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = mu_a * mu_b
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name}·{B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def algebraic_sum(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                  B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                  name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy union using algebraic sum s-norm.
    
    The algebraic sum is an alternative to maximum for fuzzy OR:
    μ_{A⊕B}(x) = μ_A(x) + μ_B(x) - μ_A(x)·μ_B(x)
    
    This ensures the result stays in [0,1] while being more aggressive
    than maximum. It's the probabilistic sum assuming independence.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Algebraic sum fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.3, 0.5, 0.7, 0.4, 0.2]))
    >>> B = FuzzySet('B', u, np.array([0.4, 0.6, 0.5, 0.3, 0.1]))
    >>> C = algebraic_sum(A, B, name='A⊕B')
    >>> # Result: [0.58, 0.80, 0.85, 0.58, 0.28]
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = mu_a + mu_b - mu_a * mu_b
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name}⊕{B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def algebraic_difference(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                         B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                         name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy difference using algebraic difference operator.
    
    The algebraic difference removes B from A with compensation:
    μ_{A⊖B}(x) = min(1, μ_A(x) - μ_B(x) + μ_A(x)·μ_B(x))
    
    This operation implements A AND NOT(B) with a compensating term
    (μ_A·μ_B) that softens the difference. The compensation prevents
    the result from becoming too small when both sets have high membership.
    
    Intuition: When both A and B are strong (high membership), the product
    term adds back some membership, acknowledging that "A without B" should
    still retain some of A's strength when the overlap is significant.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        Fuzzy set to subtract from
    B : FuzzySet or (universe, mu)
        Fuzzy set to subtract
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Algebraic difference fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.8, 0.9, 0.7, 0.6, 0.5]))
    >>> B = FuzzySet('B', u, np.array([0.3, 0.4, 0.5, 0.2, 0.1]))
    >>> C = algebraic_difference(A, B, name='A⊖B')
    >>> # Result: [0.74, 0.86, 0.55, 0.52, 0.45]
    >>> # Notice the compensation: at x=0, 0.8-0.3+0.24=0.74 (vs 0.5 for simple difference)
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    # Algebraic difference with compensation term
    # The compensation term (mu_a * mu_b) can cause negative values when mu_b > mu_a,
    # so we need to clip to [0, 1]
    mu_result = np.clip(mu_a - mu_b + mu_a * mu_b, 0.0, 1.0)
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name}⊖{B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def bounded_sum(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy union using bounded sum (Łukasiewicz t-conorm).
    
    The bounded sum is a bold fuzzy OR operator:
    μ_{A⊕B}(x) = min(1, μ_A(x) + μ_B(x))
    
    This operator reaches maximum (1.0) more quickly than standard
    maximum or algebraic sum, making it useful for aggressive unions.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set
    B : FuzzySet or (universe, mu)
        Second fuzzy set
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Bounded sum fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.3, 0.6, 0.8, 0.5, 0.2]))
    >>> B = FuzzySet('B', u, np.array([0.4, 0.5, 0.7, 0.6, 0.3]))
    >>> C = bounded_sum(A, B, name='A⊞B')
    >>> # Result: [0.7, 1.0, 1.0, 1.0, 0.5]
    >>> # Saturates at 1.0 when sum exceeds 1
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = np.minimum(1.0, mu_a + mu_b)
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name}⊞{B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def bounded_difference(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                       B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                       name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Compute fuzzy difference using bounded difference (Łukasiewicz t-norm dual).
    
    The bounded difference is a strict fuzzy subtraction:
    μ_{A⊟B}(x) = max(0, μ_A(x) - μ_B(x))
    
    This implements "A without B" by directly subtracting membership
    values and clipping to ensure non-negativity. It's the dual of
    bounded sum under fuzzy negation.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        Fuzzy set to subtract from
    B : FuzzySet or (universe, mu)
        Fuzzy set to subtract
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Bounded difference fuzzy set
        
    Raises
    ------
    ValueError
        If universes don't match
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('A', u, np.array([0.8, 0.7, 0.6, 0.5, 0.4]))
    >>> B = FuzzySet('B', u, np.array([0.3, 0.5, 0.8, 0.2, 0.1]))
    >>> C = bounded_difference(A, B, name='A⊟B')
    >>> # Result: [0.5, 0.2, 0.0, 0.3, 0.3]
    >>> # Clamps negative values to 0
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    if not np.array_equal(u_a, u_b):
        raise ValueError("Fuzzy sets must have the same universe of discourse")
    
    mu_result = np.maximum(0.0, mu_a - mu_b)
    
    if isinstance(A, FuzzySet) and isinstance(B, FuzzySet):
        result_name = name if name is not None else f"{A.name}⊟{B.name}"
        return FuzzySet(result_name, u_a, mu_result)
    else:
        return mu_result


def scalar_multiply(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                    alpha: float,
                    name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Multiply membership values by a scalar with clipping.
    
    Scales the fuzzy set's membership function by a constant factor:
    μ_{αA}(x) = clip(α·μ_A(x), 0, 1)
    
    This operation is useful for hedging (e.g., "very", "somewhat")
    and for adjusting rule weights in fuzzy inference systems.
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        Input fuzzy set
    alpha : float
        Scalar multiplier
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Scaled fuzzy set with membership clipped to [0, 1]
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('Hot', u, np.array([0.2, 0.5, 0.8, 0.9, 1.0]))
    >>> # Increase intensity
    >>> B = scalar_multiply(A, 1.2, name='Very Hot')
    >>> # Result: [0.24, 0.60, 0.96, 1.0, 1.0] (clipped at 1.0)
    >>> # Decrease intensity
    >>> C = scalar_multiply(A, 0.5, name='Somewhat Hot')
    >>> # Result: [0.1, 0.25, 0.4, 0.45, 0.5]
    """
    if isinstance(A, FuzzySet):
        mu_scaled = np.clip(alpha * A.mu, 0.0, 1.0)
        result_name = name if name is not None else f"{alpha}·{A.name}"
        return FuzzySet(result_name, A.universe, mu_scaled)
    else:
        universe, mu = _extract_arrays(A)
        return np.clip(alpha * mu, 0.0, 1.0)


def power(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
          p: float,
          name: Optional[str] = None) -> Union[FuzzySet, np.ndarray]:
    """
    Raise membership values to a power (concentration/dilation).
    
    Applies a power transformation to membership values:
    μ_{A^p}(x) = (μ_A(x))^p
    
    This operation implements linguistic hedges:
    - p > 1: concentration (e.g., "very", p=2)
    - p < 1: dilation (e.g., "somewhat", p=0.5)
    - p = 1: identity
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        Input fuzzy set
    p : float
        Power exponent (must be positive)
    name : str, optional
        Name for the resulting FuzzySet
        
    Returns
    -------
    FuzzySet or np.ndarray
        Fuzzy set with powered membership values
        
    Raises
    ------
    ValueError
        If p is not positive
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> u = np.linspace(0, 10, 5)
    >>> A = FuzzySet('Warm', u, np.array([0.0, 0.4, 0.7, 0.9, 1.0]))
    >>> # Concentration (very warm)
    >>> B = power(A, 2.0, name='Very Warm')
    >>> # Result: [0.0, 0.16, 0.49, 0.81, 1.0]
    >>> # Dilation (somewhat warm)
    >>> C = power(A, 0.5, name='Somewhat Warm')
    >>> # Result: [0.0, 0.63, 0.84, 0.95, 1.0]
    """
    if p <= 0:
        raise ValueError(f"Power must be positive, got p={p}")
    
    if isinstance(A, FuzzySet):
        mu_powered = A.mu ** p
        result_name = name if name is not None else f"{A.name}^{p}"
        return FuzzySet(result_name, A.universe, mu_powered)
    else:
        universe, mu = _extract_arrays(A)
        return mu ** p


def cartesian_product(A: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]], 
                      B: Union[FuzzySet, Tuple[np.ndarray, np.ndarray]],
                      t_norm: str = 'product') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the fuzzy Cartesian product of two fuzzy sets.
    
    The Cartesian product creates a 2D fuzzy relation R ⊆ U_A × U_B:
    μ_R(x, y) = T(μ_A(x), μ_B(y))
    
    where T is a t-norm (default: algebraic product).
    
    This operation is fundamental for fuzzy relations and is used in:
    - Fuzzy rule bases (IF-THEN rules)
    - Multi-dimensional fuzzy sets
    - Fuzzy relational composition
    
    Parameters
    ----------
    A : FuzzySet or (universe, mu)
        First fuzzy set with universe U_A
    B : FuzzySet or (universe, mu)
        Second fuzzy set with universe U_B
    t_norm : str, optional
        T-norm to use for combining memberships (default: 'product')
        Options: 'product', 'minimum'
        
    Returns
    -------
    u_a : np.ndarray
        Universe of A (rows), shape (n,)
    u_b : np.ndarray
        Universe of B (columns), shape (m,)
    mu_matrix : np.ndarray
        2D membership matrix, shape (n, m)
        mu_matrix[i, j] = T(mu_a[i], mu_b[j])
        
    Raises
    ------
    ValueError
        If t_norm is not recognized
        
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet
    >>> # Temperature fuzzy sets
    >>> u_temp = np.linspace(0, 100, 5)
    >>> Cold = FuzzySet('Cold', u_temp, np.array([1.0, 0.7, 0.3, 0.0, 0.0]))
    >>> # Pressure fuzzy sets
    >>> u_press = np.linspace(0, 10, 4)
    >>> Low = FuzzySet('Low', u_press, np.array([1.0, 0.6, 0.2, 0.0]))
    >>> # Cartesian product: (Cold Temperature, Low Pressure)
    >>> temp_vals, press_vals, relation = cartesian_product(Cold, Low)
    >>> # relation is 5x4 matrix
    >>> # relation[i,j] represents membership of (temp[i], pressure[j]) in the relation
    >>> print(relation.shape)
    (5, 4)
    >>> # Use minimum t-norm instead
    >>> temp_vals, press_vals, relation_min = cartesian_product(Cold, Low, t_norm='minimum')
    """
    u_a, mu_a = _extract_arrays(A)
    u_b, mu_b = _extract_arrays(B)
    
    # Ensure 1D arrays
    mu_a = np.atleast_1d(mu_a)
    mu_b = np.atleast_1d(mu_b)
    
    # Create meshgrid for broadcasting
    mu_a_grid, mu_b_grid = np.meshgrid(mu_a, mu_b, indexing='ij')
    
    # Apply t-norm
    if t_norm == 'product':
        mu_matrix = mu_a_grid * mu_b_grid
    elif t_norm == 'minimum':
        mu_matrix = np.minimum(mu_a_grid, mu_b_grid)
    else:
        raise ValueError(f"Unknown t-norm: {t_norm}. Use 'product' or 'minimum'")
    
    return u_a, u_b, mu_matrix


# Convenience aliases for common operations
AND = intersection_min
OR = union_max
NOT = complement


__all__ = [
    'equality',
    'complement',
    'intersection_min',
    'union_max',
    'algebraic_product',
    'algebraic_sum',
    'algebraic_difference',
    'bounded_sum',
    'bounded_difference',
    'scalar_multiply',
    'power',
    'cartesian_product',
    'AND',
    'OR',
    'NOT',
]
