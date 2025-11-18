"""
Fuzzy Relation Composition Module

This module provides functions for creating and composing fuzzy relations.
Fuzzy relations are fundamental for multi-dimensional fuzzy reasoning,
fuzzy rule bases, and approximate reasoning.

Key concepts:
- Fuzzy relation: A fuzzy set defined on the Cartesian product of universes
- Composition: Combining two relations to derive a new relation
- Max-min composition: Standard composition using max and min operators
- Max-product composition: Alternative composition using max and product

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
from typing import Union, Tuple, Literal


def cartesian_product(
    A: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
    B: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
    operator: Literal['product', 'min'] = 'product'
) -> np.ndarray:
    """
    Compute the fuzzy Cartesian product of two fuzzy sets.
    
    Creates a 2D fuzzy relation R on U × V where:
    - For 'product': μ_R(u, v) = μ_A(u) · μ_B(v)
    - For 'min': μ_R(u, v) = min(μ_A(u), μ_B(v))
    
    This is fundamental for constructing fuzzy relations from fuzzy sets,
    particularly in fuzzy rule bases where conditions combine multiple
    input variables.
    
    Parameters
    ----------
    A : np.ndarray or tuple of (universe, membership)
        First fuzzy set. If array, treated as membership values.
        If tuple, extracts membership from (universe, mu).
    B : np.ndarray or tuple of (universe, membership)
        Second fuzzy set. Same format as A.
    operator : {'product', 'min'}, default='product'
        T-norm operator for combining memberships:
        - 'product': Algebraic product (element-wise multiplication)
        - 'min': Minimum operator (Gödel t-norm)
    
    Returns
    -------
    relation : np.ndarray
        2D array of shape (len(A), len(B)) representing the fuzzy relation.
        relation[i, j] = operator(μ_A[i], μ_B[j])
    
    Raises
    ------
    ValueError
        If operator is not 'product' or 'min'
        If input arrays are empty or have incompatible shapes
    
    Examples
    --------
    Basic usage with membership arrays:
    
    >>> import numpy as np
    >>> # Temperature fuzzy set: [Cold, Mild, Hot]
    >>> mu_temp = np.array([0.8, 0.5, 0.2])
    >>> # Pressure fuzzy set: [Low, Medium, High]
    >>> mu_press = np.array([0.6, 0.9, 0.3])
    >>> # Create relation: Temperature × Pressure
    >>> R = cartesian_product(mu_temp, mu_press, operator='product')
    >>> R.shape
    (3, 3)
    >>> R[0, 1]  # Membership of (Cold, Medium)
    0.72
    
    Using minimum operator:
    
    >>> R_min = cartesian_product(mu_temp, mu_press, operator='min')
    >>> R_min[0, 1]  # min(0.8, 0.9)
    0.8
    
    With universe information (tuple input):
    
    >>> temp_universe = np.linspace(0, 100, 3)
    >>> temp_set = (temp_universe, mu_temp)
    >>> press_universe = np.linspace(0, 10, 3)
    >>> press_set = (press_universe, mu_press)
    >>> R = cartesian_product(temp_set, press_set)
    >>> # Returns only the relation matrix, universes discarded
    
    Fuzzy rule base construction:
    
    >>> # IF Temperature is High AND Pressure is Low THEN ...
    >>> high_temp = np.array([0.0, 0.3, 0.8, 1.0])
    >>> low_press = np.array([1.0, 0.7, 0.2, 0.0])
    >>> # Antecedent: (High Temperature, Low Pressure)
    >>> antecedent = cartesian_product(high_temp, low_press, operator='min')
    >>> # Each cell represents the firing strength of that combination
    
    Notes
    -----
    - Product operator is more discriminative (produces smaller values)
    - Min operator is more conservative (preserves larger values)
    - Product: Always ≤ min for values in [0, 1]
    - The resulting relation can be composed with other relations
    - Common in Mamdani fuzzy inference systems
    
    See Also
    --------
    compose_relations : Compose two fuzzy relations
    """
    # Extract membership arrays
    if isinstance(A, tuple):
        mu_a = A[1]
    else:
        mu_a = A
    
    if isinstance(B, tuple):
        mu_b = B[1]
    else:
        mu_b = B
    
    # Validate inputs
    mu_a = np.atleast_1d(mu_a)
    mu_b = np.atleast_1d(mu_b)
    
    if mu_a.size == 0 or mu_b.size == 0:
        raise ValueError("Input fuzzy sets cannot be empty")
    
    if mu_a.ndim != 1 or mu_b.ndim != 1:
        raise ValueError("Input membership arrays must be 1-dimensional")
    
    # Create meshgrid for broadcasting
    mu_a_grid, mu_b_grid = np.meshgrid(mu_a, mu_b, indexing='ij')
    
    # Apply operator
    if operator == 'product':
        relation = mu_a_grid * mu_b_grid
    elif operator == 'min':
        relation = np.minimum(mu_a_grid, mu_b_grid)
    else:
        raise ValueError(f"Unknown operator: '{operator}'. Use 'product' or 'min'")
    
    return relation


def compose_relations(
    R: np.ndarray,
    S: np.ndarray,
    composition: Literal['max-min', 'max-product'] = 'max-min'
) -> np.ndarray:
    """
    Compose two fuzzy relations using max-min or max-product composition.
    
    Given:
    - R: Fuzzy relation on U × V (shape: m × n)
    - S: Fuzzy relation on V × W (shape: n × p)
    
    Computes:
    - T = R ∘ S: Fuzzy relation on U × W (shape: m × p)
    
    Composition formulas:
    - Max-min: μ_T(u, w) = max_v[min(μ_R(u, v), μ_S(v, w))]
    - Max-product: μ_T(u, w) = max_v[μ_R(u, v) · μ_S(v, w)]
    
    This operation is fundamental for chaining fuzzy rules and implementing
    approximate reasoning in fuzzy expert systems.
    
    Parameters
    ----------
    R : np.ndarray
        First fuzzy relation, shape (m, n).
        Represents relation on U × V.
    S : np.ndarray
        Second fuzzy relation, shape (n, p).
        Represents relation on V × W.
        The intermediate dimension (n) must match R's second dimension.
    composition : {'max-min', 'max-product'}, default='max-min'
        Composition operator:
        - 'max-min': Zadeh's max-min composition (standard)
        - 'max-product': Max-product composition (more discriminative)
    
    Returns
    -------
    T : np.ndarray
        Composed fuzzy relation, shape (m, p).
        Represents the relation R ∘ S on U × W.
    
    Raises
    ------
    ValueError
        If R and S have incompatible dimensions (R.shape[1] != S.shape[0])
        If composition type is not recognized
        If inputs are not 2D arrays
    
    Examples
    --------
    Basic max-min composition:
    
    >>> import numpy as np
    >>> # R: "x is related to y"
    >>> R = np.array([[0.8, 0.3, 0.1],
    ...               [0.5, 0.9, 0.4],
    ...               [0.2, 0.6, 0.7]])
    >>> # S: "y is related to z"
    >>> S = np.array([[0.7, 0.4],
    ...               [0.6, 0.9],
    ...               [0.3, 0.5]])
    >>> # T: "x is related to z" (through y)
    >>> T = compose_relations(R, S, composition='max-min')
    >>> T.shape
    (3, 2)
    >>> # T[0,0] = max(min(0.8,0.7), min(0.3,0.6), min(0.1,0.3))
    >>> #        = max(0.7, 0.3, 0.1) = 0.7
    >>> T[0, 0]
    0.7
    
    Max-product composition:
    
    >>> T_prod = compose_relations(R, S, composition='max-product')
    >>> # T[0,0] = max(0.8*0.7, 0.3*0.6, 0.1*0.3)
    >>> #        = max(0.56, 0.18, 0.03) = 0.56
    >>> T_prod[0, 0]
    0.56
    
    Chaining fuzzy rules:
    
    >>> # Rule 1: IF Temperature is High THEN Fan is On
    >>> # R: Temperature × Fan_Speed
    >>> R = np.array([[0.0, 0.2, 0.8],   # Cold → [Off, Low, High]
    ...               [0.1, 0.7, 0.6],   # Warm → [Off, Low, High]
    ...               [0.0, 0.3, 0.9]])  # Hot  → [Off, Low, High]
    >>> 
    >>> # Rule 2: IF Fan is On THEN Noise is Present
    >>> # S: Fan_Speed × Noise_Level
    >>> S = np.array([[0.1, 0.0],   # Off  → [Quiet, Loud]
    ...               [0.6, 0.4],   # Low  → [Quiet, Loud]
    ...               [0.2, 0.9]])  # High → [Quiet, Loud]
    >>> 
    >>> # Composed: Temperature → Noise (through Fan)
    >>> T = compose_relations(R, S, composition='max-min')
    >>> # T shows how temperature relates to noise level
    
    Multi-step reasoning:
    
    >>> # Compose multiple relations: R1 ∘ R2 ∘ R3
    >>> # Can compose pairwise: (R1 ∘ R2) ∘ R3
    >>> R1 = np.array([[0.8, 0.3], [0.5, 0.9]])
    >>> R2 = np.array([[0.7, 0.4, 0.2], [0.6, 0.9, 0.5]])
    >>> R3 = np.array([[0.5, 0.8], [0.7, 0.6], [0.9, 0.4]])
    >>> T_intermediate = compose_relations(R1, R2)
    >>> T_final = compose_relations(T_intermediate, R3)
    >>> T_final.shape
    (2, 2)
    
    Notes
    -----
    - Max-min composition is standard in fuzzy logic (Zadeh, 1965)
    - Max-product is more discriminative but less common
    - Composition is associative: (R ∘ S) ∘ T = R ∘ (S ∘ T)
    - Generally not commutative: R ∘ S ≠ S ∘ R
    - Used in fuzzy inference for rule chaining
    - Essential for approximate reasoning
    
    Mathematical Background
    -----------------------
    The max-min composition implements:
        μ_{R∘S}(u, w) = ⋁_v [μ_R(u, v) ∧ μ_S(v, w)]
    
    Where ⋁ is supremum (max) and ∧ is infimum (min).
    
    This represents: "u is related to w if there exists some v such that
    u is related to v AND v is related to w, choosing the strongest path."
    
    See Also
    --------
    cartesian_product : Create fuzzy relations from fuzzy sets
    """
    # Validate inputs
    if R.ndim != 2 or S.ndim != 2:
        raise ValueError(f"Both relations must be 2D arrays. Got R.ndim={R.ndim}, S.ndim={S.ndim}")
    
    m, n_r = R.shape
    n_s, p = S.shape
    
    if n_r != n_s:
        raise ValueError(
            f"Incompatible dimensions for composition. "
            f"R has shape {R.shape}, S has shape {S.shape}. "
            f"R's second dimension ({n_r}) must equal S's first dimension ({n_s})."
        )
    
    # Initialize result
    T = np.zeros((m, p))
    
    # Perform composition
    if composition == 'max-min':
        # Max-min composition: T[i,k] = max_j(min(R[i,j], S[j,k]))
        for i in range(m):
            for k in range(p):
                # For each (u_i, w_k) pair, find max over all intermediate v_j
                values = np.minimum(R[i, :], S[:, k])
                T[i, k] = np.max(values)
    
    elif composition == 'max-product':
        # Max-product composition: T[i,k] = max_j(R[i,j] * S[j,k])
        for i in range(m):
            for k in range(p):
                # For each (u_i, w_k) pair, find max over all intermediate v_j
                values = R[i, :] * S[:, k]
                T[i, k] = np.max(values)
    
    else:
        raise ValueError(
            f"Unknown composition type: '{composition}'. "
            f"Use 'max-min' or 'max-product'"
        )
    
    return T


def compose_relations_vectorized(
    R: np.ndarray,
    S: np.ndarray,
    composition: Literal['max-min', 'max-product'] = 'max-min'
) -> np.ndarray:
    """
    Vectorized version of compose_relations for better performance.
    
    Uses NumPy broadcasting and vectorization to avoid explicit loops,
    making it significantly faster for large relations.
    
    Parameters
    ----------
    R : np.ndarray
        First fuzzy relation, shape (m, n)
    S : np.ndarray
        Second fuzzy relation, shape (n, p)
    composition : {'max-min', 'max-product'}, default='max-min'
        Composition operator
    
    Returns
    -------
    T : np.ndarray
        Composed relation, shape (m, p)
    
    Examples
    --------
    >>> import numpy as np
    >>> R = np.random.rand(100, 50)
    >>> S = np.random.rand(50, 80)
    >>> T = compose_relations_vectorized(R, S, composition='max-min')
    >>> T.shape
    (100, 80)
    
    Notes
    -----
    This is functionally equivalent to compose_relations but uses
    vectorized operations for improved performance on large matrices.
    
    See Also
    --------
    compose_relations : Loop-based version with detailed documentation
    """
    # Validate inputs
    if R.ndim != 2 or S.ndim != 2:
        raise ValueError(f"Both relations must be 2D arrays. Got R.ndim={R.ndim}, S.ndim={S.ndim}")
    
    if R.shape[1] != S.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: R{R.shape} and S{S.shape}. "
            f"R.shape[1] must equal S.shape[0]"
        )
    
    if composition == 'max-min':
        # Expand dimensions for broadcasting: R(m,n,1) and S(1,n,p)
        # Then compute min along axis 1, then max along axis 1
        R_expanded = R[:, :, np.newaxis]  # (m, n, 1)
        S_expanded = S[np.newaxis, :, :]  # (1, n, p)
        combined = np.minimum(R_expanded, S_expanded)  # (m, n, p)
        T = np.max(combined, axis=1)  # (m, p)
    
    elif composition == 'max-product':
        # Same broadcasting strategy but with multiplication
        R_expanded = R[:, :, np.newaxis]  # (m, n, 1)
        S_expanded = S[np.newaxis, :, :]  # (1, n, p)
        combined = R_expanded * S_expanded  # (m, n, p)
        T = np.max(combined, axis=1)  # (m, p)
    
    else:
        raise ValueError(f"Unknown composition: '{composition}'. Use 'max-min' or 'max-product'")
    
    return T


# Alias for the vectorized version (recommended for production use)
compose = compose_relations_vectorized


__all__ = [
    'cartesian_product',
    'compose_relations',
    'compose_relations_vectorized',
    'compose',
]
