"""
Fuzzy Membership Functions

This module provides various membership function implementations for fuzzy logic systems.
All functions return numpy arrays with values clipped to the range [0, 1].
"""

import numpy as np
from typing import Union, List, Tuple


def triangular(
    x: Union[float, np.ndarray],
    a: float,
    b: float,
    c: float
) -> np.ndarray:
    """
    Triangular membership function.
    
    The function is defined as:
    - 0 for x <= a
    - linear rise from a to b
    - linear fall from b to c
    - 0 for x >= c
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) at which to evaluate the membership function
    a : float
        Left foot of the triangle (membership = 0)
    b : float
        Peak of the triangle (membership = 1)
    c : float
        Right foot of the triangle (membership = 0)
    
    Returns
    -------
    np.ndarray
        Membership values in range [0, 1]
    
    Raises
    ------
    ValueError
        If a > b or b > c
    
    Examples
    --------
    >>> x = np.linspace(0, 10, 11)
    >>> mu = triangular(x, 2, 5, 8)
    >>> mu[5]  # At peak
    1.0
    """
    if not (a <= b <= c):
        raise ValueError(f"Triangular parameters must satisfy a <= b <= c, got a={a}, b={b}, c={c}")
    
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.zeros_like(x)
    
    # Left slope: from a to b
    if b != a:
        left_mask = (x >= a) & (x <= b)
        y[left_mask] = (x[left_mask] - a) / (b - a)
    
    # Right slope: from b to c
    if c != b:
        right_mask = (x > b) & (x <= c)
        y[right_mask] = (c - x[right_mask]) / (c - b)
    
    # Handle the peak case where a == b or b == c
    if a == b:
        y[x == a] = 1.0
    if b == c:
        y[x == b] = 1.0
    
    return np.clip(y, 0.0, 1.0)


def trapezoidal(
    x: Union[float, np.ndarray],
    a: float,
    b: float,
    c: float,
    d: float
) -> np.ndarray:
    """
    Trapezoidal membership function.
    
    The function is defined as:
    - 0 for x <= a
    - linear rise from a to b
    - 1 from b to c (plateau)
    - linear fall from c to d
    - 0 for x >= d
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) at which to evaluate the membership function
    a : float
        Left foot of the trapezoid (membership = 0)
    b : float
        Left shoulder of the trapezoid (membership = 1 starts)
    c : float
        Right shoulder of the trapezoid (membership = 1 ends)
    d : float
        Right foot of the trapezoid (membership = 0)
    
    Returns
    -------
    np.ndarray
        Membership values in range [0, 1]
    
    Raises
    ------
    ValueError
        If a > b or b > c or c > d
    
    Examples
    --------
    >>> x = np.linspace(0, 10, 11)
    >>> mu = trapezoidal(x, 2, 4, 6, 8)
    >>> mu[5]  # On plateau
    1.0
    """
    if not (a <= b <= c <= d):
        raise ValueError(f"Trapezoidal parameters must satisfy a <= b <= c <= d, "
                        f"got a={a}, b={b}, c={c}, d={d}")
    
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.zeros_like(x)
    
    # Left slope: from a to b
    if b != a:
        left_mask = (x >= a) & (x <= b)
        y[left_mask] = (x[left_mask] - a) / (b - a)
    
    # Plateau: from b to c
    plateau_mask = (x >= b) & (x <= c)
    y[plateau_mask] = 1.0
    
    # Right slope: from c to d
    if d != c:
        right_mask = (x > c) & (x <= d)
        y[right_mask] = (d - x[right_mask]) / (d - c)
    
    return np.clip(y, 0.0, 1.0)


def gaussian(
    x: Union[float, np.ndarray],
    mean: float,
    sigma: float
) -> np.ndarray:
    """
    Gaussian membership function.
    
    The function is defined as:
    μ(x) = exp(-0.5 * ((x - mean) / sigma)^2)
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) at which to evaluate the membership function
    mean : float
        Center of the Gaussian curve (membership = 1)
    sigma : float
        Standard deviation, controls the width of the curve
        Must be positive
    
    Returns
    -------
    np.ndarray
        Membership values in range [0, 1]
    
    Raises
    ------
    ValueError
        If sigma <= 0
    
    Examples
    --------
    >>> x = np.linspace(0, 10, 101)
    >>> mu = gaussian(x, 5.0, 1.5)
    >>> mu[50]  # At mean
    1.0
    """
    if sigma <= 0:
        raise ValueError(f"Sigma must be positive, got sigma={sigma}")
    
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.exp(-0.5 * ((x - mean) / sigma) ** 2)
    
    return np.clip(y, 0.0, 1.0)


def singleton(
    x: Union[float, np.ndarray],
    location: float
) -> np.ndarray:
    """
    Singleton membership function.
    
    Returns 1.0 at exactly the location value, 0.0 everywhere else.
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) at which to evaluate the membership function
    location : float
        The point where membership is 1.0
    
    Returns
    -------
    np.ndarray
        Membership values: 1.0 at location, 0.0 elsewhere
    
    Examples
    --------
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> mu = singleton(x, 3.0)
    >>> mu
    array([0., 0., 1., 0., 0.])
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.where(np.isclose(x, location), 1.0, 0.0)
    
    return y


def custom_from_points(
    x: Union[float, np.ndarray],
    points: List[Tuple[float, float]]
) -> np.ndarray:
    """
    Custom membership function from interpolated points.
    
    Creates a piecewise linear membership function by interpolating
    between the provided (x, membership) points. Values outside the
    range of provided points are extrapolated as 0.0. All membership
    values are clipped to [0, 1].
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) at which to evaluate the membership function
    points : List[Tuple[float, float]]
        List of (x_i, mu_i) tuples defining the membership function.
        x_i values should be in ascending order.
        mu_i values represent membership degrees (will be clipped to [0, 1])
    
    Returns
    -------
    np.ndarray
        Membership values in range [0, 1]
    
    Raises
    ------
    ValueError
        If points list is empty or has fewer than 2 points
    
    Examples
    --------
    >>> x = np.linspace(0, 10, 11)
    >>> points = [(0, 0), (3, 0.5), (5, 1.0), (7, 0.5), (10, 0)]
    >>> mu = custom_from_points(x, points)
    >>> mu[5]
    1.0
    
    Notes
    -----
    - Points are automatically sorted by x-coordinate
    - Linear interpolation is used between points
    - Values outside the point range are set to 0.0
    """
    if not points or len(points) < 2:
        raise ValueError(f"Need at least 2 points for interpolation, got {len(points) if points else 0}")
    
    x = np.atleast_1d(np.asarray(x, dtype=float))
    
    # Sort points by x-coordinate
    sorted_points = sorted(points, key=lambda p: p[0])
    
    # Extract x and mu coordinates
    x_points = np.array([p[0] for p in sorted_points], dtype=float)
    mu_points = np.array([p[1] for p in sorted_points], dtype=float)
    
    # Clip membership values to [0, 1]
    mu_points = np.clip(mu_points, 0.0, 1.0)
    
    # Interpolate (returns 0 outside the range by default with bounds_error=False, fill_value=0)
    y = np.interp(x, x_points, mu_points, left=0.0, right=0.0)
    
    return np.clip(y, 0.0, 1.0)


# Convenience aliases for common use cases
def trimf(x: Union[float, np.ndarray], params: Tuple[float, float, float]) -> np.ndarray:
    """
    Convenience wrapper for triangular membership function.
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s)
    params : Tuple[float, float, float]
        Tuple of (a, b, c) parameters
    
    Returns
    -------
    np.ndarray
        Membership values
    """
    return triangular(x, *params)


def trapmf(x: Union[float, np.ndarray], params: Tuple[float, float, float, float]) -> np.ndarray:
    """
    Convenience wrapper for trapezoidal membership function.
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s)
    params : Tuple[float, float, float, float]
        Tuple of (a, b, c, d) parameters
    
    Returns
    -------
    np.ndarray
        Membership values
    """
    return trapezoidal(x, *params)


def gaussmf(x: Union[float, np.ndarray], params: Tuple[float, float]) -> np.ndarray:
    """
    Convenience wrapper for Gaussian membership function.
    
    Parameters
    ----------
    x : float or np.ndarray
        Input value(s)
    params : Tuple[float, float]
        Tuple of (mean, sigma) parameters
    
    Returns
    -------
    np.ndarray
        Membership values
    """
    return gaussian(x, *params)
