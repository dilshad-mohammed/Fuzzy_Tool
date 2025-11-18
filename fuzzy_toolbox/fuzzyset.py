"""
Fuzzy Set Implementation

This module provides a FuzzySet class for representing and manipulating fuzzy sets.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Union, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


@dataclass
class FuzzySet:
    """
    A fuzzy set defined over a universe of discourse.
    
    A fuzzy set is characterized by a membership function that maps each element
    of the universe to a membership degree in [0, 1].
    
    Attributes
    ----------
    name : str
        Name/label for this fuzzy set (e.g., "low", "medium", "high")
    universe : np.ndarray
        Universe of discourse - the domain over which the set is defined
    mu : np.ndarray
        Membership values corresponding to each element in universe.
        Must be same length as universe and values in [0, 1]
    
    Examples
    --------
    >>> universe = np.linspace(0, 10, 100)
    >>> mu = np.array([...])  # membership values
    >>> fs = FuzzySet("medium", universe, mu)
    >>> fs.plot()
    """
    
    name: str
    universe: np.ndarray
    mu: np.ndarray
    _validated: bool = field(default=False, init=False, repr=False)
    
    def __post_init__(self):
        """Validate the fuzzy set after initialization."""
        # Convert to numpy arrays if needed
        self.universe = np.asarray(self.universe, dtype=float)
        self.mu = np.asarray(self.mu, dtype=float)
        
        # Validate
        self._validate()
        self._validated = True
    
    def _validate(self):
        """
        Validate the fuzzy set properties.
        
        Raises
        ------
        ValueError
            If validation fails
        """
        # Check universe is 1D
        if self.universe.ndim != 1:
            raise ValueError(f"Universe must be 1-dimensional, got shape {self.universe.shape}")
        
        # Check mu is 1D
        if self.mu.ndim != 1:
            raise ValueError(f"Membership (mu) must be 1-dimensional, got shape {self.mu.shape}")
        
        # Check same length
        if len(self.universe) != len(self.mu):
            raise ValueError(
                f"Universe and membership arrays must have same length. "
                f"Got universe={len(self.universe)}, mu={len(self.mu)}"
            )
        
        # Check universe has at least one element
        if len(self.universe) == 0:
            raise ValueError("Universe cannot be empty")
        
        # Check membership values are in [0, 1]
        if not np.all((self.mu >= 0) & (self.mu <= 1)):
            raise ValueError(
                f"All membership values must be in [0, 1]. "
                f"Got min={self.mu.min():.3f}, max={self.mu.max():.3f}"
            )
        
        # Check universe is sorted (for proper interpolation/plotting)
        if len(self.universe) > 1 and not np.all(np.diff(self.universe) >= 0):
            raise ValueError("Universe must be sorted in ascending order")
    
    @classmethod
    def from_membership_function(
        cls,
        name: str,
        universe: np.ndarray,
        func: Callable,
        **kwargs
    ) -> 'FuzzySet':
        """
        Create a FuzzySet from a membership function.
        
        Parameters
        ----------
        name : str
            Name for the fuzzy set
        universe : np.ndarray
            Universe of discourse
        func : Callable
            Membership function that takes universe as first argument
            and returns membership values
        **kwargs
            Additional arguments to pass to the membership function
        
        Returns
        -------
        FuzzySet
            A new fuzzy set
        
        Examples
        --------
        >>> from fuzzy_toolbox.membership import triangular
        >>> universe = np.linspace(0, 10, 100)
        >>> fs = FuzzySet.from_membership_function(
        ...     "medium", universe, triangular, a=2, b=5, c=8
        ... )
        """
        universe = np.asarray(universe, dtype=float)
        mu = func(universe, **kwargs)
        return cls(name, universe, mu)
    
    @classmethod
    def crisp_point(
        cls,
        name: str,
        universe: np.ndarray,
        value: float
    ) -> 'FuzzySet':
        """
        Create a singleton (crisp) fuzzy set at a specific value.
        
        Parameters
        ----------
        name : str
            Name for the fuzzy set
        universe : np.ndarray
            Universe of discourse
        value : float
            The point where membership is 1.0
        
        Returns
        -------
        FuzzySet
            A singleton fuzzy set
        
        Examples
        --------
        >>> universe = np.linspace(0, 10, 100)
        >>> fs = FuzzySet.crisp_point("exact_5", universe, 5.0)
        """
        from .membership import singleton
        return cls.from_membership_function(name, universe, singleton, location=value)
    
    def copy(self) -> 'FuzzySet':
        """
        Create a deep copy of this fuzzy set.
        
        Returns
        -------
        FuzzySet
            A new fuzzy set with copied data
        
        Examples
        --------
        >>> fs_copy = fs.copy()
        >>> fs_copy.name = "new_name"  # Doesn't affect original
        """
        return FuzzySet(
            name=self.name,
            universe=self.universe.copy(),
            mu=self.mu.copy()
        )
    
    def clone(self, new_name: Optional[str] = None) -> 'FuzzySet':
        """
        Clone this fuzzy set, optionally with a new name.
        
        Parameters
        ----------
        new_name : str, optional
            New name for the cloned set. If None, uses original name.
        
        Returns
        -------
        FuzzySet
            A cloned fuzzy set
        
        Examples
        --------
        >>> fs_clone = fs.clone("medium_copy")
        """
        name = new_name if new_name is not None else self.name
        return FuzzySet(
            name=name,
            universe=self.universe.copy(),
            mu=self.mu.copy()
        )
    
    def __and__(self, other: 'FuzzySet') -> 'FuzzySet':
        """
        Fuzzy intersection using minimum (AND operation).
        
        Parameters
        ----------
        other : FuzzySet
            Another fuzzy set with compatible universe
        
        Returns
        -------
        FuzzySet
            Intersection of the two sets
        
        Examples
        --------
        >>> fs_intersection = fs1 & fs2
        
        Raises
        ------
        ValueError
            If universes are not compatible
        """
        self._check_compatible_universe(other)
        return FuzzySet(
            name=f"({self.name} AND {other.name})",
            universe=self.universe.copy(),
            mu=np.minimum(self.mu, other.mu)
        )
    
    def __or__(self, other: 'FuzzySet') -> 'FuzzySet':
        """
        Fuzzy union using maximum (OR operation).
        
        Parameters
        ----------
        other : FuzzySet
            Another fuzzy set with compatible universe
        
        Returns
        -------
        FuzzySet
            Union of the two sets
        
        Examples
        --------
        >>> fs_union = fs1 | fs2
        
        Raises
        ------
        ValueError
            If universes are not compatible
        """
        self._check_compatible_universe(other)
        return FuzzySet(
            name=f"({self.name} OR {other.name})",
            universe=self.universe.copy(),
            mu=np.maximum(self.mu, other.mu)
        )
    
    def __mul__(self, scalar: Union[int, float]) -> 'FuzzySet':
        """
        Scalar multiplication of membership values.
        
        Parameters
        ----------
        scalar : float
            Scalar value to multiply membership by
        
        Returns
        -------
        FuzzySet
            New fuzzy set with scaled membership values (clipped to [0, 1])
        
        Examples
        --------
        >>> fs_scaled = fs * 0.5
        
        Raises
        ------
        TypeError
            If scalar is not a number
        """
        if not isinstance(scalar, (int, float, np.number)):
            raise TypeError(f"Can only multiply by scalar, got {type(scalar)}")
        
        return FuzzySet(
            name=f"{self.name}*{scalar}",
            universe=self.universe.copy(),
            mu=np.clip(self.mu * scalar, 0.0, 1.0)
        )
    
    def __rmul__(self, scalar: Union[int, float]) -> 'FuzzySet':
        """Right multiplication (scalar * FuzzySet)."""
        return self.__mul__(scalar)
    
    def __invert__(self) -> 'FuzzySet':
        """
        Fuzzy complement (NOT operation).
        
        Returns
        -------
        FuzzySet
            Complement of this fuzzy set (1 - mu)
        
        Examples
        --------
        >>> fs_not = ~fs
        """
        return FuzzySet(
            name=f"NOT({self.name})",
            universe=self.universe.copy(),
            mu=1.0 - self.mu
        )
    
    def power(self, exponent: float) -> 'FuzzySet':
        """
        Raise membership values to a power (concentration/dilation).
        
        Parameters
        ----------
        exponent : float
            Power to raise membership values to.
            - exponent > 1: concentration (sharpening)
            - exponent < 1: dilation (widening)
        
        Returns
        -------
        FuzzySet
            New fuzzy set with powered membership values
        
        Examples
        --------
        >>> fs_concentrated = fs.power(2)    # Sharper
        >>> fs_dilated = fs.power(0.5)       # Wider
        
        Raises
        ------
        ValueError
            If exponent is negative
        """
        if exponent < 0:
            raise ValueError(f"Exponent must be non-negative, got {exponent}")
        
        return FuzzySet(
            name=f"{self.name}^{exponent}",
            universe=self.universe.copy(),
            mu=np.power(self.mu, exponent)
        )
    
    def concentrate(self) -> 'FuzzySet':
        """
        Concentration operation (power of 2).
        
        Makes the fuzzy set "more certain" by reducing intermediate values.
        
        Returns
        -------
        FuzzySet
            Concentrated fuzzy set
        """
        return self.power(2)
    
    def dilate(self) -> 'FuzzySet':
        """
        Dilation operation (square root).
        
        Makes the fuzzy set "less certain" by increasing intermediate values.
        
        Returns
        -------
        FuzzySet
            Dilated fuzzy set
        """
        return self.power(0.5)
    
    def _check_compatible_universe(self, other: 'FuzzySet'):
        """
        Check if another fuzzy set has a compatible universe.
        
        Parameters
        ----------
        other : FuzzySet
            Another fuzzy set to check
        
        Raises
        ------
        ValueError
            If universes are not compatible
        """
        if len(self.universe) != len(other.universe):
            raise ValueError(
                f"Incompatible universe sizes: {len(self.universe)} vs {len(other.universe)}"
            )
        
        if not np.allclose(self.universe, other.universe):
            raise ValueError("Universes must have the same values")
    
    def support(self) -> np.ndarray:
        """
        Get the support of the fuzzy set (where mu > 0).
        
        Returns
        -------
        np.ndarray
            Elements of universe where membership is greater than 0
        
        Examples
        --------
        >>> support_values = fs.support()
        """
        return self.universe[self.mu > 0]
    
    def core(self) -> np.ndarray:
        """
        Get the core of the fuzzy set (where mu == 1).
        
        Returns
        -------
        np.ndarray
            Elements of universe where membership equals 1
        
        Examples
        --------
        >>> core_values = fs.core()
        """
        return self.universe[np.isclose(self.mu, 1.0)]
    
    def alpha_cut(self, alpha: float) -> np.ndarray:
        """
        Get the alpha-cut of the fuzzy set.
        
        Parameters
        ----------
        alpha : float
            Threshold value in [0, 1]
        
        Returns
        -------
        np.ndarray
            Elements where membership >= alpha
        
        Examples
        --------
        >>> elements = fs.alpha_cut(0.5)  # Get elements with mu >= 0.5
        
        Raises
        ------
        ValueError
            If alpha not in [0, 1]
        """
        if not 0 <= alpha <= 1:
            raise ValueError(f"Alpha must be in [0, 1], got {alpha}")
        
        return self.universe[self.mu >= alpha]
    
    def height(self) -> float:
        """
        Get the height of the fuzzy set (maximum membership value).
        
        Returns
        -------
        float
            Maximum membership value
        
        Examples
        --------
        >>> h = fs.height()
        """
        return float(np.max(self.mu))
    
    def is_normal(self) -> bool:
        """
        Check if the fuzzy set is normal (has at least one element with mu = 1).
        
        Returns
        -------
        bool
            True if the set is normal
        
        Examples
        --------
        >>> if fs.is_normal():
        ...     print("Normal fuzzy set")
        """
        return bool(np.any(np.isclose(self.mu, 1.0)))
    
    def normalize(self) -> 'FuzzySet':
        """
        Normalize the fuzzy set (scale so max membership is 1).
        
        Returns
        -------
        FuzzySet
            Normalized fuzzy set
        
        Examples
        --------
        >>> fs_normalized = fs.normalize()
        """
        max_mu = np.max(self.mu)
        if max_mu == 0:
            # Empty set, return as-is
            return self.copy()
        
        return FuzzySet(
            name=f"{self.name}_normalized",
            universe=self.universe.copy(),
            mu=self.mu / max_mu
        )
    
    def centroid(self) -> float:
        """
        Calculate the centroid (center of gravity) of the fuzzy set.
        
        Uses trapezoidal integration for the defuzzification.
        
        Returns
        -------
        float
            Centroid value
        
        Raises
        ------
        ValueError
            If the fuzzy set is empty (all mu = 0)
        
        Examples
        --------
        >>> crisp_value = fs.centroid()
        """
        numerator = np.trapezoid(self.universe * self.mu, self.universe)
        denominator = np.trapezoid(self.mu, self.universe)
        
        if denominator == 0:
            raise ValueError("Cannot compute centroid of empty fuzzy set")
        
        return numerator / denominator
    
    def plot(
        self,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        **kwargs
    ) -> Tuple[Figure, plt.Axes]:
        """
        Plot the fuzzy set membership function.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure and axes.
        show : bool, default=True
            Whether to call plt.show()
        **kwargs
            Additional arguments passed to ax.plot()
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object
        ax : matplotlib.axes.Axes
            The axes object
        
        Examples
        --------
        >>> fig, ax = fs.plot()
        >>> fig, ax = fs.plot(color='red', linewidth=2)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            fig = ax.get_figure()
        
        # Default plot settings
        plot_kwargs = {
            'linewidth': 2,
            'label': self.name
        }
        plot_kwargs.update(kwargs)
        
        # Plot membership function
        ax.plot(self.universe, self.mu, **plot_kwargs)
        ax.fill_between(self.universe, 0, self.mu, alpha=0.3)
        
        # Formatting
        ax.set_xlabel('Universe', fontsize=12)
        ax.set_ylabel('Membership μ(x)', fontsize=12)
        ax.set_title(f'Fuzzy Set: {self.name}', fontsize=14, fontweight='bold')
        ax.set_ylim([-0.05, 1.05])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return fig, ax
    
    def get_plot_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the plot data (universe and membership arrays).
        
        Returns
        -------
        universe : np.ndarray
            Universe of discourse
        mu : np.ndarray
            Membership values
        
        Examples
        --------
        >>> x, y = fs.get_plot_data()
        >>> plt.plot(x, y)
        """
        return self.universe.copy(), self.mu.copy()
    
    def __repr__(self) -> str:
        """String representation of the FuzzySet."""
        return (
            f"FuzzySet(name='{self.name}', "
            f"universe=[{self.universe[0]:.2f}..{self.universe[-1]:.2f}], "
            f"points={len(self.universe)}, "
            f"height={self.height():.3f})"
        )
    
    def __str__(self) -> str:
        """Human-readable string representation."""
        normal_str = "normal" if self.is_normal() else f"height={self.height():.3f}"
        return f"FuzzySet '{self.name}' over [{self.universe[0]:.2f}, {self.universe[-1]:.2f}] ({normal_str})"
    
    def __eq__(self, other: Any) -> bool:
        """
        Check equality of two fuzzy sets.
        
        Parameters
        ----------
        other : Any
            Object to compare with
        
        Returns
        -------
        bool
            True if fuzzy sets are equal
        """
        if not isinstance(other, FuzzySet):
            return False
        
        return (
            self.name == other.name and
            np.array_equal(self.universe, other.universe) and
            np.array_equal(self.mu, other.mu)
        )
