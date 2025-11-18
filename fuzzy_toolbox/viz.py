"""
Visualization Module

This module provides plotting helpers for fuzzy logic visualizations,
including membership functions and 2D fuzzy relations.

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from typing import List, Optional, Union, Tuple
from .fuzzyset import FuzzySet


def plot_mfs(
    universe: Union[np.ndarray, List],
    list_of_mus: List[Union[np.ndarray, FuzzySet]],
    labels: Optional[List[str]] = None,
    title: str = "Membership Functions",
    xlabel: str = "Universe",
    ylabel: str = "Membership Degree",
    colors: Optional[List[str]] = None,
    linestyles: Optional[List[str]] = None,
    linewidth: float = 2.0,
    grid: bool = True,
    legend: bool = True,
    figsize: Tuple[float, float] = (10, 6),
    ax: Optional[Axes] = None
) -> Figure:
    """
    Plot multiple membership functions on the same graph.
    
    This function creates a visualization of multiple fuzzy membership functions,
    useful for displaying linguistic variables and their terms.
    
    Parameters
    ----------
    universe : array-like
        Universe of discourse (x-axis values). Can be a numpy array or list.
    list_of_mus : list
        List of membership functions. Each element can be:
        - numpy array of membership values
        - FuzzySet object
    labels : list of str, optional
        Labels for each membership function (for legend).
        If None, generates labels as "MF 1", "MF 2", etc.
    title : str, optional
        Plot title (default: "Membership Functions")
    xlabel : str, optional
        X-axis label (default: "Universe")
    ylabel : str, optional
        Y-axis label (default: "Membership Degree")
    colors : list of str, optional
        Colors for each line. If None, uses default color cycle.
    linestyles : list of str, optional
        Line styles for each line. If None, uses solid lines.
    linewidth : float, optional
        Line width (default: 2.0)
    grid : bool, optional
        Whether to show grid (default: True)
    legend : bool, optional
        Whether to show legend (default: True)
    figsize : tuple of float, optional
        Figure size (width, height) in inches (default: (10, 6))
    ax : matplotlib.axes.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the plot
    
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet, triangular
    >>> universe = np.linspace(0, 100, 101)
    >>> low = FuzzySet.from_membership_function('low', universe, triangular, 
    ...                                          a=0, b=20, c=40)
    >>> medium = FuzzySet.from_membership_function('medium', universe, triangular,
    ...                                             a=30, b=50, c=70)
    >>> high = FuzzySet.from_membership_function('high', universe, triangular,
    ...                                           a=60, b=80, c=100)
    >>> fig = plot_mfs(universe, [low, medium, high], 
    ...                labels=['Low', 'Medium', 'High'],
    ...                title='Temperature Membership Functions')
    
    >>> # Plot with custom colors
    >>> fig = plot_mfs(universe, [low.mu, medium.mu, high.mu],
    ...                labels=['Low', 'Medium', 'High'],
    ...                colors=['blue', 'orange', 'red'])
    """
    # Convert universe to numpy array
    u = np.asarray(universe)
    
    # Validate inputs
    if len(list_of_mus) == 0:
        raise ValueError("list_of_mus cannot be empty")
    
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Generate labels if not provided
    if labels is None:
        labels = [f"MF {i+1}" for i in range(len(list_of_mus))]
    elif len(labels) != len(list_of_mus):
        raise ValueError(
            f"Number of labels ({len(labels)}) must match number of "
            f"membership functions ({len(list_of_mus)})"
        )
    
    # Set default colors if not provided
    if colors is None:
        colors = [None] * len(list_of_mus)  # Use default color cycle
    elif len(colors) != len(list_of_mus):
        raise ValueError(
            f"Number of colors ({len(colors)}) must match number of "
            f"membership functions ({len(list_of_mus)})"
        )
    
    # Set default linestyles if not provided
    if linestyles is None:
        linestyles = ['-'] * len(list_of_mus)
    elif len(linestyles) != len(list_of_mus):
        raise ValueError(
            f"Number of linestyles ({len(linestyles)}) must match number of "
            f"membership functions ({len(list_of_mus)})"
        )
    
    # Plot each membership function
    for i, (mu, label, color, linestyle) in enumerate(
        zip(list_of_mus, labels, colors, linestyles)
    ):
        # Extract membership values
        if isinstance(mu, FuzzySet):
            # Verify universe matches
            if not np.array_equal(u, mu.universe):
                raise ValueError(
                    f"FuzzySet {i} has incompatible universe. "
                    f"Expected shape {u.shape}, got {mu.universe.shape}"
                )
            membership_values = mu.mu
        else:
            membership_values = np.asarray(mu)
            if len(membership_values) != len(u):
                raise ValueError(
                    f"Membership function {i} length ({len(membership_values)}) "
                    f"does not match universe length ({len(u)})"
                )
        
        # Plot the line
        if color is None:
            ax.plot(u, membership_values, label=label, 
                   linestyle=linestyle, linewidth=linewidth)
        else:
            ax.plot(u, membership_values, label=label, color=color,
                   linestyle=linestyle, linewidth=linewidth)
    
    # Formatting
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)  # Membership degrees range [0, 1]
    ax.set_xlim(u[0], u[-1])
    
    if grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    
    if legend and labels:
        ax.legend(loc='best', framealpha=0.9)
    
    plt.tight_layout()
    
    return fig


def plot_relation(
    matrix: np.ndarray,
    xlabels: Optional[Union[List[str], np.ndarray]] = None,
    ylabels: Optional[Union[List[str], np.ndarray]] = None,
    title: str = "Fuzzy Relation",
    xlabel: str = "X",
    ylabel: str = "Y",
    cmap: str = 'viridis',
    colorbar: bool = True,
    annotate: bool = True,
    annotation_format: str = '.2f',
    figsize: Tuple[float, float] = (10, 8),
    vmin: float = 0.0,
    vmax: float = 1.0,
    ax: Optional[Axes] = None
) -> Figure:
    """
    Plot a 2D fuzzy relation as a heatmap.
    
    This function creates a visualization of a fuzzy relation matrix,
    useful for displaying Cartesian products, compositions, and other
    2D fuzzy relations.
    
    Parameters
    ----------
    matrix : np.ndarray
        2D array representing the fuzzy relation. Values should be in [0, 1].
    xlabels : list or array, optional
        Labels for x-axis (columns). If None, uses indices.
    ylabels : list or array, optional
        Labels for y-axis (rows). If None, uses indices.
    title : str, optional
        Plot title (default: "Fuzzy Relation")
    xlabel : str, optional
        X-axis label (default: "X")
    ylabel : str, optional
        Y-axis label (default: "Y")
    cmap : str, optional
        Colormap name (default: 'viridis')
        Popular options: 'viridis', 'plasma', 'inferno', 'magma', 
                        'hot', 'cool', 'gray', 'RdYlGn'
    colorbar : bool, optional
        Whether to show colorbar (default: True)
    annotate : bool, optional
        Whether to annotate cells with values (default: True)
    annotation_format : str, optional
        Format string for annotations (default: '.2f')
    figsize : tuple of float, optional
        Figure size (width, height) in inches (default: (10, 8))
    vmin : float, optional
        Minimum value for color scale (default: 0.0)
    vmax : float, optional
        Maximum value for color scale (default: 1.0)
    ax : matplotlib.axes.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the plot
    
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import cartesian_product
    >>> A = np.array([0.2, 0.5, 0.8, 1.0])
    >>> B = np.array([0.3, 0.6, 0.9])
    >>> R = cartesian_product(A, B, t_norm='min')
    >>> fig = plot_relation(R, 
    ...                     xlabels=['a1', 'a2', 'a3', 'a4'],
    ...                     ylabels=['b1', 'b2', 'b3'],
    ...                     title='Cartesian Product A × B')
    
    >>> # Plot composition result
    >>> from fuzzy_toolbox import compose_relations
    >>> R = np.array([[0.8, 0.3], [0.5, 0.9]])
    >>> S = np.array([[0.6, 0.4, 0.7], [0.2, 0.8, 0.5]])
    >>> T = compose_relations(R, S)
    >>> fig = plot_relation(T, title='Composition R ∘ S')
    """
    # Validate matrix
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError(
            f"Matrix must be 2D. Got {matrix.ndim}D array with shape {matrix.shape}"
        )
    
    rows, cols = matrix.shape
    
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Generate labels if not provided
    if xlabels is None:
        xlabels = [str(i) for i in range(cols)]
    else:
        xlabels = [str(x) for x in xlabels]
        if len(xlabels) != cols:
            raise ValueError(
                f"Number of xlabels ({len(xlabels)}) must match matrix columns ({cols})"
            )
    
    if ylabels is None:
        ylabels = [str(i) for i in range(rows)]
    else:
        ylabels = [str(y) for y in ylabels]
        if len(ylabels) != rows:
            raise ValueError(
                f"Number of ylabels ({len(ylabels)}) must match matrix rows ({rows})"
            )
    
    # Create heatmap
    im = ax.imshow(matrix, cmap=cmap, aspect='auto', 
                   vmin=vmin, vmax=vmax, interpolation='nearest')
    
    # Add colorbar
    if colorbar:
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Membership Degree', rotation=270, labelpad=20)
    
    # Set ticks and labels
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    ax.set_xticklabels(xlabels)
    ax.set_yticklabels(ylabels)
    
    # Rotate x-axis labels if needed
    if cols > 10:
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Annotate cells with values
    if annotate:
        # Determine text color based on background
        threshold = (vmax - vmin) / 2 + vmin
        for i in range(rows):
            for j in range(cols):
                value = matrix[i, j]
                text_color = 'white' if value < threshold else 'black'
                text = ax.text(j, i, format(value, annotation_format),
                             ha='center', va='center', color=text_color,
                             fontsize=9)
    
    # Labels and title
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    return fig


def plot_fuzzy_set(
    fuzzy_set: FuzzySet,
    title: Optional[str] = None,
    xlabel: str = "Universe",
    ylabel: str = "Membership Degree",
    color: str = 'blue',
    fill: bool = True,
    fill_alpha: float = 0.3,
    grid: bool = True,
    figsize: Tuple[float, float] = (10, 6),
    ax: Optional[Axes] = None
) -> Figure:
    """
    Plot a single fuzzy set with optional fill.
    
    Parameters
    ----------
    fuzzy_set : FuzzySet
        Fuzzy set to plot
    title : str, optional
        Plot title. If None, uses fuzzy set name.
    xlabel : str, optional
        X-axis label (default: "Universe")
    ylabel : str, optional
        Y-axis label (default: "Membership Degree")
    color : str, optional
        Line and fill color (default: 'blue')
    fill : bool, optional
        Whether to fill area under curve (default: True)
    fill_alpha : float, optional
        Transparency of fill (default: 0.3)
    grid : bool, optional
        Whether to show grid (default: True)
    figsize : tuple of float, optional
        Figure size (default: (10, 6))
    ax : matplotlib.axes.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the plot
    
    Examples
    --------
    >>> from fuzzy_toolbox import FuzzySet, triangular
    >>> import numpy as np
    >>> universe = np.linspace(0, 100, 101)
    >>> medium = FuzzySet.from_membership_function('medium', universe, 
    ...                                            triangular, a=30, b=50, c=70)
    >>> fig = plot_fuzzy_set(medium, color='green')
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Plot the fuzzy set
    ax.plot(fuzzy_set.universe, fuzzy_set.mu, color=color, linewidth=2)
    
    # Fill area under curve
    if fill:
        ax.fill_between(fuzzy_set.universe, 0, fuzzy_set.mu, 
                        color=color, alpha=fill_alpha)
    
    # Formatting
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    
    if title is None:
        title = f"Fuzzy Set: {fuzzy_set.name}"
    ax.set_title(title, fontsize=13, fontweight='bold')
    
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(fuzzy_set.universe[0], fuzzy_set.universe[-1])
    
    if grid:
        ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    return fig


def plot_inference_result(
    output_universe: np.ndarray,
    aggregated_mu: np.ndarray,
    crisp_value: float,
    title: str = "Inference Result",
    xlabel: str = "Output Variable",
    ylabel: str = "Membership Degree",
    color: str = 'orange',
    defuzz_color: str = 'red',
    figsize: Tuple[float, float] = (10, 6),
    ax: Optional[Axes] = None
) -> Figure:
    """
    Plot fuzzy inference result with defuzzified crisp value.
    
    Visualizes the aggregated output membership function and marks
    the defuzzified crisp value.
    
    Parameters
    ----------
    output_universe : np.ndarray
        Universe of discourse for output variable
    aggregated_mu : np.ndarray
        Aggregated membership function
    crisp_value : float
        Defuzzified crisp output value
    title : str, optional
        Plot title (default: "Inference Result")
    xlabel : str, optional
        X-axis label (default: "Output Variable")
    ylabel : str, optional
        Y-axis label (default: "Membership Degree")
    color : str, optional
        Color for aggregated membership function (default: 'orange')
    defuzz_color : str, optional
        Color for defuzzified value marker (default: 'red')
    figsize : tuple of float, optional
        Figure size (default: (10, 6))
    ax : matplotlib.axes.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the plot
    
    Examples
    --------
    >>> import numpy as np
    >>> from fuzzy_toolbox import MamdaniInference, defuzz
    >>> # ... set up inference system ...
    >>> aggregated = inference.aggregate(evaluated_rules)
    >>> crisp = defuzz(output_universe, aggregated['fan_speed'])
    >>> fig = plot_inference_result(output_universe, aggregated['fan_speed'],
    ...                             crisp, title='Fan Speed Output')
    """
    # Create figure and axes if not provided
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Plot aggregated membership function
    ax.plot(output_universe, aggregated_mu, color=color, linewidth=2,
           label='Aggregated Output')
    ax.fill_between(output_universe, 0, aggregated_mu, color=color, alpha=0.3)
    
    # Mark defuzzified value
    ax.axvline(crisp_value, color=defuzz_color, linestyle='--', linewidth=2,
              label=f'Defuzzified: {crisp_value:.2f}')
    
    # Formatting
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(output_universe[0], output_universe[-1])
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', framealpha=0.9)
    
    plt.tight_layout()
    
    return fig


__all__ = [
    'plot_mfs',
    'plot_relation',
    'plot_fuzzy_set',
    'plot_inference_result',
]
