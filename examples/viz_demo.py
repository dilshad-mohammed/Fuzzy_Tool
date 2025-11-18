"""
Visualization Module Demonstration

This script demonstrates the visualization functions in fuzzy_toolbox.viz,
showing how to create plots for membership functions, fuzzy relations,
and inference results.

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox import (
    FuzzySet, triangular, trapezoidal, gaussian,
    plot_mfs, plot_relation, plot_fuzzy_set, plot_inference_result
)
from fuzzy_toolbox.composition import cartesian_product, compose_relations


def print_section(title):
    """Print a section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def example1_plot_membership_functions():
    """Example 1: Plotting multiple membership functions."""
    print_section("Example 1: Membership Functions Visualization")
    
    # Create universe
    universe = np.linspace(0, 100, 201)
    
    # Create membership functions for temperature
    cold = FuzzySet.from_membership_function(
        'cold', universe, trapezoidal, a=0, b=0, c=20, d=40
    )
    cool = FuzzySet.from_membership_function(
        'cool', universe, triangular, a=20, b=40, c=60
    )
    warm = FuzzySet.from_membership_function(
        'warm', universe, triangular, a=40, b=60, c=80
    )
    hot = FuzzySet.from_membership_function(
        'hot', universe, trapezoidal, a=60, b=80, c=100, d=100
    )
    
    print("\nCreated temperature membership functions:")
    print("  - Cold:  Trapezoidal (0, 0, 20, 40)")
    print("  - Cool:  Triangular (20, 40, 60)")
    print("  - Warm:  Triangular (40, 60, 80)")
    print("  - Hot:   Trapezoidal (60, 80, 100, 100)")
    
    # Plot all membership functions
    fig = plot_mfs(
        universe,
        [cold, cool, warm, hot],
        labels=['Cold', 'Cool', 'Warm', 'Hot'],
        title='Temperature Membership Functions',
        xlabel='Temperature (°C)',
        ylabel='Membership Degree',
        colors=['blue', 'cyan', 'orange', 'red'],
        figsize=(12, 6)
    )
    
    print("\nFigure created: Temperature membership functions")
    print("  -> Saved to: example1_membership_functions.png")
    fig.savefig('example1_membership_functions.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example2_plot_single_fuzzy_set():
    """Example 2: Plotting a single fuzzy set with fill."""
    print_section("Example 2: Single Fuzzy Set with Fill")
    
    universe = np.linspace(0, 100, 201)
    medium_temp = FuzzySet.from_membership_function(
        'medium', universe, gaussian, mean=50, sigma=15
    )
    
    print("\nCreated Gaussian fuzzy set:")
    print("  Name: medium")
    print("  Parameters: mean=50, sigma=15")
    
    fig = plot_fuzzy_set(
        medium_temp,
        title='Medium Temperature (Gaussian)',
        xlabel='Temperature (°C)',
        color='green',
        fill=True,
        fill_alpha=0.3,
        figsize=(10, 6)
    )
    
    print("\nFigure created: Single fuzzy set with fill")
    print("  -> Saved to: example2_single_fuzzyset.png")
    fig.savefig('example2_single_fuzzyset.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example3_plot_fuzzy_relation():
    """Example 3: Plotting a 2D fuzzy relation."""
    print_section("Example 3: Fuzzy Relation Visualization")
    
    # Create a sample fuzzy relation
    relation = np.array([
        [0.9, 0.7, 0.4, 0.2],
        [0.7, 0.9, 0.6, 0.3],
        [0.4, 0.6, 0.9, 0.5],
        [0.2, 0.3, 0.5, 0.9]
    ])
    
    xlabels = ['x1', 'x2', 'x3', 'x4']
    ylabels = ['y1', 'y2', 'y3', 'y4']
    
    print("\nCreated 4x4 fuzzy relation matrix")
    print("  X labels:", xlabels)
    print("  Y labels:", ylabels)
    
    fig = plot_relation(
        relation,
        xlabels=xlabels,
        ylabels=ylabels,
        title='Fuzzy Similarity Relation',
        xlabel='Variable X',
        ylabel='Variable Y',
        cmap='RdYlGn',
        figsize=(10, 8)
    )
    
    print("\nFigure created: Fuzzy relation heatmap")
    print("  -> Saved to: example3_fuzzy_relation.png")
    fig.savefig('example3_fuzzy_relation.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example4_cartesian_product():
    """Example 4: Visualizing Cartesian product."""
    print_section("Example 4: Cartesian Product Visualization")
    
    # Define two fuzzy sets
    A = np.array([0.2, 0.5, 0.8, 1.0, 0.8, 0.5])
    B = np.array([0.3, 0.6, 0.9, 0.6, 0.3])
    
    print("\nFuzzy set A (6 elements):", A)
    print("Fuzzy set B (5 elements):", B)
    
    # Compute Cartesian product with min operator
    R_min = cartesian_product(A, B, operator='min')
    
    print(f"\nCartesian product A × B (min operator)")
    print(f"  Result shape: {R_min.shape}")
    
    fig = plot_relation(
        R_min,
        xlabels=[f'b{i+1}' for i in range(len(B))],
        ylabels=[f'a{i+1}' for i in range(len(A))],
        title='Cartesian Product: A × B (min operator)',
        xlabel='Set B',
        ylabel='Set A',
        cmap='viridis',
        figsize=(10, 8)
    )
    
    print("\nFigure created: Cartesian product visualization")
    print("  -> Saved to: example4_cartesian_product.png")
    fig.savefig('example4_cartesian_product.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example5_relation_composition():
    """Example 5: Visualizing relation composition."""
    print_section("Example 5: Relation Composition Visualization")
    
    # Create two fuzzy relations
    R = np.array([
        [0.8, 0.3, 0.1],
        [0.5, 0.9, 0.4],
        [0.2, 0.6, 0.7]
    ])
    
    S = np.array([
        [0.6, 0.2, 0.9, 0.3],
        [0.4, 0.8, 0.5, 0.7],
        [0.7, 0.3, 0.4, 0.6]
    ])
    
    print("\nRelation R (3×3):")
    print(R)
    print("\nRelation S (3×4):")
    print(S)
    
    # Compose relations: R ∘ S
    T = compose_relations(R, S, composition='max-min')
    
    print(f"\nComposition R ∘ S (max-min)")
    print(f"  Result shape: {T.shape}")
    print(T)
    
    # Create subplot with all three relations
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    plot_relation(R, 
                 xlabels=['y1', 'y2', 'y3'],
                 ylabels=['x1', 'x2', 'x3'],
                 title='Relation R (X → Y)',
                 ax=axes[0])
    
    plot_relation(S,
                 xlabels=['z1', 'z2', 'z3', 'z4'],
                 ylabels=['y1', 'y2', 'y3'],
                 title='Relation S (Y → Z)',
                 ax=axes[1])
    
    plot_relation(T,
                 xlabels=['z1', 'z2', 'z3', 'z4'],
                 ylabels=['x1', 'x2', 'x3'],
                 title='Composition R ∘ S (X → Z)',
                 cmap='plasma',
                 ax=axes[2])
    
    plt.tight_layout()
    
    print("\nFigure created: Relation composition visualization")
    print("  -> Saved to: example5_composition.png")
    fig.savefig('example5_composition.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example6_inference_result():
    """Example 6: Visualizing inference result."""
    print_section("Example 6: Inference Result Visualization")
    
    # Simulate aggregated output from fuzzy inference
    output_universe = np.linspace(0, 100, 201)
    
    # Create aggregated membership function (combination of multiple rules)
    aggregated = np.zeros(201)
    
    # Rule 1: Low output (activated at 0.3)
    low_mu = np.concatenate([
        np.linspace(0, 1, 40),
        np.linspace(1, 0, 40),
        np.zeros(121)
    ])
    aggregated = np.maximum(aggregated, 0.3 * low_mu)
    
    # Rule 2: Medium output (activated at 0.7)
    medium_mu = np.concatenate([
        np.zeros(60),
        np.linspace(0, 1, 40),
        np.linspace(1, 0, 40),
        np.zeros(61)
    ])
    aggregated = np.maximum(aggregated, 0.7 * medium_mu)
    
    # Rule 3: High output (activated at 0.2)
    high_mu = np.concatenate([
        np.zeros(121),
        np.linspace(0, 1, 40),
        np.linspace(1, 0, 40)
    ])
    aggregated = np.maximum(aggregated, 0.2 * high_mu)
    
    # Compute defuzzified value (centroid)
    crisp_output = np.sum(output_universe * aggregated) / np.sum(aggregated)
    
    print(f"\nSimulated fuzzy inference:")
    print(f"  Rule activations: Low=0.3, Medium=0.7, High=0.2")
    print(f"  Defuzzified output: {crisp_output:.2f}")
    
    fig = plot_inference_result(
        output_universe,
        aggregated,
        crisp_output,
        title='Fuzzy Inference System Output',
        xlabel='Control Output (%)',
        ylabel='Membership Degree',
        color='orange',
        defuzz_color='red',
        figsize=(12, 6)
    )
    
    print("\nFigure created: Inference result with defuzzification")
    print("  -> Saved to: example6_inference_result.png")
    fig.savefig('example6_inference_result.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def example7_custom_styling():
    """Example 7: Custom styling options."""
    print_section("Example 7: Custom Styling Options")
    
    universe = np.linspace(0, 10, 101)
    
    # Create membership functions
    low = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=2, c=4)
    medium = FuzzySet.from_membership_function('medium', universe, triangular, a=3, b=5, c=7)
    high = FuzzySet.from_membership_function('high', universe, triangular, a=6, b=8, c=10)
    
    print("\nDemonstrating custom styling:")
    print("  - Custom colors")
    print("  - Different line styles")
    print("  - Custom figure size")
    print("  - Custom line width")
    
    fig = plot_mfs(
        universe,
        [low, medium, high],
        labels=['Low', 'Medium', 'High'],
        title='Custom Styled Membership Functions',
        xlabel='Input Variable',
        ylabel='μ(x)',
        colors=['#1f77b4', '#ff7f0e', '#2ca02c'],  # Hex colors
        linestyles=['-', '--', '-.'],  # Different line styles
        linewidth=2.5,
        figsize=(14, 7),
        grid=True
    )
    
    print("\nFigure created: Custom styled membership functions")
    print("  -> Saved to: example7_custom_styling.png")
    fig.savefig('example7_custom_styling.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("  VISUALIZATION MODULE DEMONSTRATION")
    print("  Fuzzy Logic Toolbox")
    print("="*70)
    
    example1_plot_membership_functions()
    example2_plot_single_fuzzy_set()
    example3_plot_fuzzy_relation()
    example4_cartesian_product()
    example5_relation_composition()
    example6_inference_result()
    example7_custom_styling()
    
    print("\n" + "="*70)
    print("  All examples completed successfully!")
    print("  Generated 7 PNG files in the current directory.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
