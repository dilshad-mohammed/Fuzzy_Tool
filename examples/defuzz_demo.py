"""
Defuzzification Methods Demonstration

This script demonstrates various defuzzification methods available in the
fuzzy_toolbox, including standard methods (COG, MOM, etc.) and advanced
methods (center of sum, center of area, lambda-cut, weighted average).

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox import (
    FuzzySet, triangular, trapezoidal,
    defuzz, centroid, centre_of_gravity, bisector,
    mom, som, lom,
    center_of_sum, center_of_area,
    lambda_cut_method, weighted_average_method
)


def print_section(title):
    """Print a section header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def example1_basic_methods():
    """Example 1: Basic defuzzification methods on a single fuzzy set."""
    print_section("Example 1: Basic Defuzzification Methods")
    
    # Create a triangular fuzzy set
    universe = np.linspace(0, 100, 101)
    fs = FuzzySet.from_membership_function(
        'temperature',
        universe,
        triangular,
        a=20, b=50, c=80
    )
    
    print("\nFuzzy Set: Triangular (20, 50, 80)")
    print(f"Universe: [0, 100]")
    
    # Apply all basic methods
    methods = {
        'Centroid (COG)': centroid(fs),
        'Centre of Gravity': centre_of_gravity(fs),
        'Bisector': bisector(fs),
        'Mean of Maximum (MOM)': mom(fs),
        'Smallest of Maximum (SOM)': som(fs),
        'Largest of Maximum (LOM)': lom(fs),
    }
    
    print("\nDefuzzification Results:")
    for method_name, value in methods.items():
        print(f"  {method_name:30s}: {value:6.2f}")


def example2_center_of_sum():
    """Example 2: Center of Sum for aggregated fuzzy outputs."""
    print_section("Example 2: Center of Sum (Mamdani Aggregation)")
    
    universe = np.linspace(0, 100, 101)
    
    # Simulate three fuzzy rules firing
    low = FuzzySet.from_membership_function(
        'low', universe, triangular, a=0, b=20, c=40
    )
    medium = FuzzySet.from_membership_function(
        'medium', universe, triangular, a=30, b=50, c=70
    )
    high = FuzzySet.from_membership_function(
        'high', universe, triangular, a=60, b=80, c=100
    )
    
    # Scale by activation levels (simulating rule firing strengths)
    low_activated = FuzzySet(low.name, low.universe, low.mu * 0.3)
    medium_activated = FuzzySet(medium.name, medium.universe, medium.mu * 0.7)
    high_activated = FuzzySet(high.name, high.universe, high.mu * 0.1)
    
    print("\nThree rules with different activation levels:")
    print("  Low rule    (activation = 0.3)")
    print("  Medium rule (activation = 0.7)")
    print("  High rule   (activation = 0.1)")
    
    # Center of Sum (max aggregation then centroid)
    cos_result = center_of_sum([low_activated, medium_activated, high_activated])
    
    # For comparison, also compute individual centroids
    print("\nIndividual centroids:")
    print(f"  Low:    {centroid(low_activated):6.2f}")
    print(f"  Medium: {centroid(medium_activated):6.2f}")
    print(f"  High:   {centroid(high_activated):6.2f}")
    
    print(f"\nCenter of Sum (COS): {cos_result:6.2f}")
    print("  -> Takes max of all memberships, then computes centroid")


def example3_center_of_area():
    """Example 3: Center of Area defuzzification."""
    print_section("Example 3: Center of Area (Weighted Centroids)")
    
    universe = np.linspace(0, 100, 101)
    
    # Same fuzzy sets as Example 2
    low_activated = FuzzySet.from_membership_function(
        'low', universe, triangular, a=0, b=20, c=40
    )
    medium_activated = FuzzySet.from_membership_function(
        'medium', universe, triangular, a=30, b=50, c=70
    )
    high_activated = FuzzySet.from_membership_function(
        'high', universe, triangular, a=60, b=80, c=100
    )
    
    # Scale by activation
    low_activated.mu *= 0.3
    medium_activated.mu *= 0.7
    high_activated.mu *= 0.1
    
    print("\nSame scenario as Example 2:")
    print("  Low rule    (activation = 0.3)")
    print("  Medium rule (activation = 0.7)")
    print("  High rule   (activation = 0.1)")
    
    # Center of Area (weighted average of individual centroids)
    coa_result = center_of_area([low_activated, medium_activated, high_activated])
    cos_result = center_of_sum([low_activated, medium_activated, high_activated])
    
    print(f"\nCenter of Sum (COS):  {cos_result:6.2f}")
    print(f"Center of Area (COA): {coa_result:6.2f}")
    
    print("\nDifference:")
    print("  COS: Union (max) of sets, then centroid")
    print("  COA: Weighted average of individual centroids by area")


def example4_lambda_cut():
    """Example 4: Lambda-cut defuzzification."""
    print_section("Example 4: Lambda-Cut (Alpha-Cut) Method")
    
    universe = np.linspace(0, 100, 101)
    fs = FuzzySet.from_membership_function(
        'temperature',
        universe,
        triangular,
        a=20, b=50, c=80
    )
    
    print("\nFuzzy Set: Triangular (20, 50, 80)")
    print("\nLambda-cut at different levels:")
    
    lambda_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    for lam in lambda_values:
        try:
            min_val, max_val = lambda_cut_method(
                fs, lambda_value=lam, return_interval=True
            )
            midpoint = lambda_cut_method(fs, lambda_value=lam)
            width = max_val - min_val
            
            print(f"\n  lambda = {lam:.2f}:")
            print(f"    Interval: [{min_val:5.1f}, {max_val:5.1f}]")
            print(f"    Width:    {width:5.1f}")
            print(f"    Midpoint: {midpoint:5.1f}")
        except ValueError as e:
            print(f"\n  lambda = {lam:.2f}: {e}")


def example5_weighted_average():
    """Example 5: Weighted average for Sugeno inference."""
    print_section("Example 5: Weighted Average (Sugeno Method)")
    
    print("\nScenario: Sugeno fuzzy inference system")
    print("Temperature control with 3 rules:")
    print("  Rule 1: IF temp is cold  THEN fan_speed = 20")
    print("  Rule 2: IF temp is warm  THEN fan_speed = 50")
    print("  Rule 3: IF temp is hot   THEN fan_speed = 80")
    
    # Simulate different temperature inputs
    scenarios = [
        ("Cold (15°C)", [20, 50, 80], [0.8, 0.2, 0.0]),
        ("Cool (25°C)", [20, 50, 80], [0.5, 0.5, 0.0]),
        ("Warm (35°C)", [20, 50, 80], [0.0, 0.8, 0.2]),
        ("Hot (45°C)", [20, 50, 80], [0.0, 0.3, 0.7]),
    ]
    
    print("\nWeighted Average Computation:")
    for scenario_name, values, weights in scenarios:
        result = weighted_average_method(values, weights)
        
        # Show calculation
        numerator = sum(v * w for v, w in zip(values, weights))
        denominator = sum(weights)
        
        print(f"\n  {scenario_name}:")
        print(f"    Firing strengths: {weights}")
        print(f"    Rule outputs:     {values}")
        print(f"    Calculation: ({numerator:.1f}) / ({denominator:.1f})")
        print(f"    Fan speed: {result:.1f}%")


def example6_comparison():
    """Example 6: Comparing all methods on the same fuzzy set."""
    print_section("Example 6: Method Comparison")
    
    universe = np.linspace(0, 100, 101)
    
    # Asymmetric trapezoidal
    fs = FuzzySet.from_membership_function(
        'skewed',
        universe,
        trapezoidal,
        a=10, b=30, c=50, d=90
    )
    
    print("\nFuzzy Set: Trapezoidal (10, 30, 50, 90)")
    print("  -> Asymmetric shape, core from 30 to 50")
    
    # Apply all methods
    print("\nDefuzzification Methods:")
    print(f"  {'Method':<30s} {'Result':>10s}")
    print(f"  {'-'*30} {'-'*10}")
    
    methods = [
        ('Centroid', lambda: centroid(fs)),
        ('Bisector', lambda: bisector(fs)),
        ('Mean of Maximum', lambda: mom(fs)),
        ('Smallest of Maximum', lambda: som(fs)),
        ('Largest of Maximum', lambda: lom(fs)),
        ('Lambda-cut (0.5)', lambda: lambda_cut_method(fs, lambda_value=0.5)),
    ]
    
    for method_name, method_func in methods:
        result = method_func()
        print(f"  {method_name:<30s} {result:>10.2f}")
    
    print("\nObservations:")
    print("  - MOM averages core values (30 to 50) -> 40")
    print("  - SOM gives smallest core value -> 30")
    print("  - LOM gives largest core value -> 50")
    print("  - Centroid weighted by entire area -> slightly right of center")
    print("  - Lambda-cut depends on cut level")


def example7_numerical_stability():
    """Example 7: Numerical stability tests."""
    print_section("Example 7: Numerical Stability")
    
    print("\nTest 1: Very small membership values")
    universe = np.linspace(0, 100, 101)
    mu = np.full(101, 1e-10)
    mu[50] = 1e-9  # Slightly higher at center
    
    result = centroid(universe, mu)
    print(f"  Centroid with tiny values: {result:.2f}")
    print(f"  -> Stable computation even with 1e-10 scale")
    
    print("\nTest 2: Large universe values")
    universe = np.linspace(0, 1e6, 1001)
    mu = np.zeros(1001)
    mu[400:600] = 1.0
    
    result = centroid(universe, mu)
    print(f"  Centroid on [0, 1e6]: {result:.0f}")
    print(f"  -> Expected ~500,000: {abs(result - 5e5) < 1e3}")
    
    print("\nTest 3: Weighted average precision")
    values = [1.234567890, 2.345678901, 3.456789012]
    weights = [0.111111111, 0.222222222, 0.666666667]
    
    result = weighted_average_method(values, weights)
    print(f"  High-precision weighted average: {result:.9f}")
    print(f"  -> Maintains numerical precision")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("  DEFUZZIFICATION METHODS DEMONSTRATION")
    print("  Fuzzy Logic Toolbox")
    print("="*70)
    
    example1_basic_methods()
    example2_center_of_sum()
    example3_center_of_area()
    example4_lambda_cut()
    example5_weighted_average()
    example6_comparison()
    example7_numerical_stability()
    
    print("\n" + "="*70)
    print("  All examples completed successfully!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
