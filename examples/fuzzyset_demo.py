"""
Example: FuzzySet Operations Demo

This script demonstrates the FuzzySet class and its operations.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fuzzy_toolbox.fuzzyset import FuzzySet
from fuzzy_toolbox.membership import triangular, trapezoidal, gaussian


def main():
    """Demonstrate FuzzySet operations."""
    
    print("="*70)
    print("FUZZY SET OPERATIONS DEMO")
    print("="*70)
    
    # Create universe of discourse
    universe = np.linspace(0, 100, 500)
    
    # 1. Create fuzzy sets using different methods
    print("\n1. Creating Fuzzy Sets")
    print("-" * 70)
    
    # Method 1: from_membership_function
    low_temp = FuzzySet.from_membership_function(
        "Low Temperature",
        universe,
        trapezoidal,
        a=0, b=0, c=20, d=40
    )
    print(f"✓ Created: {low_temp}")
    
    medium_temp = FuzzySet.from_membership_function(
        "Medium Temperature",
        universe,
        triangular,
        a=20, b=50, c=80
    )
    print(f"✓ Created: {medium_temp}")
    
    high_temp = FuzzySet.from_membership_function(
        "High Temperature",
        universe,
        trapezoidal,
        a=60, b=80, c=100, d=100
    )
    print(f"✓ Created: {high_temp}")
    
    # Method 2: crisp_point (singleton)
    exact_50 = FuzzySet.crisp_point("Exactly 50°C", universe, 50.0)
    print(f"✓ Created: {exact_50}")
    
    # 2. Demonstrate operators
    print("\n2. Fuzzy Set Operators")
    print("-" * 70)
    
    # AND operation (intersection)
    medium_and_high = medium_temp & high_temp
    print(f"Medium AND High: height = {medium_and_high.height():.3f}")
    
    # OR operation (union)
    low_or_medium = low_temp | medium_temp
    print(f"Low OR Medium: height = {low_or_medium.height():.3f}")
    
    # NOT operation (complement)
    not_low = ~low_temp
    print(f"NOT Low: height = {not_low.height():.3f}")
    
    # Scalar multiplication
    medium_scaled = medium_temp * 0.7
    print(f"Medium * 0.7: height = {medium_scaled.height():.3f}")
    
    # 3. Power operations
    print("\n3. Power Operations (Concentration/Dilation)")
    print("-" * 70)
    
    medium_concentrated = medium_temp.concentrate()
    print(f"Concentrated (^2): height = {medium_concentrated.height():.3f}")
    
    medium_dilated = medium_temp.dilate()
    print(f"Dilated (^0.5): height = {medium_dilated.height():.3f}")
    
    medium_power3 = medium_temp.power(3)
    print(f"Power of 3: height = {medium_power3.height():.3f}")
    
    # 4. Fuzzy set properties
    print("\n4. Fuzzy Set Properties")
    print("-" * 70)
    
    print(f"Medium Temperature:")
    print(f"  - Height: {medium_temp.height():.3f}")
    print(f"  - Is Normal: {medium_temp.is_normal()}")
    print(f"  - Support range: [{medium_temp.support().min():.1f}, {medium_temp.support().max():.1f}]")
    print(f"  - Core: {medium_temp.core()[:5]}... (first 5 values)")
    print(f"  - Centroid: {medium_temp.centroid():.2f}°C")
    
    # Alpha cuts
    alpha_05_cut = medium_temp.alpha_cut(0.5)
    print(f"  - α-cut at 0.5: [{alpha_05_cut.min():.1f}, {alpha_05_cut.max():.1f}]")
    
    # 5. Copy and clone
    print("\n5. Copy and Clone Operations")
    print("-" * 70)
    
    medium_copy = medium_temp.copy()
    print(f"Copy: {medium_copy.name}")
    
    medium_clone = medium_temp.clone("Medium Temperature Clone")
    print(f"Clone with new name: {medium_clone.name}")
    
    # 6. Normalization
    print("\n6. Normalization")
    print("-" * 70)
    
    subnormal = medium_temp * 0.6
    print(f"Subnormal set: height = {subnormal.height():.3f}, normal = {subnormal.is_normal()}")
    
    normalized = subnormal.normalize()
    print(f"After normalization: height = {normalized.height():.3f}, normal = {normalized.is_normal()}")
    
    # 7. Complex operations
    print("\n7. Complex Combined Operations")
    print("-" * 70)
    
    # "Not too cold and not too hot" = NOT(Low OR High)
    comfortable = ~(low_temp | high_temp)
    print(f"Comfortable = NOT(Low OR High)")
    print(f"  - Centroid: {comfortable.centroid():.2f}°C")
    print(f"  - Height: {comfortable.height():.3f}")
    
    # Visualization
    print("\n8. Creating Visualizations")
    print("-" * 70)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Temperature fuzzy partition
    ax = axes[0, 0]
    low_temp.plot(ax=ax, show=False, color='blue', label='Low')
    medium_temp.plot(ax=ax, show=False, color='green', label='Medium')
    high_temp.plot(ax=ax, show=False, color='red', label='High')
    ax.set_title('Temperature Fuzzy Partition', fontweight='bold', fontsize=14)
    ax.set_xlabel('Temperature (°C)')
    ax.legend()
    
    # Plot 2: Logical operations
    ax = axes[0, 1]
    medium_temp.plot(ax=ax, show=False, color='green', alpha=0.5, label='Medium')
    high_temp.plot(ax=ax, show=False, color='red', alpha=0.5, label='High')
    medium_and_high.plot(ax=ax, show=False, color='purple', linewidth=3, label='Medium AND High')
    ax.set_title('AND Operation (Intersection)', fontweight='bold', fontsize=14)
    ax.set_xlabel('Temperature (°C)')
    ax.legend()
    
    # Plot 3: Power operations
    ax = axes[1, 0]
    medium_temp.plot(ax=ax, show=False, color='green', label='Original')
    medium_concentrated.plot(ax=ax, show=False, color='darkgreen', linestyle='--', label='Concentrated (^2)')
    medium_dilated.plot(ax=ax, show=False, color='lightgreen', linestyle=':', label='Dilated (^0.5)')
    ax.set_title('Power Operations', fontweight='bold', fontsize=14)
    ax.set_xlabel('Temperature (°C)')
    ax.legend()
    
    # Plot 4: Complex operation
    ax = axes[1, 1]
    low_temp.plot(ax=ax, show=False, color='blue', alpha=0.3, label='Low')
    high_temp.plot(ax=ax, show=False, color='red', alpha=0.3, label='High')
    comfortable.plot(ax=ax, show=False, color='orange', linewidth=3, label='Comfortable = NOT(Low OR High)')
    ax.axvline(comfortable.centroid(), color='black', linestyle='--', alpha=0.5, label=f'Centroid: {comfortable.centroid():.1f}°C')
    ax.set_title('Complex Operation', fontweight='bold', fontsize=14)
    ax.set_xlabel('Temperature (°C)')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('assets/fuzzyset_demo.png', dpi=150, bbox_inches='tight')
    print("✓ Saved visualization to: assets/fuzzyset_demo.png")
    plt.show()
    
    # 9. Example: Temperature classification
    print("\n9. Example Application: Temperature Classification")
    print("-" * 70)
    
    test_temperatures = [15, 35, 50, 65, 85]
    
    for temp in test_temperatures:
        # Find membership in each fuzzy set
        idx = np.argmin(np.abs(universe - temp))
        
        mu_low = low_temp.mu[idx]
        mu_medium = medium_temp.mu[idx]
        mu_high = high_temp.mu[idx]
        
        print(f"\nTemperature: {temp}°C")
        print(f"  Low: {mu_low:.3f}")
        print(f"  Medium: {mu_medium:.3f}")
        print(f"  High: {mu_high:.3f}")
        
        # Determine primary classification
        memberships = {'Low': mu_low, 'Medium': mu_medium, 'High': mu_high}
        primary = max(memberships, key=memberships.get)
        print(f"  → Primary classification: {primary} (μ={memberships[primary]:.3f})")
    
    print("\n" + "="*70)
    print("Demo completed successfully!")
    print("="*70)


if __name__ == "__main__":
    main()
