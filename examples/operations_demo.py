"""
Fuzzy Operations Demonstration

This example demonstrates all fuzzy operations available in the toolbox:
- Set operations: complement, intersection, union
- Algebraic operations: product, sum, difference
- Bounded operations: sum, difference
- Scalar and power operations
- Cartesian product for fuzzy relations
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fuzzy_toolbox import FuzzySet, triangular, trapezoidal, gaussian
from fuzzy_toolbox.operations import (
    complement, intersection_min, union_max,
    algebraic_product, algebraic_sum, algebraic_difference,
    bounded_sum, bounded_difference, scalar_multiply, power,
    cartesian_product, equality
)


def demo_basic_operations():
    """Demonstrate basic fuzzy set operations."""
    print("=" * 70)
    print("BASIC FUZZY SET OPERATIONS")
    print("=" * 70)
    
    # Create two overlapping fuzzy sets
    u = np.linspace(0, 10, 100)
    A = FuzzySet.from_membership_function('Warm', u, triangular, a=2, b=5, c=8)
    B = FuzzySet.from_membership_function('Hot', u, triangular, a=4, b=7, c=10)
    
    # Basic operations
    not_A = complement(A, name='Not Warm')
    A_and_B = intersection_min(A, B, name='Warm AND Hot')
    A_or_B = union_max(A, B, name='Warm OR Hot')
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Original sets
    ax = axes[0, 0]
    ax.plot(A.universe, A.mu, 'b-', linewidth=2, label='Warm')
    ax.plot(B.universe, B.mu, 'r-', linewidth=2, label='Hot')
    ax.fill_between(A.universe, A.mu, alpha=0.3, color='blue')
    ax.fill_between(B.universe, B.mu, alpha=0.3, color='red')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Original Fuzzy Sets', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Complement
    ax = axes[0, 1]
    ax.plot(A.universe, A.mu, 'b-', linewidth=2, label='Warm', alpha=0.5)
    ax.plot(not_A.universe, not_A.mu, 'g-', linewidth=2.5, label='NOT Warm')
    ax.fill_between(not_A.universe, not_A.mu, alpha=0.4, color='green')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Complement (NOT)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Intersection (MIN)
    ax = axes[1, 0]
    ax.plot(A.universe, A.mu, 'b--', linewidth=1.5, label='Warm', alpha=0.5)
    ax.plot(B.universe, B.mu, 'r--', linewidth=1.5, label='Hot', alpha=0.5)
    ax.plot(A_and_B.universe, A_and_B.mu, 'purple', linewidth=2.5, label='Warm AND Hot')
    ax.fill_between(A_and_B.universe, A_and_B.mu, alpha=0.4, color='purple')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Intersection (MIN t-norm)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Union (MAX)
    ax = axes[1, 1]
    ax.plot(A.universe, A.mu, 'b--', linewidth=1.5, label='Warm', alpha=0.5)
    ax.plot(B.universe, B.mu, 'r--', linewidth=1.5, label='Hot', alpha=0.5)
    ax.plot(A_or_B.universe, A_or_B.mu, 'orange', linewidth=2.5, label='Warm OR Hot')
    ax.fill_between(A_or_B.universe, A_or_B.mu, alpha=0.4, color='orange')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Union (MAX s-norm)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(__file__).parent.parent / 'assets' / 'operations_basic_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved basic operations visualization: {output_path}")
    
    # Print properties
    print(f"\nWarm fuzzy set:")
    print(f"  Height: {A.height():.3f}")
    print(f"  Support: [{A.support()[0]:.2f}, {A.support()[1]:.2f}]")
    print(f"\nNOT Warm:")
    print(f"  Height: {not_A.height():.3f}")
    print(f"\nWarm AND Hot:")
    print(f"  Height: {A_and_B.height():.3f}")
    print(f"\nWarm OR Hot:")
    print(f"  Height: {A_or_B.height():.3f}")


def demo_algebraic_operations():
    """Demonstrate algebraic fuzzy operations."""
    print("\n" + "=" * 70)
    print("ALGEBRAIC FUZZY OPERATIONS")
    print("=" * 70)
    
    # Create fuzzy sets
    u = np.linspace(0, 10, 100)
    A = FuzzySet.from_membership_function('A', u, gaussian, mean=4, sigma=1.5)
    B = FuzzySet.from_membership_function('B', u, gaussian, mean=6, sigma=1.5)
    
    # Algebraic operations
    alg_prod = algebraic_product(A, B, name='Algebraic Product')
    alg_sum = algebraic_sum(A, B, name='Algebraic Sum')
    alg_diff = algebraic_difference(A, B, name='Algebraic Difference')
    
    # Compare with min/max
    min_inter = intersection_min(A, B, name='MIN')
    max_union = union_max(A, B, name='MAX')
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Algebraic Product vs MIN
    ax = axes[0, 0]
    ax.plot(A.universe, A.mu, 'b--', linewidth=1.5, label='A', alpha=0.5)
    ax.plot(B.universe, B.mu, 'r--', linewidth=1.5, label='B', alpha=0.5)
    ax.plot(min_inter.universe, min_inter.mu, 'gray', linewidth=2, label='MIN(A,B)', linestyle=':')
    ax.plot(alg_prod.universe, alg_prod.mu, 'purple', linewidth=2.5, label='A·B (Product)')
    ax.fill_between(alg_prod.universe, alg_prod.mu, alpha=0.4, color='purple')
    ax.set_xlabel('Universe', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Algebraic Product (more drastic than MIN)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Algebraic Sum vs MAX
    ax = axes[0, 1]
    ax.plot(A.universe, A.mu, 'b--', linewidth=1.5, label='A', alpha=0.5)
    ax.plot(B.universe, B.mu, 'r--', linewidth=1.5, label='B', alpha=0.5)
    ax.plot(max_union.universe, max_union.mu, 'gray', linewidth=2, label='MAX(A,B)', linestyle=':')
    ax.plot(alg_sum.universe, alg_sum.mu, 'orange', linewidth=2.5, label='A⊕B (Sum)')
    ax.fill_between(alg_sum.universe, alg_sum.mu, alpha=0.4, color='orange')
    ax.set_xlabel('Universe', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Algebraic Sum (more aggressive than MAX)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Algebraic Difference
    ax = axes[1, 0]
    ax.plot(A.universe, A.mu, 'b-', linewidth=2, label='A', alpha=0.7)
    ax.plot(B.universe, B.mu, 'r-', linewidth=2, label='B', alpha=0.7)
    ax.plot(alg_diff.universe, alg_diff.mu, 'green', linewidth=2.5, label='A⊖B (with compensation)')
    ax.fill_between(alg_diff.universe, alg_diff.mu, alpha=0.4, color='green')
    ax.set_xlabel('Universe', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Algebraic Difference (A - B + A·B)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    # Comparison table
    ax = axes[1, 1]
    ax.axis('off')
    
    # Calculate values at center
    center_idx = 50
    comparison_data = [
        ['Operation', 'Height', 'At x=5.0'],
        ['A (original)', f'{A.height():.3f}', f'{A.mu[center_idx]:.3f}'],
        ['B (original)', f'{B.height():.3f}', f'{B.mu[center_idx]:.3f}'],
        ['MIN(A,B)', f'{min_inter.height():.3f}', f'{min_inter.mu[center_idx]:.3f}'],
        ['Product(A,B)', f'{alg_prod.height():.3f}', f'{alg_prod.mu[center_idx]:.3f}'],
        ['MAX(A,B)', f'{max_union.height():.3f}', f'{max_union.mu[center_idx]:.3f}'],
        ['Sum(A,B)', f'{alg_sum.height():.3f}', f'{alg_sum.mu[center_idx]:.3f}'],
        ['Diff(A,B)', f'{alg_diff.height():.3f}', f'{alg_diff.mu[center_idx]:.3f}'],
    ]
    
    table = ax.table(cellText=comparison_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(3):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax.set_title('Comparison of Operations', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'operations_algebraic_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved algebraic operations visualization: {output_path}")
    
    print(f"\nAlgebraic operations at x=5.0:")
    print(f"  A: {A.mu[center_idx]:.3f}")
    print(f"  B: {B.mu[center_idx]:.3f}")
    print(f"  Product: {alg_prod.mu[center_idx]:.3f} (vs MIN: {min_inter.mu[center_idx]:.3f})")
    print(f"  Sum: {alg_sum.mu[center_idx]:.3f} (vs MAX: {max_union.mu[center_idx]:.3f})")
    print(f"  Difference: {alg_diff.mu[center_idx]:.3f}")


def demo_bounded_operations():
    """Demonstrate bounded fuzzy operations."""
    print("\n" + "=" * 70)
    print("BOUNDED FUZZY OPERATIONS (Łukasiewicz)")
    print("=" * 70)
    
    # Create fuzzy sets with significant overlap
    u = np.linspace(0, 10, 100)
    A = FuzzySet.from_membership_function('A', u, trapezoidal, a=1, b=3, c=6, d=8)
    B = FuzzySet.from_membership_function('B', u, trapezoidal, a=3, b=5, c=7, d=9)
    
    # Bounded operations
    bnd_sum = bounded_sum(A, B, name='Bounded Sum')
    bnd_diff = bounded_difference(A, B, name='Bounded Difference')
    
    # Compare with other operations
    max_union = union_max(A, B)
    alg_sum = algebraic_sum(A, B)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bounded Sum (saturates at 1.0)
    ax = axes[0]
    ax.plot(A.universe, A.mu, 'b--', linewidth=2, label='A', alpha=0.6)
    ax.plot(B.universe, B.mu, 'r--', linewidth=2, label='B', alpha=0.6)
    ax.plot(max_union.universe, max_union.mu, 'gray', linewidth=1.5, label='MAX', linestyle=':', alpha=0.7)
    ax.plot(alg_sum.universe, alg_sum.mu, 'orange', linewidth=1.5, label='Algebraic Sum', linestyle='-.', alpha=0.7)
    ax.plot(bnd_sum.universe, bnd_sum.mu, 'green', linewidth=3, label='Bounded Sum')
    ax.fill_between(bnd_sum.universe, bnd_sum.mu, alpha=0.3, color='green')
    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.3)
    ax.set_xlabel('Universe', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Bounded Sum: min(1, μ_A + μ_B)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.15)
    ax.text(5, 1.05, 'Saturates at 1.0', fontsize=9, ha='center', 
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    # Bounded Difference (clamps at 0.0)
    ax = axes[1]
    ax.plot(A.universe, A.mu, 'b-', linewidth=2.5, label='A', alpha=0.7)
    ax.plot(B.universe, B.mu, 'r-', linewidth=2.5, label='B', alpha=0.7)
    ax.plot(bnd_diff.universe, bnd_diff.mu, 'purple', linewidth=3, label='Bounded Diff (A-B)')
    ax.fill_between(bnd_diff.universe, bnd_diff.mu, alpha=0.4, color='purple')
    ax.axhline(y=0.0, color='black', linestyle='--', linewidth=1, alpha=0.3)
    ax.set_xlabel('Universe', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Bounded Difference: max(0, μ_A - μ_B)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)
    ax.text(7, -0.05, 'Clamps at 0.0', fontsize=9, ha='center',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'operations_bounded_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved bounded operations visualization: {output_path}")
    
    # Find saturation regions
    saturated = np.sum(bnd_sum.mu >= 0.999)
    print(f"\nBounded Sum saturated at 1.0 for {saturated} points ({saturated}% of universe)")
    print(f"Bounded Sum height: {bnd_sum.height():.3f}")
    print(f"Bounded Difference height: {bnd_diff.height():.3f}")


def demo_hedging_operations():
    """Demonstrate hedging with scalar multiply and power."""
    print("\n" + "=" * 70)
    print("HEDGING OPERATIONS (Linguistic Modifiers)")
    print("=" * 70)
    
    # Original fuzzy set
    u = np.linspace(0, 100, 100)
    Hot = FuzzySet.from_membership_function('Hot', u, trapezoidal, a=50, b=65, c=100, d=100)
    
    # Concentration (very)
    Very_Hot = power(Hot, 2.0, name='Very Hot')
    Extremely_Hot = power(Hot, 3.0, name='Extremely Hot')
    
    # Dilation (somewhat)
    Somewhat_Hot = power(Hot, 0.5, name='Somewhat Hot')
    Slightly_Hot = power(Hot, 0.33, name='Slightly Hot')
    
    # Scalar multiplication
    More_or_Less_Hot = scalar_multiply(Hot, 0.8, name='More or Less Hot')
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Concentration (power > 1)
    ax = axes[0]
    ax.plot(Hot.universe, Hot.mu, 'black', linewidth=3, label='Hot', linestyle='-')
    ax.plot(Very_Hot.universe, Very_Hot.mu, 'red', linewidth=2.5, label='Very Hot (p=2)', linestyle='--')
    ax.plot(Extremely_Hot.universe, Extremely_Hot.mu, 'darkred', linewidth=2, label='Extremely Hot (p=3)', linestyle=':')
    ax.fill_between(Hot.universe, Hot.mu, alpha=0.2, color='gray')
    ax.fill_between(Very_Hot.universe, Very_Hot.mu, alpha=0.3, color='red')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Concentration: μ^p (p > 1)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    ax.text(75, 0.5, 'Reduces\nmembership', fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='pink', alpha=0.6))
    
    # Dilation (power < 1)
    ax = axes[1]
    ax.plot(Hot.universe, Hot.mu, 'black', linewidth=3, label='Hot', linestyle='-')
    ax.plot(Somewhat_Hot.universe, Somewhat_Hot.mu, 'blue', linewidth=2.5, label='Somewhat Hot (p=0.5)', linestyle='--')
    ax.plot(Slightly_Hot.universe, Slightly_Hot.mu, 'lightblue', linewidth=2, label='Slightly Hot (p=0.33)', linestyle=':')
    ax.fill_between(Hot.universe, Hot.mu, alpha=0.2, color='gray')
    ax.fill_between(Somewhat_Hot.universe, Somewhat_Hot.mu, alpha=0.3, color='blue')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Dilation: μ^p (p < 1)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    ax.text(35, 0.5, 'Increases\nmembership', fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.6))
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'operations_hedging_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved hedging operations visualization: {output_path}")
    
    # Show membership at specific temperature
    temp_idx = 60  # Temperature ~60°C
    print(f"\nMembership at {Hot.universe[temp_idx]:.1f}°C:")
    print(f"  Hot: {Hot.mu[temp_idx]:.3f}")
    print(f"  Very Hot: {Very_Hot.mu[temp_idx]:.3f}")
    print(f"  Extremely Hot: {Extremely_Hot.mu[temp_idx]:.3f}")
    print(f"  Somewhat Hot: {Somewhat_Hot.mu[temp_idx]:.3f}")
    print(f"  Slightly Hot: {Slightly_Hot.mu[temp_idx]:.3f}")


def demo_cartesian_product():
    """Demonstrate Cartesian product for fuzzy relations."""
    print("\n" + "=" * 70)
    print("CARTESIAN PRODUCT (Fuzzy Relations)")
    print("=" * 70)
    
    # Temperature and Pressure fuzzy sets
    u_temp = np.linspace(0, 100, 25)
    u_press = np.linspace(0, 10, 20)
    
    Cold = FuzzySet.from_membership_function('Cold', u_temp, triangular, a=0, b=0, c=40)
    Warm = FuzzySet.from_membership_function('Warm', u_temp, triangular, a=20, b=50, c=80)
    
    Low = FuzzySet.from_membership_function('Low Pressure', u_press, triangular, a=0, b=0, c=5)
    High = FuzzySet.from_membership_function('High Pressure', u_press, triangular, a=5, b=10, c=10)
    
    # Cartesian products
    temp_vals, press_vals, relation_cold_low = cartesian_product(Cold, Low, t_norm='product')
    _, _, relation_warm_high = cartesian_product(Warm, High, t_norm='product')
    _, _, relation_cold_low_min = cartesian_product(Cold, Low, t_norm='minimum')
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    
    # Input fuzzy sets
    ax = axes[0, 0]
    ax.plot(Cold.universe, Cold.mu, 'b-', linewidth=2.5, label='Cold Temperature')
    ax.plot(Warm.universe, Warm.mu, 'r-', linewidth=2.5, label='Warm Temperature')
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Membership', fontsize=11)
    ax.set_title('Temperature Fuzzy Sets', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.1)
    
    ax2 = axes[0, 1]
    ax2.plot(Low.universe, Low.mu, 'g-', linewidth=2.5, label='Low Pressure')
    ax2.plot(High.universe, High.mu, 'm-', linewidth=2.5, label='High Pressure')
    ax2.set_xlabel('Pressure (bar)', fontsize=11)
    ax2.set_ylabel('Membership', fontsize=11)
    ax2.set_title('Pressure Fuzzy Sets', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.1)
    
    # Cartesian product: Cold × Low (Product t-norm)
    ax = axes[1, 0]
    im = ax.contourf(press_vals, temp_vals, relation_cold_low, levels=20, cmap='Blues')
    ax.contour(press_vals, temp_vals, relation_cold_low, levels=[0.25, 0.5, 0.75], 
               colors='black', linewidths=1, alpha=0.5)
    ax.set_xlabel('Pressure (bar)', fontsize=11)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.set_title('Relation: (Cold, Low) - Product t-norm', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Membership')
    
    # Cartesian product: Warm × High (Product t-norm)
    ax = axes[1, 1]
    im = ax.contourf(press_vals, temp_vals, relation_warm_high, levels=20, cmap='Reds')
    ax.contour(press_vals, temp_vals, relation_warm_high, levels=[0.25, 0.5, 0.75],
               colors='black', linewidths=1, alpha=0.5)
    ax.set_xlabel('Pressure (bar)', fontsize=11)
    ax.set_ylabel('Temperature (°C)', fontsize=11)
    ax.set_title('Relation: (Warm, High) - Product t-norm', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Membership')
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'operations_cartesian_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Cartesian product visualization: {output_path}")
    
    print(f"\nCartesian product dimensions:")
    print(f"  Temperature universe: {len(temp_vals)} points")
    print(f"  Pressure universe: {len(press_vals)} points")
    print(f"  Relation matrix: {relation_cold_low.shape}")
    print(f"  Max membership (Cold, Low): {np.max(relation_cold_low):.3f}")
    print(f"  Max membership (Warm, High): {np.max(relation_warm_high):.3f}")


def demo_operation_properties():
    """Demonstrate mathematical properties of fuzzy operations."""
    print("\n" + "=" * 70)
    print("MATHEMATICAL PROPERTIES")
    print("=" * 70)
    
    u = np.linspace(0, 10, 100)
    A = FuzzySet.from_membership_function('A', u, triangular, a=1, b=4, c=7)
    B = FuzzySet.from_membership_function('B', u, triangular, a=3, b=5, c=8)
    C = FuzzySet.from_membership_function('C', u, triangular, a=5, b=7, c=10)
    
    print("\n1. Commutativity:")
    ab = intersection_min(A, B)
    ba = intersection_min(B, A)
    print(f"   A ∩ B = B ∩ A: {equality(ab, ba)}")
    
    ab = union_max(A, B)
    ba = union_max(B, A)
    print(f"   A ∪ B = B ∪ A: {equality(ab, ba)}")
    
    print("\n2. Associativity:")
    left = intersection_min(intersection_min(A, B), C)
    right = intersection_min(A, intersection_min(B, C))
    print(f"   (A ∩ B) ∩ C = A ∩ (B ∩ C): {equality(left, right)}")
    
    print("\n3. Distributivity:")
    left = intersection_min(A, union_max(B, C))
    right = union_max(intersection_min(A, B), intersection_min(A, C))
    print(f"   A ∩ (B ∪ C) = (A ∩ B) ∪ (A ∩ C): {equality(left, right)}")
    
    print("\n4. De Morgan's Laws:")
    left = complement(intersection_min(A, B))
    right = union_max(complement(A), complement(B))
    print(f"   ¬(A ∩ B) = ¬A ∪ ¬B: {equality(left, right)}")
    
    left = complement(union_max(A, B))
    right = intersection_min(complement(A), complement(B))
    print(f"   ¬(A ∪ B) = ¬A ∩ ¬B: {equality(left, right)}")
    
    print("\n5. Idempotence:")
    print(f"   A ∩ A = A: {equality(intersection_min(A, A), A)}")
    print(f"   A ∪ A = A: {equality(union_max(A, A), A)}")
    
    print("\n6. Double Negation:")
    print(f"   ¬¬A = A: {equality(complement(complement(A)), A)}")
    
    print("\n7. Power Properties:")
    print(f"   A^1 = A: {equality(power(A, 1.0), A)}")
    p2 = power(A, 2.0)
    print(f"   A^2 ≤ A (concentration reduces membership): {np.all(p2.mu <= A.mu + 1e-10)}")
    p05 = power(A, 0.5)
    print(f"   A^0.5 ≥ A (dilation increases membership): {np.all(p05.mu >= A.mu - 1e-10)}")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("FUZZY OPERATIONS COMPREHENSIVE DEMONSTRATION")
    print("=" * 70)
    
    demo_basic_operations()
    demo_algebraic_operations()
    demo_bounded_operations()
    demo_hedging_operations()
    demo_cartesian_product()
    demo_operation_properties()
    
    print("\n" + "=" * 70)
    print("✓ All demonstrations complete!")
    print("✓ Visualizations saved to assets/ directory")
    print("=" * 70 + "\n")
