"""
Example: Basic Membership Functions Demo

This script demonstrates the use of various membership functions
from the fuzzy_toolbox.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fuzzy_toolbox.membership import (
    triangular, trapezoidal, gaussian, singleton, custom_from_points
)


def main():
    """Demonstrate all membership functions."""
    
    # Create x-axis values
    x = np.linspace(0, 10, 200)
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Fuzzy Membership Functions', fontsize=16, fontweight='bold')
    
    # 1. Triangular membership function
    ax = axes[0, 0]
    mu_tri = triangular(x, 2, 5, 8)
    ax.plot(x, mu_tri, 'b-', linewidth=2)
    ax.fill_between(x, 0, mu_tri, alpha=0.3)
    ax.grid(True, alpha=0.3)
    ax.set_title('Triangular MF\ntriangular(x, 2, 5, 8)')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    
    # 2. Trapezoidal membership function
    ax = axes[0, 1]
    mu_trap = trapezoidal(x, 1, 3, 7, 9)
    ax.plot(x, mu_trap, 'g-', linewidth=2)
    ax.fill_between(x, 0, mu_trap, alpha=0.3, color='g')
    ax.grid(True, alpha=0.3)
    ax.set_title('Trapezoidal MF\ntrapezoidal(x, 1, 3, 7, 9)')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    
    # 3. Gaussian membership function
    ax = axes[0, 2]
    mu_gauss = gaussian(x, 5, 1.5)
    ax.plot(x, mu_gauss, 'r-', linewidth=2)
    ax.fill_between(x, 0, mu_gauss, alpha=0.3, color='r')
    ax.grid(True, alpha=0.3)
    ax.set_title('Gaussian MF\ngaussian(x, mean=5, σ=1.5)')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    
    # 4. Singleton membership function
    ax = axes[1, 0]
    mu_single = singleton(x, 5.0)
    ax.plot(x, mu_single, 'm-', linewidth=2)
    ax.stem([5.0], [1.0], linefmt='m-', markerfmt='mo', basefmt='k-')
    ax.grid(True, alpha=0.3)
    ax.set_title('Singleton MF\nsingleton(x, location=5.0)')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    
    # 5. Custom membership function
    ax = axes[1, 1]
    points = [(0, 0), (2, 0.3), (4, 0.8), (6, 0.5), (8, 1.0), (10, 0)]
    mu_custom = custom_from_points(x, points)
    ax.plot(x, mu_custom, 'c-', linewidth=2)
    ax.fill_between(x, 0, mu_custom, alpha=0.3, color='c')
    
    # Plot the defining points
    px = [p[0] for p in points]
    py = [p[1] for p in points]
    ax.plot(px, py, 'ro', markersize=8, label='Control points')
    
    ax.grid(True, alpha=0.3)
    ax.set_title('Custom MF\ncustom_from_points(x, points)')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    ax.legend()
    
    # 6. Multiple membership functions (fuzzy set example)
    ax = axes[1, 2]
    mu_low = trapezoidal(x, 0, 0, 3, 5)
    mu_medium = triangular(x, 3, 5, 7)
    mu_high = trapezoidal(x, 5, 7, 10, 10)
    
    ax.plot(x, mu_low, 'b-', linewidth=2, label='Low')
    ax.plot(x, mu_medium, 'g-', linewidth=2, label='Medium')
    ax.plot(x, mu_high, 'r-', linewidth=2, label='High')
    ax.fill_between(x, 0, mu_low, alpha=0.2, color='b')
    ax.fill_between(x, 0, mu_medium, alpha=0.2, color='g')
    ax.fill_between(x, 0, mu_high, alpha=0.2, color='r')
    
    ax.grid(True, alpha=0.3)
    ax.set_title('Fuzzy Partition\n"Low", "Medium", "High"')
    ax.set_xlabel('x')
    ax.set_ylabel('Membership μ(x)')
    ax.set_ylim([-0.1, 1.1])
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('assets/membership_functions_demo.png', dpi=150, bbox_inches='tight')
    print("✓ Plot saved to: assets/membership_functions_demo.png")
    plt.show()
    
    # Print some example values
    print("\n" + "="*60)
    print("Example Membership Values")
    print("="*60)
    
    test_x = 5.0
    print(f"\nAt x = {test_x}:")
    print(f"  Triangular(2,5,8):     μ = {triangular(test_x, 2, 5, 8)[0]:.3f}")
    print(f"  Trapezoidal(1,3,7,9):  μ = {trapezoidal(test_x, 1, 3, 7, 9)[0]:.3f}")
    print(f"  Gaussian(5, 1.5):      μ = {gaussian(test_x, 5, 1.5)[0]:.3f}")
    print(f"  Singleton(5.0):        μ = {singleton(test_x, 5.0)[0]:.3f}")
    print(f"  Custom from points:    μ = {custom_from_points(test_x, points)[0]:.3f}")
    
    test_x = 7.5
    print(f"\nAt x = {test_x}:")
    print(f"  Triangular(2,5,8):     μ = {triangular(test_x, 2, 5, 8)[0]:.3f}")
    print(f"  Trapezoidal(1,3,7,9):  μ = {trapezoidal(test_x, 1, 3, 7, 9)[0]:.3f}")
    print(f"  Gaussian(5, 1.5):      μ = {gaussian(test_x, 5, 1.5)[0]:.3f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
