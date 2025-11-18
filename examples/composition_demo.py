"""
Fuzzy Relation Composition Demonstration

This example demonstrates fuzzy relation composition for:
1. Creating fuzzy relations via Cartesian product
2. Max-min composition (Zadeh's standard)
3. Max-product composition
4. Chaining fuzzy rules
5. Transitive closure
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fuzzy_toolbox.composition import (
    cartesian_product,
    compose_relations,
    compose_relations_vectorized,
    compose
)


def demo_cartesian_product():
    """Demonstrate Cartesian product for creating fuzzy relations."""
    print("=" * 70)
    print("CARTESIAN PRODUCT - Creating Fuzzy Relations")
    print("=" * 70)
    
    # Temperature fuzzy sets: [Cold, Mild, Warm, Hot]
    mu_temp = np.array([1.0, 0.7, 0.4, 0.1])
    
    # Humidity fuzzy sets: [Dry, Normal, Humid]
    mu_humid = np.array([0.2, 0.6, 0.9])
    
    # Create relation using product operator
    R_product = cartesian_product(mu_temp, mu_humid, operator='product')
    
    # Create relation using min operator
    R_min = cartesian_product(mu_temp, mu_humid, operator='min')
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Product operator
    ax = axes[0]
    im = ax.imshow(R_product, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Humidity', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperature', fontsize=12, fontweight='bold')
    ax.set_title('Cartesian Product: Temperature × Humidity\n(Product t-norm)', 
                 fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Dry', 'Normal', 'Humid'])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(['Cold', 'Mild', 'Warm', 'Hot'])
    
    # Add values to cells
    for i in range(R_product.shape[0]):
        for j in range(R_product.shape[1]):
            text = ax.text(j, i, f'{R_product[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    plt.colorbar(im, ax=ax, label='Membership')
    
    # Min operator
    ax = axes[1]
    im = ax.imshow(R_min, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Humidity', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperature', fontsize=12, fontweight='bold')
    ax.set_title('Cartesian Product: Temperature × Humidity\n(Min t-norm)', 
                 fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Dry', 'Normal', 'Humid'])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(['Cold', 'Mild', 'Warm', 'Hot'])
    
    # Add values to cells
    for i in range(R_min.shape[0]):
        for j in range(R_min.shape[1]):
            text = ax.text(j, i, f'{R_min[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    plt.colorbar(im, ax=ax, label='Membership')
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'composition_cartesian_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved Cartesian product visualization: {output_path}")
    
    print(f"\nProduct operator result shape: {R_product.shape}")
    print(f"Min operator result shape: {R_min.shape}")
    print(f"\nExample values:")
    print(f"  (Cold, Humid) - Product: {R_product[0, 2]:.3f}, Min: {R_min[0, 2]:.3f}")
    print(f"  (Hot, Dry) - Product: {R_product[3, 0]:.3f}, Min: {R_min[3, 0]:.3f}")


def demo_composition():
    """Demonstrate max-min and max-product composition."""
    print("\n" + "=" * 70)
    print("FUZZY RELATION COMPOSITION")
    print("=" * 70)
    
    # Relation R: "Age is related to Risk"
    # Rows: [Young, Middle, Old]
    # Cols: [Low_Risk, Medium_Risk, High_Risk]
    R = np.array([
        [0.9, 0.6, 0.2],  # Young → mostly low risk
        [0.5, 0.8, 0.5],  # Middle → mostly medium risk
        [0.2, 0.6, 0.9]   # Old → mostly high risk
    ])
    
    # Relation S: "Risk is related to Premium"
    # Rows: [Low_Risk, Medium_Risk, High_Risk]
    # Cols: [Low_Premium, High_Premium]
    S = np.array([
        [0.9, 0.3],  # Low risk → low premium
        [0.6, 0.6],  # Medium risk → moderate
        [0.2, 0.9]   # High risk → high premium
    ])
    
    # Compose: Age → Premium (through Risk)
    T_min = compose_relations(R, S, composition='max-min')
    T_product = compose_relations(R, S, composition='max-product')
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    
    # Relation R
    ax = axes[0, 0]
    im = ax.imshow(R, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Risk Level', fontsize=11, fontweight='bold')
    ax.set_ylabel('Age Group', fontsize=11, fontweight='bold')
    ax.set_title('Relation R: Age → Risk', fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Low', 'Medium', 'High'])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Young', 'Middle', 'Old'])
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(j, i, f'{R[i, j]:.1f}', ha="center", va="center", 
                   color="white" if R[i,j] > 0.5 else "black", fontsize=11)
    plt.colorbar(im, ax=ax)
    
    # Relation S
    ax = axes[0, 1]
    im = ax.imshow(S, cmap='Greens', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Premium Level', fontsize=11, fontweight='bold')
    ax.set_ylabel('Risk Level', fontsize=11, fontweight='bold')
    ax.set_title('Relation S: Risk → Premium', fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low', 'High'])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Low', 'Medium', 'High'])
    for i in range(S.shape[0]):
        for j in range(S.shape[1]):
            ax.text(j, i, f'{S[i, j]:.1f}', ha="center", va="center",
                   color="white" if S[i,j] > 0.5 else "black", fontsize=11)
    plt.colorbar(im, ax=ax)
    
    # Composed relation T (max-min)
    ax = axes[1, 0]
    im = ax.imshow(T_min, cmap='Reds', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Premium Level', fontsize=11, fontweight='bold')
    ax.set_ylabel('Age Group', fontsize=11, fontweight='bold')
    ax.set_title('T = R ∘ S: Age → Premium\n(Max-Min Composition)', 
                 fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low', 'High'])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Young', 'Middle', 'Old'])
    for i in range(T_min.shape[0]):
        for j in range(T_min.shape[1]):
            ax.text(j, i, f'{T_min[i, j]:.2f}', ha="center", va="center",
                   color="white" if T_min[i,j] > 0.5 else "black", fontsize=11)
    plt.colorbar(im, ax=ax)
    
    # Composed relation T (max-product)
    ax = axes[1, 1]
    im = ax.imshow(T_product, cmap='Oranges', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Premium Level', fontsize=11, fontweight='bold')
    ax.set_ylabel('Age Group', fontsize=11, fontweight='bold')
    ax.set_title('T = R ∘ S: Age → Premium\n(Max-Product Composition)', 
                 fontsize=12, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Low', 'High'])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Young', 'Middle', 'Old'])
    for i in range(T_product.shape[0]):
        for j in range(T_product.shape[1]):
            ax.text(j, i, f'{T_product[i, j]:.2f}', ha="center", va="center",
                   color="white" if T_product[i,j] > 0.5 else "black", fontsize=11)
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'composition_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved composition visualization: {output_path}")
    
    print(f"\nMax-Min Composition Results:")
    print(f"  Young → Low Premium: {T_min[0, 0]:.3f}")
    print(f"  Young → High Premium: {T_min[0, 1]:.3f}")
    print(f"  Old → Low Premium: {T_min[2, 0]:.3f}")
    print(f"  Old → High Premium: {T_min[2, 1]:.3f}")
    
    print(f"\nMax-Product Composition Results:")
    print(f"  Young → Low Premium: {T_product[0, 0]:.3f}")
    print(f"  Young → High Premium: {T_product[0, 1]:.3f}")
    print(f"  Old → Low Premium: {T_product[2, 0]:.3f}")
    print(f"  Old → High Premium: {T_product[2, 1]:.3f}")


def demo_rule_chaining():
    """Demonstrate chaining fuzzy rules through composition."""
    print("\n" + "=" * 70)
    print("FUZZY RULE CHAINING")
    print("=" * 70)
    
    # Multi-step fuzzy inference system
    # Rule chain: Weather → Clothing → Comfort
    
    # Rule 1: Weather → Clothing
    # Rows: [Sunny, Cloudy, Rainy]
    # Cols: [Light, Medium, Heavy]
    R_weather_clothing = np.array([
        [0.9, 0.5, 0.1],  # Sunny → light clothing
        [0.5, 0.8, 0.4],  # Cloudy → medium clothing
        [0.2, 0.5, 0.9]   # Rainy → heavy clothing
    ])
    
    # Rule 2: Clothing → Comfort
    # Rows: [Light, Medium, Heavy]
    # Cols: [Cold, Comfortable, Hot]
    R_clothing_comfort = np.array([
        [0.1, 0.3, 0.9],  # Light → hot
        [0.2, 0.8, 0.3],  # Medium → comfortable
        [0.7, 0.5, 0.1]   # Heavy → cold
    ])
    
    # Compose: Weather → Comfort
    R_weather_comfort = compose(R_weather_clothing, R_clothing_comfort)
    
    print("\nWeather → Clothing relation:")
    print(R_weather_clothing)
    print("\nClothing → Comfort relation:")
    print(R_clothing_comfort)
    print("\nComposed Weather → Comfort relation:")
    print(R_weather_comfort)
    
    # Interpretation
    weather_labels = ['Sunny', 'Cloudy', 'Rainy']
    comfort_labels = ['Cold', 'Comfortable', 'Hot']
    
    print("\nInterpretation:")
    for i, weather in enumerate(weather_labels):
        comfort_idx = np.argmax(R_weather_comfort[i, :])
        comfort = comfort_labels[comfort_idx]
        membership = R_weather_comfort[i, comfort_idx]
        print(f"  {weather} weather → {comfort} (μ = {membership:.3f})")


def demo_transitive_closure():
    """Demonstrate transitive closure for finding indirect connections."""
    print("\n" + "=" * 70)
    print("TRANSITIVE CLOSURE - Finding Indirect Connections")
    print("=" * 70)
    
    # Relation: "is a friend of" (directed)
    # People: [Alice, Bob, Carol, Dave]
    R = np.array([
        [1.0, 0.9, 0.0, 0.0],  # Alice friends: herself, Bob
        [0.8, 1.0, 0.7, 0.0],  # Bob friends: Alice, himself, Carol
        [0.0, 0.6, 1.0, 0.9],  # Carol friends: Bob, herself, Dave
        [0.0, 0.0, 0.8, 1.0]   # Dave friends: Carol, himself
    ])
    
    # Compute powers of R to find indirect connections
    R2 = compose(R, R, composition='max-min')  # Friends of friends
    R3 = compose(R2, R, composition='max-min')  # 3-step connections
    R4 = compose(R3, R, composition='max-min')  # 4-step connections
    
    # Transitive closure (union of all powers)
    R_closure = np.maximum.reduce([R, R2, R3, R4])
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    people = ['Alice', 'Bob', 'Carol', 'Dave']
    
    relations = [
        (R, "R: Direct Friends"),
        (R2, "R²: Friends-of-Friends"),
        (R3, "R³: 3-Step Connections"),
        (R4, "R⁴: 4-Step Connections"),
        (R_closure, "Transitive Closure"),
    ]
    
    for idx, (rel, title) in enumerate(relations):
        ax = axes[idx // 3, idx % 3]
        im = ax.imshow(rel, cmap='viridis', aspect='auto', vmin=0, vmax=1)
        ax.set_xlabel('Person', fontsize=10)
        ax.set_ylabel('Person', fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xticks(range(4))
        ax.set_xticklabels(people, rotation=45)
        ax.set_yticks(range(4))
        ax.set_yticklabels(people)
        
        # Add values
        for i in range(rel.shape[0]):
            for j in range(rel.shape[1]):
                if rel[i, j] > 0.01:
                    ax.text(j, i, f'{rel[i, j]:.2f}', ha="center", va="center",
                           color="white" if rel[i,j] > 0.5 else "black", fontsize=9)
        
        plt.colorbar(im, ax=ax)
    
    # Hide the last subplot
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    output_path = Path(__file__).parent.parent / 'assets' / 'composition_transitive_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved transitive closure visualization: {output_path}")
    
    print("\nDirect friends (R):")
    print(f"  Alice → Bob: {R[0, 1]:.2f}")
    print(f"  Alice → Carol: {R[0, 2]:.2f} (not direct)")
    
    print("\nFriends-of-friends (R²):")
    print(f"  Alice → Carol: {R2[0, 2]:.2f} (through Bob)")
    print(f"  Alice → Dave: {R2[0, 3]:.2f}")
    
    print("\n3-step connections (R³):")
    print(f"  Alice → Dave: {R3[0, 3]:.2f} (through Bob and Carol)")
    
    print("\nTransitive closure:")
    print(f"  Alice can reach Carol: {R_closure[0, 2]:.2f}")
    print(f"  Alice can reach Dave: {R_closure[0, 3]:.2f}")


def demo_performance():
    """Compare performance of loop-based vs vectorized composition."""
    print("\n" + "=" * 70)
    print("PERFORMANCE COMPARISON")
    print("=" * 70)
    
    import time
    
    # Test different sizes
    sizes = [(10, 15, 20), (20, 30, 25), (50, 60, 40), (100, 120, 80)]
    
    print("\nComparing loop-based vs vectorized composition:\n")
    print(f"{'Size (m×n×p)':<20} {'Loop (ms)':<15} {'Vectorized (ms)':<18} {'Speedup':<10}")
    print("-" * 70)
    
    for m, n, p in sizes:
        R = np.random.rand(m, n)
        S = np.random.rand(n, p)
        
        # Loop-based
        start = time.perf_counter()
        T_loop = compose_relations(R, S, composition='max-min')
        time_loop = (time.perf_counter() - start) * 1000
        
        # Vectorized
        start = time.perf_counter()
        T_vec = compose_relations_vectorized(R, S, composition='max-min')
        time_vec = (time.perf_counter() - start) * 1000
        
        speedup = time_loop / time_vec
        
        # Verify they're the same
        assert np.allclose(T_loop, T_vec)
        
        size_str = f"{m}×{n}×{p}"
        print(f"{size_str:<20} {time_loop:<15.3f} {time_vec:<18.3f} {speedup:<10.2f}x")
    
    print("\n✓ Vectorized composition is significantly faster for large relations!")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("FUZZY RELATION COMPOSITION - COMPREHENSIVE DEMONSTRATION")
    print("=" * 70 + "\n")
    
    demo_cartesian_product()
    demo_composition()
    demo_rule_chaining()
    demo_transitive_closure()
    demo_performance()
    
    print("\n" + "=" * 70)
    print("✓ All demonstrations complete!")
    print("✓ Visualizations saved to assets/ directory")
    print("=" * 70 + "\n")
