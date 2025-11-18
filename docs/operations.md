# Fuzzy Operations Module

## Overview

The `fuzzy_toolbox.operations` module provides comprehensive fuzzy set operations for combining, transforming, and comparing fuzzy sets. All operations support both `FuzzySet` objects and raw `(universe, mu)` tuples for maximum flexibility.

## Installation & Import

```python
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.operations import (
    # Comparison
    equality,
    
    # Basic operations
    complement, intersection_min, union_max,
    
    # Algebraic operations
    algebraic_product, algebraic_sum, algebraic_difference,
    
    # Bounded operations
    bounded_sum, bounded_difference,
    
    # Transformations
    scalar_multiply, power,
    
    # Relations
    cartesian_product,
    
    # Aliases
    AND, OR, NOT
)
```

## Operations Reference

### 1. Set Comparison

#### `equality(A, B, tolerance=1e-9)`
Check if two fuzzy sets are equal within tolerance.

```python
u = np.linspace(0, 10, 50)
A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
B = FuzzySet.from_membership_function('B', u, triangular, a=2, b=5, c=8)
equality(A, B)  # True
```

### 2. Basic Fuzzy Set Operations

#### `complement(A, name=None)` (alias: `NOT`)
Standard fuzzy complement: μ̄(x) = 1 - μ(x)

```python
A = FuzzySet('Hot', u, mu_hot)
not_A = complement(A, name='Not Hot')
# or: not_A = NOT(A)
```

#### `intersection_min(A, B, name=None)` (alias: `AND`)
Minimum t-norm for fuzzy AND: μ(x) = min(μ_A(x), μ_B(x))

```python
A_and_B = intersection_min(A, B)
# or: A_and_B = AND(A, B)
```

#### `union_max(A, B, name=None)` (alias: `OR`)
Maximum s-norm for fuzzy OR: μ(x) = max(μ_A(x), μ_B(x))

```python
A_or_B = union_max(A, B)
# or: A_or_B = OR(A, B)
```

### 3. Algebraic Operations

#### `algebraic_product(A, B, name=None)`
Multiplicative AND (more drastic than MIN): μ(x) = μ_A(x) · μ_B(x)

```python
product = algebraic_product(A, B)
# Result is smaller than intersection_min
```

#### `algebraic_sum(A, B, name=None)`
Probabilistic OR (more aggressive than MAX): μ(x) = μ_A(x) + μ_B(x) - μ_A(x)·μ_B(x)

```python
sum_result = algebraic_sum(A, B)
# Result is larger than union_max
```

#### `algebraic_difference(A, B, name=None)`
Fuzzy difference with compensation: μ(x) = clip(μ_A(x) - μ_B(x) + μ_A(x)·μ_B(x), 0, 1)

The compensation term (μ_A·μ_B) softens the difference when both sets have high membership.

```python
diff = algebraic_difference(A, B)
# A without B, with compensation for overlap
```

### 4. Bounded Operations (Łukasiewicz)

#### `bounded_sum(A, B, name=None)`
Bold union that saturates quickly: μ(x) = min(1, μ_A(x) + μ_B(x))

```python
bsum = bounded_sum(A, B)
# Reaches 1.0 faster than other union operations
```

#### `bounded_difference(A, B, name=None)`
Strict difference that clamps at zero: μ(x) = max(0, μ_A(x) - μ_B(x))

```python
bdiff = bounded_difference(A, B)
# Simple subtraction with non-negativity constraint
```

### 5. Transformations

#### `scalar_multiply(A, alpha, name=None)`
Scale membership values with clipping: μ(x) = clip(α·μ(x), 0, 1)

```python
# Intensify (increase)
intensified = scalar_multiply(A, 1.5)

# Weaken (decrease)
weakened = scalar_multiply(A, 0.5)
```

#### `power(A, p, name=None)`
Linguistic hedges via power transformation: μ(x) = μ(x)^p

- **p > 1**: Concentration (e.g., "very", p=2)
- **p < 1**: Dilation (e.g., "somewhat", p=0.5)
- **p = 1**: Identity

```python
Very_Hot = power(Hot, 2.0)        # Concentration
Somewhat_Hot = power(Hot, 0.5)    # Dilation
```

### 6. Fuzzy Relations

#### `cartesian_product(A, B, t_norm='product')`
Create 2D fuzzy relation: μ_R(x,y) = T(μ_A(x), μ_B(y))

Returns: `(universe_A, universe_B, membership_matrix)`

```python
# Temperature × Pressure relation
temp_vals, press_vals, relation = cartesian_product(Cold, Low, t_norm='product')

# relation[i,j] = membership of (temp[i], pressure[j]) in the relation

# Supported t-norms:
# - 'product': algebraic product (default)
# - 'minimum': standard minimum
```

## Complete Example

```python
import numpy as np
from fuzzy_toolbox import FuzzySet, triangular
from fuzzy_toolbox.operations import *

# Create temperature fuzzy sets
u = np.linspace(0, 100, 100)
Cold = FuzzySet.from_membership_function('Cold', u, triangular, a=0, b=0, c=40)
Warm = FuzzySet.from_membership_function('Warm', u, triangular, a=20, b=50, c=80)
Hot = FuzzySet.from_membership_function('Hot', u, triangular, a=60, b=100, c=100)

# Basic operations
Not_Cold = complement(Cold)
Mild = intersection_min(Warm, Not_Cold, name='Mild')  # Warm AND Not Cold
Comfortable = union_max(Warm, complement(Hot), name='Comfortable')

# Linguistic hedges
Very_Hot = power(Hot, 2.0, name='Very Hot')
Somewhat_Warm = power(Warm, 0.5, name='Somewhat Warm')

# Algebraic operations
Moderate = algebraic_product(Warm, complement(Hot), name='Moderate')

# Check equality
are_equal = equality(Cold, Cold)  # True

# Cartesian product for multi-dimensional reasoning
# (creates 2D fuzzy relation)
u_humidity = np.linspace(0, 100, 50)
Dry = FuzzySet.from_membership_function('Dry', u_humidity, triangular, a=0, b=0, c=40)
temp, humid, comfort_relation = cartesian_product(Warm, Dry, t_norm='product')
```

## Mathematical Properties

All operations satisfy fundamental fuzzy set properties:

1. **Commutativity**: A ∩ B = B ∩ A, A ∪ B = B ∪ A
2. **Associativity**: (A ∩ B) ∩ C = A ∩ (B ∩ C)
3. **Distributivity**: A ∩ (B ∪ C) = (A ∩ B) ∪ (A ∩ C)
4. **De Morgan's Laws**: ¬(A ∩ B) = ¬A ∪ ¬B, ¬(A ∪ B) = ¬A ∩ ¬B
5. **Idempotence**: A ∩ A = A, A ∪ A = A
6. **Double Negation**: ¬¬A = A

## Operation Comparison

### Intersection Operators (AND)
- `intersection_min`: Standard, most common
- `algebraic_product`: More drastic (smaller result)
- Result ordering: product ≤ minimum

### Union Operators (OR)
- `union_max`: Standard, most common
- `algebraic_sum`: More aggressive (larger result)
- `bounded_sum`: Most aggressive, saturates at 1.0
- Result ordering: maximum ≤ algebraic_sum ≤ bounded_sum

### Difference Operators
- `bounded_difference`: Simple subtraction with clamping
- `algebraic_difference`: Compensated difference (less aggressive)

## Visualization Examples

See `examples/operations_demo.py` for comprehensive visualization:

```bash
python examples/operations_demo.py
```

Generates:
- `assets/operations_basic_demo.png` - Basic operations (NOT, AND, OR)
- `assets/operations_algebraic_demo.png` - Algebraic operations comparison
- `assets/operations_bounded_demo.png` - Bounded operations
- `assets/operations_hedging_demo.png` - Linguistic hedges (power transformations)
- `assets/operations_cartesian_demo.png` - Cartesian products for relations

## Testing

All operations are thoroughly tested with 52 unit tests covering:
- Basic functionality
- Edge cases
- Mathematical properties
- Input validation
- Type compatibility (FuzzySet and tuples)

Run tests:
```bash
pytest tests/test_operations.py -v
```

## API Flexibility

All operations support multiple input types:

```python
# Option 1: FuzzySet objects
result = intersection_min(fuzzy_set_A, fuzzy_set_B)

# Option 2: Raw arrays (returns array)
mu_result = intersection_min((universe, mu_a), (universe, mu_b))

# Option 3: Mixed
result = intersection_min(fuzzy_set_A, (universe, mu_b))
```

## Performance Notes

- Operations use vectorized NumPy for efficiency
- No iteration over universe points
- Memory efficient (no intermediate copies)
- Suitable for real-time applications

## See Also

- `fuzzy_toolbox.membership` - Membership function generators
- `fuzzy_toolbox.fuzzyset` - FuzzySet class with operator overloading
- `examples/operations_demo.py` - Comprehensive demonstrations
