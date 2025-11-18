# Defuzzification Methods

## Overview

Defuzzification is the process of converting a fuzzy set (the aggregated output from fuzzy inference) into a single crisp value. The `fuzzy_toolbox.defuzz` module provides six different defuzzification methods.

## Available Methods

### 1. Centroid (Center of Gravity)

**Function:** `centroid(fuzzyset)` or `cog(fuzzyset)`

**Formula:**
```
         Σ(x × μ(x))
x_crisp = ───────────
            Σ(μ(x))
```

**Description:**
- Calculates the weighted average of the membership function
- Most commonly used defuzzification method
- Provides a balanced, smooth output
- Takes into account the entire shape of the fuzzy set

**Example:**
```python
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.defuzz import centroid
import numpy as np

universe = np.linspace(0, 10, 100)
mu = np.array([0, 0.2, 0.5, 0.8, 1.0, 0.8, 0.5, 0.2, 0, 0, ...])
fuzzyset = FuzzySet("output", universe, mu)

crisp_value = centroid(fuzzyset)
# or equivalently:
crisp_value = cog(fuzzyset)
```

**Best for:**
- General-purpose defuzzification
- When you want smooth, balanced outputs
- Default choice for most applications

---

### 2. Bisector

**Function:** `bisector(fuzzyset)`

**Description:**
- Finds the point that divides the area under the membership function into two equal parts
- The vertical line at x = bisector divides the region into two areas of equal size
- More computationally expensive than centroid

**Formula:**
```
        x_bisector                    ∞
        ∫ μ(x)dx  =   ∫ μ(x)dx
       -∞                          x_bisector
```

**Example:**
```python
from fuzzy_toolbox.defuzz import bisector

crisp_value = bisector(fuzzyset)
```

**Best for:**
- When you want a balanced split of the fuzzy region
- Applications requiring median-like behavior
- Symmetric decision-making

---

### 3. Mean of Maximum (MOM)

**Function:** `mom(fuzzyset)`

**Description:**
- Finds all points where membership is maximum
- Returns the average of these maximum points
- Simple and fast to compute
- Ignores all values except the maximum

**Formula:**
```
x_crisp = mean({x : μ(x) = max(μ)})
```

**Example:**
```python
from fuzzy_toolbox.defuzz import mom

# Fuzzy set with maximum at μ = 1.0 for x ∈ [4, 6]
universe = np.linspace(0, 10, 100)
mu = triangular(universe, a=2, b=5, c=8)  # Peak at x=5

crisp_value = mom(fuzzyset)
# Returns: 5.0 (the mean of the maximum region)
```

**Best for:**
- When you only care about the "most certain" values
- Fast decision-making
- Systems where the peak matters most

---

### 4. Smallest of Maximum (SOM)

**Function:** `som(fuzzyset)`

**Description:**
- Finds all points where membership is maximum
- Returns the smallest x-value among them
- Conservative approach (prefers lower values)

**Formula:**
```
x_crisp = min({x : μ(x) = max(μ)})
```

**Example:**
```python
from fuzzy_toolbox.defuzz import som

# Fuzzy set with maximum at μ = 1.0 for x ∈ [4, 6]
crisp_value = som(fuzzyset)
# Returns: 4.0 (the smallest x where μ is maximum)
```

**Best for:**
- Risk-averse applications
- When you prefer conservative estimates
- Safety-critical systems (prefer lower speeds, temperatures, etc.)

---

### 5. Largest of Maximum (LOM)

**Function:** `lom(fuzzyset)`

**Description:**
- Finds all points where membership is maximum
- Returns the largest x-value among them
- Aggressive approach (prefers higher values)

**Formula:**
```
x_crisp = max({x : μ(x) = max(μ)})
```

**Example:**
```python
from fuzzy_toolbox.defuzz import lom

# Fuzzy set with maximum at μ = 1.0 for x ∈ [4, 6]
crisp_value = lom(fuzzyset)
# Returns: 6.0 (the largest x where μ is maximum)
```

**Best for:**
- Performance-oriented applications
- When you prefer aggressive estimates
- Systems where maximizing output is desired

---

### 6. General Defuzzify Function

**Function:** `defuzz(fuzzyset, method='centroid')`

**Description:**
- General-purpose defuzzification function
- Dispatches to the appropriate method based on the `method` parameter
- Convenient for runtime method selection

**Parameters:**
- `fuzzyset`: FuzzySet object or (universe, mu) tuple
- `method`: String specifying the method
  - `'centroid'` or `'cog'` → centroid()
  - `'bisector'` → bisector()
  - `'mom'` → mom()
  - `'som'` → som()
  - `'lom'` → lom()

**Example:**
```python
from fuzzy_toolbox.defuzz import defuzz

# Use different methods
value1 = defuzz(fuzzyset, method='centroid')
value2 = defuzz(fuzzyset, method='bisector')
value3 = defuzz(fuzzyset, method='mom')

# Runtime selection
method = 'centroid'  # Could come from user input or configuration
crisp_value = defuzz(fuzzyset, method=method)
```

**Best for:**
- Applications where the method needs to be configurable
- Comparing different defuzzification methods
- User-selectable defuzzification strategies

## Input Formats

All defuzzification functions accept two input formats:

### 1. FuzzySet Object
```python
from fuzzy_toolbox import FuzzySet

fuzzyset = FuzzySet("output", universe, mu)
crisp_value = centroid(fuzzyset)
```

### 2. Tuple (universe, mu)
```python
universe = np.linspace(0, 10, 100)
mu = np.array([...])

crisp_value = centroid((universe, mu))
```

## Comparison of Methods

Let's compare all methods on the same fuzzy set:

```python
import numpy as np
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.membership import triangular
from fuzzy_toolbox.defuzz import centroid, bisector, mom, som, lom

# Create a triangular fuzzy set
universe = np.linspace(0, 10, 100)
mu = triangular(universe, a=2, b=5, c=8)
fuzzyset = FuzzySet("output", universe, mu)

print(f"Centroid: {centroid(fuzzyset):.2f}")
print(f"Bisector: {bisector(fuzzyset):.2f}")
print(f"MOM:      {mom(fuzzyset):.2f}")
print(f"SOM:      {som(fuzzyset):.2f}")
print(f"LOM:      {lom(fuzzyset):.2f}")
```

**Output:**
```
Centroid: 5.00
Bisector: 5.00
MOM:      5.00
SOM:      5.00
LOM:      5.00
```

For a symmetric triangle, all methods agree! Let's try an asymmetric shape:

```python
# Asymmetric trapezoidal
from fuzzy_toolbox.membership import trapezoidal

mu = trapezoidal(universe, a=2, b=4, c=7, d=9)
fuzzyset = FuzzySet("output", universe, mu)

print(f"Centroid: {centroid(fuzzyset):.2f}")
print(f"Bisector: {bisector(fuzzyset):.2f}")
print(f"MOM:      {mom(fuzzyset):.2f}")
print(f"SOM:      {som(fuzzyset):.2f}")
print(f"LOM:      {lom(fuzzyset):.2f}")
```

**Output:**
```
Centroid: 5.50
Bisector: 5.48
MOM:      5.50
SOM:      4.00
LOM:      7.00
```

Now we see differences:
- **Centroid** (5.50): Weighted average of the entire shape
- **Bisector** (5.48): Point dividing area in half (close to centroid)
- **MOM** (5.50): Mean of the flat top [4, 7]
- **SOM** (4.00): Left edge of the flat top
- **LOM** (7.00): Right edge of the flat top

## Visual Comparison

```
Membership
    1.0 ┤     ┌─────────┐        ← Flat top from 4 to 7
        │    ╱           ╲
    0.5 ┤   ╱             ╲      
        │  ╱               ╲
    0.0 ┼─┴─────────────────┴──
        0  2  4  6  7  9  10
           │  │     │  │
          SOM │    MOM LOM
              └─ Centroid ─┘
              └─ Bisector ─┘
```

## Method Selection Guide

| Method | Use When | Advantages | Disadvantages |
|--------|----------|------------|---------------|
| **Centroid** | Default choice | • Smooth, balanced output<br>• Considers entire shape<br>• Most intuitive | • Computationally moderate<br>• May not align with peak |
| **Bisector** | Need median-like behavior | • Balanced left/right<br>• Good for asymmetric sets | • More computation<br>• Less intuitive |
| **MOM** | Peak matters most | • Fast computation<br>• Focuses on certainty<br>• Simple to understand | • Ignores non-maximum values<br>• Can be unstable |
| **SOM** | Conservative estimates | • Risk-averse<br>• Predictable | • Overly conservative<br>• Ignores shape |
| **LOM** | Aggressive estimates | • Performance-oriented<br>• Predictable | • Overly aggressive<br>• Ignores shape |

## Practical Examples

### Example 1: Temperature Control

```python
import numpy as np
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.defuzz import centroid, som, lom

# Aggregated output from Mamdani inference
# Represents desired fan speed
universe = np.linspace(0, 100, 100)  # Fan speed 0-100%
mu = np.array([...])  # Result from aggregation

fuzzyset = FuzzySet("fan_speed", universe, mu)

# Different interpretations:
conservative_speed = som(fuzzyset)  # Prefer lower speeds (safer)
balanced_speed = centroid(fuzzyset)  # Balanced approach
aggressive_speed = lom(fuzzyset)     # Prefer higher speeds (faster cooling)

print(f"Conservative: {conservative_speed:.1f}%")
print(f"Balanced:     {balanced_speed:.1f}%")
print(f"Aggressive:   {aggressive_speed:.1f}%")
```

### Example 2: Investment Decision

```python
# Investment amount recommendation
universe = np.linspace(0, 10000, 1000)  # Investment amount in $
mu = np.array([...])  # Result from fuzzy inference

fuzzyset = FuzzySet("investment", universe, mu)

# Risk profiles:
risk_averse = som(fuzzyset)      # Minimize risk
moderate = centroid(fuzzyset)    # Balanced approach
risk_seeking = lom(fuzzyset)     # Maximize returns

print(f"Risk-Averse:  ${risk_averse:.2f}")
print(f"Moderate:     ${moderate:.2f}")
print(f"Risk-Seeking: ${risk_seeking:.2f}")
```

### Example 3: Quality Control

```python
# Product quality score
universe = np.linspace(0, 100, 100)  # Quality score 0-100
mu = np.array([...])  # Result from fuzzy quality assessment

fuzzyset = FuzzySet("quality", universe, mu)

# Different standards:
strict_pass = lom(fuzzyset)      # Only accept highest quality
normal_pass = centroid(fuzzyset)  # Average quality
lenient_pass = som(fuzzyset)     # Accept lower quality

print(f"Strict Standard:   {strict_pass:.1f}")
print(f"Normal Standard:   {normal_pass:.1f}")
print(f"Lenient Standard:  {lenient_pass:.1f}")
```

## Error Handling

All defuzzification methods raise `ValueError` if the fuzzy set has no support (all membership values are zero):

```python
from fuzzy_toolbox.defuzz import centroid

# Empty fuzzy set (no support)
universe = np.linspace(0, 10, 100)
mu = np.zeros(100)  # All zeros!

try:
    crisp_value = centroid((universe, mu))
except ValueError as e:
    print(f"Error: {e}")
    # Output: "Error: Cannot defuzzify a fuzzy set with no support"
```

**Solution:** Ensure at least one rule fires in your inference system, or handle the exception:

```python
def safe_defuzzify(fuzzyset, default=0.0):
    """Defuzzify with a default value for empty sets."""
    try:
        return centroid(fuzzyset)
    except ValueError:
        return default

# Use with a sensible default
crisp_value = safe_defuzzify(fuzzyset, default=50.0)
```

## Performance Considerations

**Computational Complexity (from fastest to slowest):**

1. **SOM, LOM** - O(n) - Single pass through array
2. **MOM** - O(n) - Single pass plus small average
3. **Centroid** - O(n) - Single pass with multiplications
4. **Bisector** - O(n log n) - Requires cumulative sum and search

**Memory Usage:** All methods use O(n) memory where n is the universe size.

**Recommendations:**
- For real-time systems: Use SOM, LOM, or MOM
- For accuracy: Use Centroid or Bisector
- For prototyping: Start with Centroid (best all-around)

## Integration with Mamdani Inference

The defuzzification module is fully integrated with the Mamdani inference system:

```python
from fuzzy_toolbox import MamdaniInference

# Create inference system
mamdani = MamdaniInference()

# Specify defuzzification method
result = mamdani.inference(
    crisp_inputs=inputs,
    input_mfs=input_mfs,
    rules=rules,
    output_mfs=output_mfs,
    defuzz_method='centroid'  # or 'bisector', 'mom', 'som', 'lom'
)
```

Or manually:

```python
from fuzzy_toolbox.defuzz import defuzz

# Get aggregated output from Mamdani
aggregated = mamdani.aggregate(activated_outputs)

# Apply custom defuzzification
crisp_output = {}
for var_name, fuzzy_set in aggregated.items():
    crisp_output[var_name] = defuzz(fuzzy_set, method='centroid')
```

## Mathematical Properties

### Centroid
- **Continuity:** Output changes smoothly with input
- **Sensitivity:** Sensitive to entire fuzzy set shape
- **Uniqueness:** Always produces a unique value
- **Range:** Output is always within the support of the fuzzy set

### Bisector
- **Symmetry:** For symmetric fuzzy sets, bisector = centroid
- **Uniqueness:** Always produces a unique value
- **Balance:** Equal area on both sides

### MOM, SOM, LOM
- **Discontinuity:** Small changes in fuzzy set can cause jumps
- **Insensitivity:** Only depends on maximum values
- **Efficiency:** Very fast to compute
- **Range:** Output is at a maximum membership point

## Advanced Usage

### Comparing Methods

```python
from fuzzy_toolbox.defuzz import defuzz

methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
results = {}

for method in methods:
    results[method] = defuzz(fuzzyset, method=method)

# Analyze variance
import statistics
mean_val = statistics.mean(results.values())
std_dev = statistics.stdev(results.values())

print(f"Mean: {mean_val:.2f}, Std Dev: {std_dev:.2f}")
```

### Weighted Defuzzification

While not directly supported, you can implement weighted defuzzification:

```python
import numpy as np

def weighted_defuzzify(fuzzysets, weights, method='centroid'):
    """
    Defuzzify multiple fuzzy sets with weights.
    
    Parameters:
        fuzzysets: List of FuzzySet objects
        weights: List of weights (must sum to 1.0)
        method: Defuzzification method
    
    Returns:
        Weighted average of crisp values
    """
    from fuzzy_toolbox.defuzz import defuzz
    
    assert len(fuzzysets) == len(weights)
    assert abs(sum(weights) - 1.0) < 1e-6
    
    crisp_values = [defuzz(fs, method=method) for fs in fuzzysets]
    return sum(w * v for w, v in zip(weights, crisp_values))

# Example: Weight expert opinions
expert1_fs = FuzzySet(...)  # Expert 1's fuzzy output
expert2_fs = FuzzySet(...)  # Expert 2's fuzzy output

weighted_output = weighted_defuzzify(
    [expert1_fs, expert2_fs],
    weights=[0.6, 0.4],  # Expert 1 has more weight
    method='centroid'
)
```

## See Also

- [Mamdani Inference](mamdani_inference.md)
- [Membership Functions](membership_functions.md)
- [FuzzySet Class](fuzzyset.md)
