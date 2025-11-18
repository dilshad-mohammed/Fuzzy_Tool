# Membership Functions - Quick Reference

## Overview

The `fuzzy_toolbox.membership` module provides comprehensive fuzzy membership function implementations.

## Available Functions

### 1. Triangular Membership Function
```python
from fuzzy_toolbox.membership import triangular

mu = triangular(x, a, b, c)
```
- **Parameters:**
  - `a`: Left foot (μ = 0)
  - `b`: Peak (μ = 1)
  - `c`: Right foot (μ = 0)
- **Constraints:** a ≤ b ≤ c

### 2. Trapezoidal Membership Function
```python
from fuzzy_toolbox.membership import trapezoidal

mu = trapezoidal(x, a, b, c, d)
```
- **Parameters:**
  - `a`: Left foot (μ = 0)
  - `b`: Left shoulder (μ = 1 starts)
  - `c`: Right shoulder (μ = 1 ends)
  - `d`: Right foot (μ = 0)
- **Constraints:** a ≤ b ≤ c ≤ d

### 3. Gaussian Membership Function
```python
from fuzzy_toolbox.membership import gaussian

mu = gaussian(x, mean, sigma)
```
- **Parameters:**
  - `mean`: Center of the curve (μ = 1)
  - `sigma`: Standard deviation (width control)
- **Constraints:** sigma > 0

### 4. Singleton Membership Function
```python
from fuzzy_toolbox.membership import singleton

mu = singleton(x, location)
```
- **Parameters:**
  - `location`: Point where μ = 1.0
- Returns 1.0 at location, 0.0 elsewhere

### 5. Custom Membership Function
```python
from fuzzy_toolbox.membership import custom_from_points

points = [(x1, mu1), (x2, mu2), ..., (xn, mun)]
mu = custom_from_points(x, points)
```
- **Parameters:**
  - `points`: List of (x, membership) tuples
- Linear interpolation between points
- Values outside range default to 0.0

## Convenience Wrappers

```python
from fuzzy_toolbox.membership import trimf, trapmf, gaussmf

# Equivalent to triangular(x, a, b, c)
mu = trimf(x, (a, b, c))

# Equivalent to trapezoidal(x, a, b, c, d)
mu = trapmf(x, (a, b, c, d))

# Equivalent to gaussian(x, mean, sigma)
mu = gaussmf(x, (mean, sigma))
```

## Usage Examples

### Basic Usage
```python
import numpy as np
from fuzzy_toolbox.membership import triangular, gaussian

# Define input domain
x = np.linspace(0, 10, 100)

# Create triangular membership function
mu_tri = triangular(x, 2, 5, 8)

# Create Gaussian membership function
mu_gauss = gaussian(x, 5.0, 1.5)
```

### Fuzzy Partitioning
```python
import numpy as np
from fuzzy_toolbox.membership import trapezoidal, triangular

x = np.linspace(0, 100, 1000)

# Temperature fuzzy sets
cold = trapezoidal(x, 0, 0, 20, 40)
warm = triangular(x, 20, 50, 80)
hot = trapezoidal(x, 60, 80, 100, 100)
```

### Custom Shapes
```python
import numpy as np
from fuzzy_toolbox.membership import custom_from_points

x = np.linspace(0, 10, 100)

# Define custom shape with control points
points = [
    (0, 0),
    (2, 0.5),
    (4, 0.8),
    (6, 0.3),
    (8, 1.0),
    (10, 0)
]

mu = custom_from_points(x, points)
```

## Return Values

- All functions return **numpy arrays**
- Values are **clipped to [0, 1]**
- Scalar inputs return 1D arrays with single element
- Array inputs return arrays of same shape

## Type Hints

All functions include comprehensive type hints:
```python
def triangular(
    x: Union[float, np.ndarray],
    a: float,
    b: float,
    c: float
) -> np.ndarray:
    ...
```

## Testing

Run the test suite:
```bash
pytest tests/test_membership.py -v
```

36 comprehensive unit tests covering:
- Basic shapes and properties
- Edge cases and degenerate forms
- Parameter validation
- Scalar and array inputs
- Clipping behavior
- Interpolation accuracy

## Visualization

See `examples/membership_demo.py` for a complete visualization example:
```bash
python examples/membership_demo.py
```

This generates plots showing all membership function types.
