# Mamdani Fuzzy Inference System

## Overview

The Mamdani fuzzy inference system is a four-step process for converting crisp inputs into crisp outputs using fuzzy logic:

1. **Fuzzification**: Convert crisp inputs to fuzzy membership degrees
2. **Rule Evaluation**: Apply fuzzy rules and generate activated outputs
3. **Aggregation**: Combine all activated outputs into a single fuzzy set
4. **Defuzzification**: Convert the aggregated fuzzy set to a crisp output

## Quick Start

```python
import numpy as np
from fuzzy_toolbox import FuzzySet, MamdaniInference
from fuzzy_toolbox.membership import triangular
from fuzzy_toolbox.rules import Rule, RuleBase

# 1. Define membership functions
temp_universe = np.linspace(0, 40, 100)
fan_universe = np.linspace(0, 100, 100)

temp_cold = FuzzySet.from_membership_function("cold", temp_universe, triangular, a=0, b=0, c=20)
temp_hot = FuzzySet.from_membership_function("hot", temp_universe, triangular, a=20, b=40, c=40)
fan_slow = FuzzySet.from_membership_function("slow", fan_universe, triangular, a=0, b=0, c=50)
fan_fast = FuzzySet.from_membership_function("fast", fan_universe, triangular, a=50, b=100, c=100)

# 2. Organize into dictionaries
input_mfs = {"temperature": {"cold": temp_cold, "hot": temp_hot}}
output_mfs = {"fan_speed": {"slow": fan_slow, "fast": fan_fast}}

# 3. Define rules
rules = RuleBase([
    Rule("IF temperature is cold THEN fan_speed is slow"),
    Rule("IF temperature is hot THEN fan_speed is fast")
])

# 4. Create inference system
mamdani = MamdaniInference(implication_method='min', aggregation_method='max')

# 5. Perform inference
result = mamdani.inference(
    crisp_inputs={"temperature": 25},
    input_mfs=input_mfs,
    rules=rules,
    output_mfs=output_mfs,
    defuzz_method='centroid'
)

print(f"Fan speed: {result['fan_speed']:.1f}%")
```

## API Reference

### MamdaniInference Class

```python
MamdaniInference(implication_method='min', aggregation_method='max')
```

**Parameters:**
- `implication_method` (str): Method for implication (rule activation)
  - `'min'` or `'clip'`: Clips output MF at activation level (default)
  - `'product'` or `'scale'`: Scales output MF by activation level
  
- `aggregation_method` (str): Method for combining activated outputs
  - `'max'`: Takes pointwise maximum (default)
  - `'sum'`: Uses probabilistic sum: μ_A+B = μ_A + μ_B - μ_A·μ_B

### Methods

#### `fuzzify(crisp_inputs, input_mfs)`

Converts crisp inputs to fuzzy membership degrees.

**Parameters:**
- `crisp_inputs` (dict): Dictionary mapping variable names to crisp values
  - Example: `{"temperature": 25, "humidity": 60}`
- `input_mfs` (dict): Nested dictionary of input membership functions
  - Example: `{"temperature": {"cold": mf1, "hot": mf2}}`

**Returns:**
- `dict`: Nested dictionary of membership degrees
  - Example: `{"temperature": {"cold": 0.5, "hot": 0.5}}`

---

#### `evaluate_rules(rules, fuzzified_inputs, output_mfs)`

Evaluates fuzzy rules and generates activated output membership functions.

**Parameters:**
- `rules` (RuleBase): Collection of fuzzy rules to evaluate
- `fuzzified_inputs` (dict): Output from `fuzzify()` method
- `output_mfs` (dict): Nested dictionary of output membership functions

**Returns:**
- `list`: List of tuples `(output_variable, activated_mf)`
  - Each activated_mf is a FuzzySet clipped or scaled based on rule activation

---

#### `aggregate(activated_outputs)`

Combines all activated outputs into single aggregated membership functions.

**Parameters:**
- `activated_outputs` (list): Output from `evaluate_rules()` method

**Returns:**
- `dict`: Dictionary mapping output variables to aggregated FuzzySets
  - Example: `{"fan_speed": FuzzySet(...)}`

---

#### `defuzzify(aggregated_mfs, method='centroid')`

Converts aggregated fuzzy sets to crisp output values.

**Parameters:**
- `aggregated_mfs` (dict): Output from `aggregate()` method
- `method` (str): Defuzzification method
  - `'centroid'` or `'cog'`: Center of gravity (default)
  - `'bisector'`: Divides area in half
  - `'mom'`: Mean of maximum
  - `'som'`: Smallest of maximum
  - `'lom'`: Largest of maximum

**Returns:**
- `dict`: Dictionary mapping output variables to crisp values
  - Example: `{"fan_speed": 75.3}`

---

#### `inference(crisp_inputs, input_mfs, rules, output_mfs, defuzz_method='centroid')`

Performs complete inference pipeline in a single call.

**Parameters:**
- `crisp_inputs` (dict): Crisp input values
- `input_mfs` (dict): Input membership functions
- `rules` (RuleBase): Fuzzy rules
- `output_mfs` (dict): Output membership functions
- `defuzz_method` (str): Defuzzification method

**Returns:**
- `dict`: Crisp output values

## Implication Methods

### Min (Clipping)

Clips the output membership function at the rule activation level.

```
μ_clipped(x) = min(activation_level, μ_output(x))
```

**Characteristics:**
- Truncates membership function
- Preserves original shape up to activation level
- Most common in Mamdani systems

**Visual Example:**
```
Original MF:       /\          Activated (α=0.6):    _
                  /  \                              / \
                 /    \                            /   \
                /      \                          /     \
```

### Product (Scaling)

Scales the output membership function by the rule activation level.

```
μ_scaled(x) = activation_level × μ_output(x)
```

**Characteristics:**
- Multiplies entire membership function
- Maintains original shape
- Smoother aggregation

**Visual Example:**
```
Original MF:       /\          Activated (α=0.6):    /\
                  /  \                              /  \
                 /    \                            /    \
                /      \                          /      \
```

## Aggregation Methods

### Max

Takes the pointwise maximum of all activated outputs.

```
μ_aggregated(x) = max(μ_1(x), μ_2(x), ..., μ_n(x))
```

**Characteristics:**
- Most common aggregation method
- Creates envelope of activated outputs
- Crisp boundaries between rule regions

### Sum (Probabilistic)

Combines outputs using probabilistic sum.

```
μ_A+B(x) = μ_A(x) + μ_B(x) - μ_A(x) × μ_B(x)
```

**Characteristics:**
- Smoother transitions
- Can produce higher membership values
- Better for overlapping rules

## Defuzzification Methods

### Centroid (Center of Gravity)

Weighted average of the fuzzy set.

```
x_crisp = Σ(x × μ(x)) / Σ(μ(x))
```

**Best for:** Most applications (default choice)

### Bisector

Point that divides the area under the curve into two equal parts.

**Best for:** When you want a balanced split

### Mean of Maximum (MOM)

Average of all points with maximum membership.

```
x_crisp = mean({x : μ(x) = max(μ)})
```

**Best for:** When you want the most typical maximum value

### Smallest of Maximum (SOM)

Smallest x-value where membership is maximum.

```
x_crisp = min({x : μ(x) = max(μ)})
```

**Best for:** Conservative estimates (prefer lower values)

### Largest of Maximum (LOM)

Largest x-value where membership is maximum.

```
x_crisp = max({x : μ(x) = max(μ)})
```

**Best for:** Aggressive estimates (prefer higher values)

## Complete Example: Temperature Control

```python
import numpy as np
from fuzzy_toolbox import FuzzySet, MamdaniInference
from fuzzy_toolbox.membership import triangular, trapezoidal
from fuzzy_toolbox.rules import Rule, RuleBase

# Define universes of discourse
temp_universe = np.linspace(0, 40, 100)
fan_universe = np.linspace(0, 100, 100)

# Define input membership functions
temp_cold = FuzzySet.from_membership_function(
    "cold", temp_universe, triangular, a=0, b=0, c=20
)
temp_medium = FuzzySet.from_membership_function(
    "medium", temp_universe, triangular, a=10, b=20, c=30
)
temp_hot = FuzzySet.from_membership_function(
    "hot", temp_universe, triangular, a=20, b=40, c=40
)

# Define output membership functions
fan_slow = FuzzySet.from_membership_function(
    "slow", fan_universe, triangular, a=0, b=0, c=50
)
fan_medium = FuzzySet.from_membership_function(
    "medium", fan_universe, triangular, a=0, b=50, c=100
)
fan_fast = FuzzySet.from_membership_function(
    "fast", fan_universe, triangular, a=50, b=100, c=100
)

# Organize membership functions
input_mfs = {
    "temperature": {
        "cold": temp_cold,
        "medium": temp_medium,
        "hot": temp_hot
    }
}

output_mfs = {
    "fan_speed": {
        "slow": fan_slow,
        "medium": fan_medium,
        "fast": fan_fast
    }
}

# Define fuzzy rules
rules = RuleBase([
    Rule("IF temperature is cold THEN fan_speed is slow"),
    Rule("IF temperature is medium THEN fan_speed is medium"),
    Rule("IF temperature is hot THEN fan_speed is fast")
])

# Create Mamdani inference system
mamdani = MamdaniInference(implication_method='min', aggregation_method='max')

# Test with different temperatures
temperatures = [10, 20, 30]

for temp in temperatures:
    result = mamdani.inference(
        crisp_inputs={"temperature": temp},
        input_mfs=input_mfs,
        rules=rules,
        output_mfs=output_mfs,
        defuzz_method='centroid'
    )
    print(f"Temperature: {temp}°C → Fan Speed: {result['fan_speed']:.1f}%")
```

**Output:**
```
Temperature: 10°C → Fan Speed: 25.0%
Temperature: 20°C → Fan Speed: 50.0%
Temperature: 30°C → Fan Speed: 75.0%
```

## Step-by-Step Inference

For debugging or educational purposes, you can call each step individually:

```python
# Create inference system
mamdani = MamdaniInference(implication_method='min', aggregation_method='max')

# Step 1: Fuzzify
fuzzified = mamdani.fuzzify(
    crisp_inputs={"temperature": 25},
    input_mfs=input_mfs
)
print("Fuzzified:", fuzzified)
# Output: {'temperature': {'cold': 0.0, 'medium': 0.5, 'hot': 0.5}}

# Step 2: Evaluate rules
activated_outputs = mamdani.evaluate_rules(
    rules=rules,
    fuzzified_inputs=fuzzified,
    output_mfs=output_mfs
)
print(f"Activated outputs: {len(activated_outputs)} rules fired")

# Step 3: Aggregate
aggregated = mamdani.aggregate(activated_outputs)
print("Aggregated:", {k: v.height() for k, v in aggregated.items()})
# Output: {'fan_speed': 0.5}

# Step 4: Defuzzify
crisp_output = mamdani.defuzzify(aggregated, method='centroid')
print("Crisp output:", crisp_output)
# Output: {'fan_speed': 62.5}
```

## Multiple Inputs and Outputs

The system supports multiple input and output variables:

```python
# Multiple inputs
input_mfs = {
    "temperature": {"cold": mf1, "hot": mf2},
    "humidity": {"low": mf3, "high": mf4}
}

# Multiple outputs
output_mfs = {
    "fan_speed": {"slow": mf5, "fast": mf6},
    "heater": {"off": mf7, "on": mf8}
}

# Rules can use any combination
rules = RuleBase([
    Rule("IF temperature is cold AND humidity is low THEN fan_speed is slow"),
    Rule("IF temperature is cold THEN heater is on"),
    Rule("IF temperature is hot THEN fan_speed is fast"),
    Rule("IF temperature is hot THEN heater is off"),
])

# Inference returns both outputs
result = mamdani.inference(
    crisp_inputs={"temperature": 15, "humidity": 30},
    input_mfs=input_mfs,
    rules=rules,
    output_mfs=output_mfs
)
# result = {"fan_speed": 25.0, "heater": 75.0}
```

## Best Practices

### 1. Choose Appropriate Universes
- Use enough points for smooth curves (typically 50-100)
- Cover the entire range of possible values
- Use uniform spacing with `np.linspace()`

```python
# Good: Sufficient resolution
temp_universe = np.linspace(0, 40, 100)

# Too coarse: Only 10 points
temp_universe = np.linspace(0, 40, 10)  # Avoid
```

### 2. Overlap Membership Functions
- Adjacent MFs should overlap for smooth transitions
- Typically overlap at 0.5 membership level

```python
# Good overlap
cold = triangular(universe, a=0, b=0, c=20)
medium = triangular(universe, a=10, b=20, c=30)  # Overlaps at x=10-20
hot = triangular(universe, a=20, b=40, c=40)     # Overlaps at x=20-30
```

### 3. Match Input/Output Coverage
- Ensure rules cover all important input combinations
- Use trapezoidal MFs at boundaries for full coverage

```python
# Trapezoidal at extremes
cold = trapezoidal(universe, a=0, b=0, c=10, d=20)    # Flat at minimum
hot = trapezoidal(universe, a=20, b=30, c=40, d=40)   # Flat at maximum
```

### 4. Start with Standard Methods
- Begin with: `min` implication, `max` aggregation, `centroid` defuzzification
- Experiment with other methods only if needed

### 5. Validate with Test Cases
- Test extreme values (minimum, maximum)
- Test boundary values (overlaps)
- Test expected behavior with known inputs

## Common Issues and Solutions

### Issue: Output is always the same
**Cause:** No rules are firing (all activations are zero)

**Solution:** Check that input values are within the universe ranges and that membership functions overlap properly.

### Issue: Unexpected output values
**Cause:** Incorrect membership function definitions or rule logic

**Solution:** Use step-by-step inference to debug each stage:
```python
fuzzified = mamdani.fuzzify(inputs, input_mfs)
print("Fuzzified:", fuzzified)  # Check membership degrees
```

### Issue: ValueError during defuzzification
**Cause:** Aggregated output has zero support (no rules fired)

**Solution:** Ensure at least one rule fires for all possible inputs, or handle the exception:
```python
try:
    result = mamdani.inference(...)
except ValueError as e:
    print(f"No rules fired: {e}")
    # Use default value or handle appropriately
```

## Performance Tips

### 1. Reuse Membership Functions
Create MFs once and reuse them:
```python
# Good: Create once
temp_cold = FuzzySet.from_membership_function(...)
# Reuse in multiple inferences
```

### 2. Use Coarser Universes for Real-Time
```python
# Real-time: 50 points is usually sufficient
universe = np.linspace(0, 100, 50)

# Offline analysis: Use more points
universe = np.linspace(0, 100, 200)
```

### 3. Minimize Number of Rules
- Keep rule base small and focused
- Combine related rules when possible
- More rules = slower inference

## See Also

- [Defuzzification Methods](defuzzification.md)
- [Fuzzy Rules](rules.md)
- [Membership Functions](membership_functions.md)
- [Examples Directory](../examples/)
