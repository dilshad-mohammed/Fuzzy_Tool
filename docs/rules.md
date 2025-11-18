# Fuzzy Rules Module Documentation

## Overview

The `fuzzy_toolbox.rules` module provides a comprehensive framework for creating and evaluating fuzzy IF-THEN rules, supporting both Mamdani and Sugeno fuzzy inference systems.

## Installation

```python
from fuzzy_toolbox import Rule, RuleBase, Operator, RuleType
```

## Quick Start

### Basic Mamdani Rule

```python
# Create a simple rule
rule = Rule("IF speed IS high THEN brake IS strong")

# Evaluate with fuzzified inputs
inputs = {'speed': {'high': 0.8, 'medium': 0.2, 'low': 0.0}}
activation, (var, mf) = rule.evaluate(inputs)

print(f"Activation: {activation}")  # 0.8
print(f"Output: {var} IS {mf}")     # brake IS strong
```

### Sugeno Rule

```python
# Create a Sugeno rule with functional consequent
rule = Rule("IF x IS low THEN y = 0.5*x + 1")

# Evaluate
inputs = {'x': {'low': 0.8, 'high': 0.2}}
input_values = {'x': 4.0}  # Crisp input value
activation, (var, value) = rule.evaluate(inputs, input_values=input_values)

print(f"Activation: {activation}")  # 0.8
print(f"Output: {var} = {value}")   # y = 3.0
```

## Rule Syntax

### Mamdani Rules (Fuzzy Consequents)

```python
# Simple condition
"IF speed IS high THEN brake IS strong"

# AND operator
"IF speed IS high AND distance IS small THEN brake IS emergency"

# OR operator
"IF temp IS hot OR humidity IS high THEN fan IS on"

# NOT operator
"IF NOT pressure IS low THEN valve IS open"

# ELSE clause
"IF temp IS hot THEN fan IS high ELSE fan IS low"

# Complex rule
"IF speed IS high AND distance IS small AND brake IS worn THEN alert IS critical"

# Mixed operators (evaluated left-to-right)
"IF temp IS hot AND humidity IS high OR pressure IS low THEN warning IS on"
```

### Sugeno Rules (Crisp Consequents)

```python
# Constant output
"IF x IS low THEN y = 5"

# Linear function
"IF x IS low THEN y = 0.5*x + 1"

# Multiple variables
"IF x IS low THEN z = 0.3*x + 0.7*y"

# Complex expressions
"IF x IS low THEN y = x**2 + 2*x + 1"
"IF x IS low THEN y = x/2"
```

## Rule Class

### Constructor

```python
Rule(text: str, weight: float = 1.0)
```

**Parameters:**
- `text`: Rule in natural language (IF...THEN format)
- `weight`: Rule importance/confidence [0, 1] (default: 1.0)

**Examples:**

```python
# Default weight
rule1 = Rule("IF speed IS high THEN brake IS strong")

# Custom weight
rule2 = Rule("IF speed IS high THEN brake IS strong", weight=0.7)
```

### Evaluate Method

```python
rule.evaluate(
    inputs: Dict[str, Dict[str, float]],
    t_norm: str = 'min',
    s_norm: str = 'max',
    input_values: Optional[Dict[str, float]] = None
) -> Tuple[float, Tuple[str, Union[str, float]]]
```

**Parameters:**
- `inputs`: Fuzzified inputs `{'var': {'mf': value, ...}, ...}`
- `t_norm`: T-norm for AND - `'min'` or `'product'`
- `s_norm`: S-norm for OR - `'max'` or `'sum'`
- `input_values`: Crisp values for Sugeno rules (required for Sugeno)

**Returns:**
- `activation`: Rule firing strength (float)
- `consequent`: For Mamdani: `(variable, mf_name)`, For Sugeno: `(variable, value)`

**Examples:**

```python
# Mamdani
rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
inputs = {
    'speed': {'high': 0.8, 'medium': 0.2},
    'distance': {'small': 0.6, 'medium': 0.4}
}
activation, (var, mf) = rule.evaluate(inputs, t_norm='min')
# → activation = 0.6, var = 'brake', mf = 'strong'

# Sugeno
rule = Rule("IF x IS low THEN y = 0.5*x + 1")
inputs = {'x': {'low': 0.9}}
activation, (var, value) = rule.evaluate(inputs, input_values={'x': 4.0})
# → activation = 0.9, var = 'y', value = 3.0
```

### Attributes

```python
rule.antecedent          # List[Condition] - input conditions
rule.operators           # List[Operator] - AND/OR operators
rule.consequent          # Consequent - primary output
rule.alternative_consequent  # Optional[Consequent] - ELSE clause
rule.weight              # float - rule weight
rule.rule_type           # RuleType - MAMDANI or SUGENO
rule.original_text       # str - original rule text
```

## RuleBase Class

Manages collections of rules for batch evaluation.

### Constructor

```python
RuleBase(rules: Optional[List[Rule]] = None)
```

### Methods

```python
# Add single rule
rule_base.add_rule(rule)

# Add multiple rules
rule_base.add_rules([rule1, rule2, rule3])

# Evaluate all rules
results = rule_base.evaluate_all(inputs, t_norm='min', s_norm='max', input_values=None)
# Returns: List[Tuple[float, Tuple[str, Union[str, float]]]]

# Access rules
len(rule_base)           # Number of rules
rule_base[0]             # Get rule by index
for rule in rule_base:   # Iterate
    print(rule)
```

### Example

```python
# Create rule base
rb = RuleBase()
rb.add_rule(Rule("IF temp IS cold THEN heater IS high"))
rb.add_rule(Rule("IF temp IS cool THEN heater IS medium"))
rb.add_rule(Rule("IF temp IS warm THEN heater IS low"))

# Evaluate all
inputs = {
    'temp': {'cold': 0.0, 'cool': 0.4, 'warm': 0.6, 'hot': 0.0}
}
results = rb.evaluate_all(inputs)

# Process results
for activation, (var, mf) in results:
    if activation > 0:
        print(f"Activation: {activation:.2f} → {var} IS {mf}")
```

## Operators

### T-Norms (AND)

```python
# Minimum (default)
rule.evaluate(inputs, t_norm='min')
# min(μ_A, μ_B)

# Product
rule.evaluate(inputs, t_norm='product')
# μ_A × μ_B
```

### S-Norms (OR)

```python
# Maximum (default)
rule.evaluate(inputs, s_norm='max')
# max(μ_A, μ_B)

# Algebraic sum
rule.evaluate(inputs, s_norm='sum')
# μ_A + μ_B - μ_A×μ_B
```

### NOT Operator

```python
rule = Rule("IF NOT pressure IS low THEN valve IS open")
# Automatically applies: 1 - μ
```

## Complete Examples

### Example 1: Temperature Control (Mamdani)

```python
from fuzzy_toolbox import Rule, RuleBase

# Create rule base
rb = RuleBase()
rb.add_rule(Rule("IF temp IS cold THEN heater IS high"))
rb.add_rule(Rule("IF temp IS cool THEN heater IS medium"))
rb.add_rule(Rule("IF temp IS warm THEN heater IS low"))
rb.add_rule(Rule("IF temp IS hot THEN heater IS off"))

# Current temperature: 40% cool, 60% warm
inputs = {
    'temp': {
        'cold': 0.0,
        'cool': 0.4,
        'warm': 0.6,
        'hot': 0.0
    }
}

# Evaluate all rules
results = rb.evaluate_all(inputs)

# Display active rules
for i, (activation, (var, mf)) in enumerate(results, 1):
    if activation > 0:
        print(f"Rule {i}: {activation:.2f} → {var} IS {mf}")

# Output:
# Rule 2: 0.40 → heater IS medium
# Rule 3: 0.60 → heater IS low
```

### Example 2: Tip Calculator (Sugeno)

```python
from fuzzy_toolbox import Rule, RuleBase

# Create Sugeno rules
rb = RuleBase()
rb.add_rule(Rule("IF service IS poor THEN tip = 0.10*bill"))
rb.add_rule(Rule("IF service IS good THEN tip = 0.15*bill"))
rb.add_rule(Rule("IF service IS excellent THEN tip = 0.20*bill"))

# Service quality: 70% good, 30% excellent
inputs = {
    'service': {
        'poor': 0.0,
        'good': 0.7,
        'excellent': 0.3
    }
}
input_values = {'bill': 100.0}

# Evaluate
results = rb.evaluate_all(inputs, input_values=input_values)

# Calculate weighted average (Sugeno defuzzification)
total_weight = sum(r[0] for r in results if r[0] > 0)
weighted_sum = sum(r[0] * r[1][1] for r in results if r[0] > 0)
final_tip = weighted_sum / total_weight

print(f"Final tip: ${final_tip:.2f}")
# Output: Final tip: $16.50
```

### Example 3: Autonomous Braking

```python
from fuzzy_toolbox import Rule, RuleBase

# Create rule base
rb = RuleBase()
rb.add_rule(Rule("IF speed IS high AND distance IS small THEN brake IS hard", weight=1.0))
rb.add_rule(Rule("IF speed IS medium AND distance IS small THEN brake IS medium", weight=1.0))
rb.add_rule(Rule("IF NOT road_condition IS dry AND speed IS high THEN brake IS hard", weight=0.9))

# Scenario: High speed, small distance, dry road
inputs = {
    'speed': {'low': 0.0, 'medium': 0.2, 'high': 0.8},
    'distance': {'large': 0.0, 'medium': 0.3, 'small': 0.7},
    'road_condition': {'dry': 0.9, 'wet': 0.1}
}

# Evaluate
results = rb.evaluate_all(inputs)

# Display
for i, (activation, (var, mf)) in enumerate(results, 1):
    if activation > 0.1:
        print(f"Rule {i}: {activation:.3f} → {var} IS {mf}")

# Output:
# Rule 1: 0.700 → brake IS hard
# Rule 2: 0.200 → brake IS medium
```

## Advanced Features

### Weighted Rules

```python
# Important rule (full weight)
rule1 = Rule("IF speed IS high THEN brake IS strong", weight=1.0)

# Less certain rule (reduced weight)
rule2 = Rule("IF speed IS high THEN brake IS strong", weight=0.6)

# Weight scales activation
inputs = {'speed': {'high': 0.8}}
activation1, _ = rule1.evaluate(inputs)  # 0.8
activation2, _ = rule2.evaluate(inputs)  # 0.48
```

### ELSE Clauses

```python
rule = Rule("IF temp IS hot THEN fan IS high ELSE fan IS low")

# Currently, primary consequent is always used
# Extended ELSE logic can be added based on activation thresholds
```

### Mixed Rule Types

```python
rb = RuleBase()
rb.add_rule(Rule("IF x IS low THEN y IS small"))      # Mamdani
rb.add_rule(Rule("IF x IS high THEN z = 0.5*x + 1"))  # Sugeno

# Both types can coexist in same rule base
results = rb.evaluate_all(inputs, input_values=input_values)
```

## Error Handling

```python
# Invalid rule format
try:
    rule = Rule("speed IS high")  # Missing IF/THEN
except ValueError as e:
    print(e)  # "Rule must contain 'IF' and 'THEN' keywords"

# Invalid weight
try:
    rule = Rule("IF x IS a THEN y IS b", weight=1.5)
except ValueError as e:
    print(e)  # "Rule weight must be in [0, 1]"

# Missing input
try:
    rule = Rule("IF speed IS high THEN brake IS strong")
    rule.evaluate({'distance': {'small': 0.5}})
except KeyError as e:
    print(e)  # "Variable 'speed' not found in inputs"

# Sugeno without input_values
try:
    rule = Rule("IF x IS low THEN y = 0.5*x + 1")
    rule.evaluate({'x': {'low': 0.8}})  # Missing input_values
except ValueError as e:
    print(e)  # "input_values required for Sugeno-type rules"
```

## Testing

The module includes 58 comprehensive tests covering:
- Rule parsing (simple, complex, operators)
- Consequent types (Mamdani, Sugeno)
- Evaluation (t-norms, s-norms, NOT)
- Rule weighting
- RuleBase operations
- Error handling
- Edge cases

Run tests:
```bash
pytest tests/test_rules.py -v
```

## Performance Tips

1. **Batch evaluation**: Use `RuleBase.evaluate_all()` instead of individual evaluations
2. **T-norm selection**: `'min'` is faster than `'product'` for AND
3. **Input preparation**: Pre-compute fuzzified inputs once, reuse for multiple rules
4. **Rule ordering**: Place most likely rules first in RuleBase for early exits

## Next Steps

The rules module provides the foundation for:
- **Fuzzy Inference Engines**: Mamdani and Sugeno controllers
- **Defuzzification**: Centroid, bisector, mean of maximum methods
- **Control Systems**: Complete fuzzy logic controllers
- **Expert Systems**: Rule-based reasoning systems

## API Reference

### Classes

- **Rule**: Fuzzy IF-THEN rule with parsing and evaluation
- **RuleBase**: Collection of rules for batch evaluation
- **Condition**: Individual fuzzy condition (antecedent clause)
- **Consequent**: Rule output (Mamdani or Sugeno)

### Enums

- **Operator**: `AND`, `OR`, `NOT`
- **RuleType**: `MAMDANI`, `SUGENO`

### Type Signatures

```python
Rule(text: str, weight: float = 1.0) -> Rule

Rule.evaluate(
    inputs: Dict[str, Dict[str, float]],
    t_norm: str = 'min',
    s_norm: str = 'max',
    input_values: Optional[Dict[str, float]] = None
) -> Tuple[float, Tuple[str, Union[str, float]]]

RuleBase.evaluate_all(
    inputs: Dict[str, Dict[str, float]],
    t_norm: str = 'min',
    s_norm: str = 'max',
    input_values: Optional[Dict[str, float]] = None
) -> List[Tuple[float, Tuple[str, Union[str, float]]]]
```

## License

Part of the Fuzzy Logic Toolbox - MIT License

## Author

Fuzzy Logic Toolbox Team
Date: November 15, 2025
