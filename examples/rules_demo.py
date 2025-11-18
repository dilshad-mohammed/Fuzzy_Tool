"""
Fuzzy Rules Demonstration

This script demonstrates the fuzzy rules module with practical examples
of both Mamdani and Sugeno-style fuzzy inference.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox.rules import Rule, RuleBase


def print_header(title):
    """Print a formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def demo_1_basic_mamdani_rules():
    """Demonstrate basic Mamdani rule parsing and evaluation."""
    print_header("Demo 1: Basic Mamdani Rules")
    
    print("\n1. Simple Rule:")
    rule = Rule("IF speed IS high THEN brake IS strong")
    print(f"   Rule: {rule}")
    print(f"   Antecedent: {rule.antecedent}")
    print(f"   Consequent: {rule.consequent}")
    
    print("\n2. Evaluating the rule:")
    inputs = {'speed': {'high': 0.8, 'medium': 0.2, 'low': 0.0}}
    activation, (var, mf) = rule.evaluate(inputs)
    print(f"   Input: speed is 80% high")
    print(f"   Activation: {activation:.2f}")
    print(f"   Output: {var} IS {mf}")
    
    print("\n3. Rule with AND operator:")
    rule2 = Rule("IF speed IS high AND distance IS small THEN brake IS emergency")
    print(f"   Rule: {rule2}")
    
    inputs2 = {
        'speed': {'high': 0.9, 'medium': 0.1},
        'distance': {'small': 0.7, 'medium': 0.3}
    }
    activation2, (var2, mf2) = rule2.evaluate(inputs2)
    print(f"   Input: speed is 90% high, distance is 70% small")
    print(f"   Activation: {activation2:.2f} (min of 0.9 and 0.7)")
    print(f"   Output: {var2} IS {mf2}")


def demo_2_logical_operators():
    """Demonstrate different logical operators."""
    print_header("Demo 2: Logical Operators (AND, OR, NOT)")
    
    print("\n1. AND operator (min t-norm):")
    rule_and = Rule("IF temp IS high AND humidity IS high THEN discomfort IS high")
    inputs_and = {
        'temp': {'high': 0.8, 'medium': 0.2},
        'humidity': {'high': 0.6, 'medium': 0.4}
    }
    activation, _ = rule_and.evaluate(inputs_and, t_norm='min')
    print(f"   temp=0.8 AND humidity=0.6 → {activation:.2f} (min)")
    
    activation_prod, _ = rule_and.evaluate(inputs_and, t_norm='product')
    print(f"   temp=0.8 AND humidity=0.6 → {activation_prod:.2f} (product)")
    
    print("\n2. OR operator (max s-norm):")
    rule_or = Rule("IF temp IS hot OR humidity IS high THEN ac IS on")
    inputs_or = {
        'temp': {'hot': 0.3, 'warm': 0.7},
        'humidity': {'high': 0.9, 'medium': 0.1}
    }
    activation, _ = rule_or.evaluate(inputs_or, s_norm='max')
    print(f"   temp=0.3 OR humidity=0.9 → {activation:.2f} (max)")
    
    activation_sum, _ = rule_or.evaluate(inputs_or, s_norm='sum')
    print(f"   temp=0.3 OR humidity=0.9 → {activation_sum:.2f} (algebraic sum)")
    
    print("\n3. NOT operator:")
    rule_not = Rule("IF NOT pressure IS low THEN valve IS open")
    inputs_not = {'pressure': {'low': 0.3, 'medium': 0.7}}
    activation, _ = rule_not.evaluate(inputs_not)
    print(f"   NOT(pressure=0.3) → {activation:.2f} (1 - 0.3)")


def demo_3_weighted_rules():
    """Demonstrate rule weighting."""
    print_header("Demo 3: Weighted Rules")
    
    print("\nRule weights allow you to assign importance/confidence to rules:")
    
    rule1 = Rule("IF speed IS high THEN brake IS strong", weight=1.0)
    rule2 = Rule("IF speed IS high THEN brake IS strong", weight=0.5)
    
    inputs = {'speed': {'high': 0.8}}
    
    activation1, _ = rule1.evaluate(inputs)
    activation2, _ = rule2.evaluate(inputs)
    
    print(f"   Full weight (1.0): activation = {activation1:.2f}")
    print(f"   Half weight (0.5): activation = {activation2:.2f}")
    print(f"   → Weight scales the activation strength")


def demo_4_mamdani_inference_system():
    """Demonstrate a complete Mamdani inference system."""
    print_header("Demo 4: Complete Mamdani System - Temperature Control")
    
    print("\nRule Base:")
    rb = RuleBase()
    rb.add_rule(Rule("IF temp IS cold THEN heater IS high"))
    rb.add_rule(Rule("IF temp IS cool THEN heater IS medium"))
    rb.add_rule(Rule("IF temp IS warm THEN heater IS low"))
    rb.add_rule(Rule("IF temp IS hot THEN heater IS off"))
    
    for i, rule in enumerate(rb, 1):
        print(f"   R{i}: {rule}")
    
    print("\nScenario: Room temperature is 40% cool, 60% warm")
    inputs = {
        'temp': {
            'cold': 0.0,
            'cool': 0.4,
            'warm': 0.6,
            'hot': 0.0
        }
    }
    
    results = rb.evaluate_all(inputs)
    
    print("\nRule Activations:")
    for i, (activation, (var, mf)) in enumerate(results, 1):
        if activation > 0:
            print(f"   R{i}: {activation:.2f} → {var} IS {mf}")
        else:
            print(f"   R{i}: {activation:.2f} (not active)")
    
    print("\nIn a full Mamdani system, these activations would:")
    print("   1. Clip/scale the output membership functions")
    print("   2. Aggregate all outputs (max or sum)")
    print("   3. Defuzzify to get crisp control value")


def demo_5_sugeno_rules():
    """Demonstrate Sugeno-type rules."""
    print_header("Demo 5: Sugeno-Type Rules")
    
    print("\nSugeno rules have crisp or functional consequents:")
    print("   (Instead of 'THEN y IS high', use 'THEN y = expression')")
    
    print("\n1. Constant output:")
    rule1 = Rule("IF x IS low THEN y = 5")
    print(f"   Rule: {rule1}")
    
    inputs = {'x': {'low': 0.8}}
    input_values = {'x': 3.0}  # Crisp input value
    activation, (var, value) = rule1.evaluate(inputs, input_values=input_values)
    print(f"   Activation: {activation:.2f}")
    print(f"   Output: {var} = {value}")
    
    print("\n2. Linear function:")
    rule2 = Rule("IF x IS low THEN y = 0.5*x + 1")
    print(f"   Rule: {rule2}")
    
    activation, (var, value) = rule2.evaluate(inputs, input_values={'x': 4.0})
    print(f"   When x=4.0: {var} = {value} (0.5*4 + 1)")
    
    print("\n3. Multiple variables:")
    rule3 = Rule("IF x IS low THEN z = 0.3*x + 0.7*y")
    print(f"   Rule: {rule3}")
    
    inputs = {'x': {'low': 0.9}}
    input_values = {'x': 10.0, 'y': 5.0}
    activation, (var, value) = rule3.evaluate(inputs, input_values=input_values)
    print(f"   When x=10, y=5: {var} = {value} (0.3*10 + 0.7*5)")


def demo_6_sugeno_inference_system():
    """Demonstrate a complete Sugeno inference system."""
    print_header("Demo 6: Complete Sugeno System - Tip Calculator")
    
    print("\nRule Base:")
    rb = RuleBase()
    rb.add_rule(Rule("IF service IS poor THEN tip = 0.10*bill"))
    rb.add_rule(Rule("IF service IS good THEN tip = 0.15*bill"))
    rb.add_rule(Rule("IF service IS excellent THEN tip = 0.20*bill"))
    
    for i, rule in enumerate(rb, 1):
        print(f"   R{i}: {rule}")
    
    print("\nScenario: Service is 70% good, 30% excellent")
    print("          Bill = $100")
    
    inputs = {
        'service': {
            'poor': 0.0,
            'good': 0.7,
            'excellent': 0.3
        }
    }
    input_values = {'bill': 100.0}
    
    results = rb.evaluate_all(inputs, input_values=input_values)
    
    print("\nRule Activations:")
    total_weight = 0
    weighted_sum = 0
    
    for i, (activation, (var, value)) in enumerate(results, 1):
        if activation > 0:
            print(f"   R{i}: {activation:.2f} → {var} = ${value:.2f}")
            total_weight += activation
            weighted_sum += activation * value
        else:
            print(f"   R{i}: {activation:.2f} (not active)")
    
    print("\nDefuzzification (weighted average):")
    print(f"   Σ(activation_i × output_i) / Σ(activation_i)")
    print(f"   = (0.7×$15 + 0.3×$20) / (0.7 + 0.3)")
    final_tip = weighted_sum / total_weight
    print(f"   = ${final_tip:.2f}")


def demo_7_complex_rules():
    """Demonstrate complex rules with multiple conditions."""
    print_header("Demo 7: Complex Rules")
    
    print("\n1. Multiple AND operators:")
    rule1 = Rule("IF speed IS high AND distance IS small AND brake IS worn THEN alert IS critical")
    print(f"   {rule1}")
    print(f"   Conditions: {len(rule1.antecedent)}")
    print(f"   Operators: {rule1.operators}")
    
    print("\n2. Mixed AND/OR operators:")
    rule2 = Rule("IF temp IS hot AND humidity IS high OR pressure IS low THEN warning IS on")
    print(f"   {rule2}")
    print(f"   Evaluation: (temp AND humidity) OR pressure")
    
    inputs = {
        'temp': {'hot': 0.6},
        'humidity': {'high': 0.8},
        'pressure': {'low': 0.4}
    }
    activation, _ = rule2.evaluate(inputs)
    print(f"   → min(0.6, 0.8) OR 0.4 = max(0.6, 0.4) = {activation:.2f}")
    
    print("\n3. NOT with AND:")
    rule3 = Rule("IF NOT temp IS cold AND window IS open THEN heater IS off")
    print(f"   {rule3}")
    
    inputs = {
        'temp': {'cold': 0.2},
        'window': {'open': 0.9}
    }
    activation, _ = rule3.evaluate(inputs)
    print(f"   → (NOT 0.2) AND 0.9 = min(0.8, 0.9) = {activation:.2f}")


def demo_8_practical_application():
    """Demonstrate a practical application: Autonomous vehicle braking."""
    print_header("Demo 8: Practical Application - Autonomous Vehicle Braking")
    
    print("\nScenario: Autonomous vehicle approaching an obstacle")
    print("\nInput Variables:")
    print("   - speed: vehicle speed")
    print("   - distance: distance to obstacle")
    print("   - road_condition: wet/dry")
    
    print("\nRule Base:")
    rb = RuleBase()
    rb.add_rule(Rule("IF speed IS low AND distance IS large THEN brake IS none", weight=1.0))
    rb.add_rule(Rule("IF speed IS low AND distance IS medium THEN brake IS light", weight=1.0))
    rb.add_rule(Rule("IF speed IS medium AND distance IS small THEN brake IS medium", weight=1.0))
    rb.add_rule(Rule("IF speed IS high AND distance IS small THEN brake IS hard", weight=1.0))
    rb.add_rule(Rule("IF speed IS high AND distance IS medium THEN brake IS medium", weight=0.8))
    rb.add_rule(Rule("IF NOT road_condition IS dry AND speed IS high THEN brake IS hard", weight=0.9))
    
    for i, rule in enumerate(rb, 1):
        print(f"   R{i}: {rule} (w={rule.weight})")
    
    print("\nTest Case 1: High speed, small distance, dry road")
    inputs1 = {
        'speed': {'low': 0.0, 'medium': 0.2, 'high': 0.8},
        'distance': {'large': 0.0, 'medium': 0.3, 'small': 0.7},
        'road_condition': {'dry': 0.9, 'wet': 0.1}
    }
    
    results1 = rb.evaluate_all(inputs1)
    print("\nActivated Rules:")
    for i, (activation, (var, mf)) in enumerate(results1, 1):
        if activation > 0.1:  # Show only significantly active rules
            print(f"   R{i}: {activation:.3f} → {var} IS {mf}")
    
    print("\nTest Case 2: High speed, medium distance, wet road")
    inputs2 = {
        'speed': {'low': 0.0, 'medium': 0.3, 'high': 0.7},
        'distance': {'large': 0.1, 'medium': 0.8, 'small': 0.2},
        'road_condition': {'dry': 0.2, 'wet': 0.8}
    }
    
    results2 = rb.evaluate_all(inputs2)
    print("\nActivated Rules:")
    for i, (activation, (var, mf)) in enumerate(results2, 1):
        if activation > 0.1:
            print(f"   R{i}: {activation:.3f} → {var} IS {mf}")
    
    print("\nNote: In a complete system, these outputs would be")
    print("      aggregated and defuzzified to determine actual brake pressure.")


def main():
    """Run all demonstrations."""
    print("\n" + "╔" + "="*68 + "╗")
    print("║" + " "*15 + "FUZZY RULES MODULE DEMONSTRATION" + " "*21 + "║")
    print("╚" + "="*68 + "╝")
    
    demo_1_basic_mamdani_rules()
    demo_2_logical_operators()
    demo_3_weighted_rules()
    demo_4_mamdani_inference_system()
    demo_5_sugeno_rules()
    demo_6_sugeno_inference_system()
    demo_7_complex_rules()
    demo_8_practical_application()
    
    print("\n" + "="*70)
    print("  Demonstration Complete!")
    print("="*70)
    print("\nKey Features Demonstrated:")
    print("  ✓ Mamdani rules (fuzzy consequents)")
    print("  ✓ Sugeno rules (crisp/functional consequents)")
    print("  ✓ Logical operators: AND, OR, NOT")
    print("  ✓ Different t-norms and s-norms")
    print("  ✓ Rule weighting")
    print("  ✓ Rule bases with multiple rules")
    print("  ✓ Complex multi-condition rules")
    print("  ✓ Practical applications")
    print("\nNext Steps:")
    print("  → Implement fuzzy inference engines (Mamdani/Sugeno)")
    print("  → Add defuzzification methods")
    print("  → Create complete fuzzy control systems")
    print()


if __name__ == '__main__':
    main()
