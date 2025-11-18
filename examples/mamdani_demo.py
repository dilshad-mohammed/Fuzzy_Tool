"""
Mamdani Fuzzy Inference System Demonstration

This script demonstrates the complete Mamdani fuzzy inference pipeline
with practical examples including temperature control and tipping systems.
"""

import sys
from pathlib import Path

# Add parent directory to path to import fuzzy_toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from fuzzy_toolbox import FuzzySet, MamdaniInference, defuzz
from fuzzy_toolbox.membership import triangular, trapezoidal
from fuzzy_toolbox.rules import Rule, RuleBase


def temperature_control_example():
    """
    Temperature Control System
    --------------------------
    Inputs:
      - Temperature: 0-40°C (cold, medium, hot)
      - Humidity: 0-100% (dry, normal, humid)
    
    Output:
      - Fan Speed: 0-100% (slow, medium, fast)
    
    Rules:
      1. IF temp is cold AND humidity is dry THEN fan is slow
      2. IF temp is medium THEN fan is medium
      3. IF temp is hot OR humidity is humid THEN fan is fast
    """
    print("=" * 60)
    print("EXAMPLE 1: Temperature Control System")
    print("=" * 60)
    
    # Define universes
    temp_universe = np.linspace(0, 40, 100)
    humidity_universe = np.linspace(0, 100, 100)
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
    
    humidity_dry = FuzzySet.from_membership_function(
        "dry", humidity_universe, trapezoidal, a=0, b=0, c=30, d=50
    )
    humidity_normal = FuzzySet.from_membership_function(
        "normal", humidity_universe, triangular, a=30, b=50, c=70
    )
    humidity_humid = FuzzySet.from_membership_function(
        "humid", humidity_universe, trapezoidal, a=50, b=70, c=100, d=100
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
        "temperature": {"cold": temp_cold, "medium": temp_medium, "hot": temp_hot},
        "humidity": {"dry": humidity_dry, "normal": humidity_normal, "humid": humidity_humid}
    }
    
    output_mfs = {
        "fan_speed": {"slow": fan_slow, "medium": fan_medium, "fast": fan_fast}
    }
    
    # Define rules
    rules = RuleBase([
        Rule("IF temperature is cold AND humidity is dry THEN fan_speed is slow"),
        Rule("IF temperature is medium THEN fan_speed is medium"),
        Rule("IF temperature is hot OR humidity is humid THEN fan_speed is fast")
    ])
    
    # Create Mamdani inference system with clipping (min) implication
    mamdani = MamdaniInference(implication_method='min', aggregation_method='max')
    
    # Test scenarios
    scenarios = [
        {"temperature": 15, "humidity": 30, "description": "Cool and dry"},
        {"temperature": 25, "humidity": 50, "description": "Moderate conditions"},
        {"temperature": 35, "humidity": 80, "description": "Hot and humid"},
        {"temperature": 10, "humidity": 80, "description": "Cold but humid"}
    ]
    
    print("\nTesting scenarios with Mamdani inference (clipping):")
    print("-" * 60)
    
    for scenario in scenarios:
        crisp_inputs = {k: v for k, v in scenario.items() if k != "description"}
        result = mamdani.inference(crisp_inputs, input_mfs, rules, output_mfs, defuzz_method='centroid')
        
        print(f"\n{scenario['description']}:")
        print(f"  Input: Temp = {scenario['temperature']}°C, Humidity = {scenario['humidity']}%")
        print(f"  Output: Fan Speed = {result['fan_speed']:.1f}%")


def tipping_system_example():
    """
    Restaurant Tipping System
    -------------------------
    Inputs:
      - Service Quality: 0-10 (poor, good, excellent)
      - Food Quality: 0-10 (bad, decent, delicious)
    
    Output:
      - Tip Percentage: 0-30% (low, medium, high)
    
    Rules:
      1. IF service is poor OR food is bad THEN tip is low
      2. IF service is good THEN tip is medium
      3. IF service is excellent AND food is delicious THEN tip is high
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 2: Restaurant Tipping System")
    print("=" * 60)
    
    # Define universes
    service_universe = np.linspace(0, 10, 100)
    food_universe = np.linspace(0, 10, 100)
    tip_universe = np.linspace(0, 30, 100)
    
    # Define input membership functions
    service_poor = FuzzySet.from_membership_function(
        "poor", service_universe, trapezoidal, a=0, b=0, c=2, d=5
    )
    service_good = FuzzySet.from_membership_function(
        "good", service_universe, triangular, a=2, b=5, c=8
    )
    service_excellent = FuzzySet.from_membership_function(
        "excellent", service_universe, trapezoidal, a=5, b=8, c=10, d=10
    )
    
    food_bad = FuzzySet.from_membership_function(
        "bad", food_universe, trapezoidal, a=0, b=0, c=3, d=6
    )
    food_decent = FuzzySet.from_membership_function(
        "decent", food_universe, triangular, a=3, b=5, c=7
    )
    food_delicious = FuzzySet.from_membership_function(
        "delicious", food_universe, trapezoidal, a=5, b=7, c=10, d=10
    )
    
    # Define output membership functions
    tip_low = FuzzySet.from_membership_function(
        "low", tip_universe, triangular, a=0, b=5, c=10
    )
    tip_medium = FuzzySet.from_membership_function(
        "medium", tip_universe, triangular, a=5, b=15, c=25
    )
    tip_high = FuzzySet.from_membership_function(
        "high", tip_universe, triangular, a=20, b=25, c=30
    )
    
    # Organize membership functions
    input_mfs = {
        "service": {"poor": service_poor, "good": service_good, "excellent": service_excellent},
        "food": {"bad": food_bad, "decent": food_decent, "delicious": food_delicious}
    }
    
    output_mfs = {
        "tip": {"low": tip_low, "medium": tip_medium, "high": tip_high}
    }
    
    # Define rules
    rules = RuleBase([
        Rule("IF service is poor OR food is bad THEN tip is low"),
        Rule("IF service is good THEN tip is medium"),
        Rule("IF service is excellent AND food is delicious THEN tip is high")
    ])
    
    # Create Mamdani inference system with product implication
    mamdani = MamdaniInference(implication_method='product', aggregation_method='max')
    
    # Test scenarios
    scenarios = [
        {"service": 2, "food": 3, "description": "Poor service, bad food"},
        {"service": 5, "food": 5, "description": "Good service, decent food"},
        {"service": 9, "food": 9, "description": "Excellent service, delicious food"},
        {"service": 8, "food": 4, "description": "Excellent service, bad food"}
    ]
    
    print("\nTesting scenarios with Mamdani inference (product):")
    print("-" * 60)
    
    for scenario in scenarios:
        crisp_inputs = {k: v for k, v in scenario.items() if k != "description"}
        result = mamdani.inference(crisp_inputs, input_mfs, rules, output_mfs, defuzz_method='centroid')
        
        print(f"\n{scenario['description']}:")
        print(f"  Input: Service = {scenario['service']}/10, Food = {scenario['food']}/10")
        print(f"  Output: Tip = {result['tip']:.1f}%")


def method_comparison_example():
    """
    Comparison of Different Inference Methods
    -----------------------------------------
    Shows how different implication and defuzzification methods
    affect the output for the same input.
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 3: Method Comparison")
    print("=" * 60)
    
    # Simple system: temperature -> fan speed
    temp_universe = np.linspace(0, 40, 100)
    fan_universe = np.linspace(0, 100, 100)
    
    # Simple triangular membership functions
    temp_cold = FuzzySet.from_membership_function(
        "cold", temp_universe, triangular, a=0, b=0, c=20
    )
    temp_hot = FuzzySet.from_membership_function(
        "hot", temp_universe, triangular, a=20, b=40, c=40
    )
    
    fan_slow = FuzzySet.from_membership_function(
        "slow", fan_universe, triangular, a=0, b=0, c=50
    )
    fan_fast = FuzzySet.from_membership_function(
        "fast", fan_universe, triangular, a=50, b=100, c=100
    )
    
    input_mfs = {"temperature": {"cold": temp_cold, "hot": temp_hot}}
    output_mfs = {"fan_speed": {"slow": fan_slow, "fast": fan_fast}}
    
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed is slow"),
        Rule("IF temperature is hot THEN fan_speed is fast")
    ])
    
    # Test with different methods
    test_temp = 25  # Mid-range temperature
    
    print(f"\nInput: Temperature = {test_temp}°C")
    print("-" * 60)
    
    methods_config = [
        {"impl": "min", "agg": "max", "defuzz": "centroid"},
        {"impl": "product", "agg": "max", "defuzz": "centroid"},
        {"impl": "min", "agg": "sum", "defuzz": "centroid"},
        {"impl": "min", "agg": "max", "defuzz": "bisector"},
        {"impl": "min", "agg": "max", "defuzz": "mom"},
    ]
    
    for config in methods_config:
        mamdani = MamdaniInference(
            implication_method=config["impl"],
            aggregation_method=config["agg"]
        )
        
        result = mamdani.inference(
            {"temperature": test_temp},
            input_mfs,
            rules,
            output_mfs,
            defuzz_method=config["defuzz"]
        )
        
        print(f"Implication: {config['impl']:7s} | Aggregation: {config['agg']:4s} | "
              f"Defuzz: {config['defuzz']:9s} -> Fan: {result['fan_speed']:.1f}%")


def step_by_step_example():
    """
    Step-by-Step Mamdani Inference
    ------------------------------
    Demonstrates each step of the inference process individually.
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 4: Step-by-Step Mamdani Inference")
    print("=" * 60)
    
    # Simple system
    temp_universe = np.linspace(0, 40, 50)
    fan_universe = np.linspace(0, 100, 50)
    
    temp_cold = FuzzySet.from_membership_function(
        "cold", temp_universe, triangular, a=0, b=0, c=20
    )
    temp_hot = FuzzySet.from_membership_function(
        "hot", temp_universe, triangular, a=20, b=40, c=40
    )
    
    fan_slow = FuzzySet.from_membership_function(
        "slow", fan_universe, triangular, a=0, b=0, c=50
    )
    fan_fast = FuzzySet.from_membership_function(
        "fast", fan_universe, triangular, a=50, b=100, c=100
    )
    
    input_mfs = {"temperature": {"cold": temp_cold, "hot": temp_hot}}
    output_mfs = {"fan_speed": {"slow": fan_slow, "fast": fan_fast}}
    
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed is slow"),
        Rule("IF temperature is hot THEN fan_speed is fast")
    ])
    
    mamdani = MamdaniInference(implication_method='min', aggregation_method='max')
    
    crisp_input = {"temperature": 25}
    
    print(f"\nInput: Temperature = {crisp_input['temperature']}°C")
    print("-" * 60)
    
    # Step 1: Fuzzification
    print("\n1. FUZZIFICATION")
    fuzzified = mamdani.fuzzify(crisp_input, input_mfs)
    for var, values in fuzzified.items():
        print(f"   {var}:")
        for mf_name, degree in values.items():
            print(f"     - {mf_name}: {degree:.3f}")
    
    # Step 2: Rule Evaluation
    print("\n2. RULE EVALUATION")
    activated_outputs = mamdani.evaluate_rules(rules, fuzzified, output_mfs)
    for i, (output_var, activated_mf) in enumerate(activated_outputs, 1):
        print(f"   Rule {i} -> {output_var}: {activated_mf.name}")
        print(f"            Height: {activated_mf.height():.3f}")
    
    # Step 3: Aggregation
    print("\n3. AGGREGATION")
    aggregated = mamdani.aggregate(activated_outputs)
    for var, agg_mf in aggregated.items():
        print(f"   {var}:")
        print(f"     - Combined MF height: {agg_mf.height():.3f}")
        print(f"     - Support range: [{agg_mf.support()[0]:.1f}, {agg_mf.support()[-1]:.1f}]")
    
    # Step 4: Defuzzification
    print("\n4. DEFUZZIFICATION")
    crisp_output = mamdani.defuzzify(aggregated, method='centroid')
    for var, value in crisp_output.items():
        print(f"   {var}: {value:.1f}")
    
    # Verify with one-step inference
    print("\n5. VERIFICATION (one-step inference)")
    result = mamdani.inference(crisp_input, input_mfs, rules, output_mfs, defuzz_method='centroid')
    for var, value in result.items():
        print(f"   {var}: {value:.1f}")


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "MAMDANI FUZZY INFERENCE DEMO" + " " * 20 + "║")
    print("╚" + "=" * 58 + "╝")
    
    # Run all examples
    temperature_control_example()
    tipping_system_example()
    method_comparison_example()
    step_by_step_example()
    
    print("\n\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    print("\nKey takeaways:")
    print("  • Mamdani inference uses 4 steps: fuzzify → evaluate → aggregate → defuzzify")
    print("  • Implication methods (min/product) affect rule output shapes")
    print("  • Aggregation methods (max/sum) affect how outputs combine")
    print("  • Defuzzification methods affect the final crisp value")
    print("  • Different methods produce different results for the same input")
    print("\n")
