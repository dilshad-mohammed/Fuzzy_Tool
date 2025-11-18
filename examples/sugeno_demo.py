"""
Sugeno Fuzzy Inference System Demonstration

This script demonstrates the Sugeno (Takagi-Sugeno-Kang) fuzzy inference method
with both zero-order (constant) and first-order (linear) consequents.
"""

import sys
from pathlib import Path

# Add parent directory to path to import fuzzy_toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.membership import triangular, trapezoidal
from fuzzy_toolbox.rules import Rule, RuleBase
from fuzzy_toolbox.inference.sugeno import SugenoInference


def zero_order_example():
    """
    Zero-Order Sugeno: Temperature Control
    --------------------------------------
    Input: Temperature (0-40°C)
    Output: Fan Speed (0-100%)
    
    Rules with constant consequents:
    1. IF temperature is cold THEN fan_speed = 20
    2. IF temperature is medium THEN fan_speed = 50
    3. IF temperature is hot THEN fan_speed = 80
    
    Output is computed as weighted average:
        y = Σ(w_i * z_i) / Σ(w_i)
    """
    print("=" * 60)
    print("EXAMPLE 1: Zero-Order Sugeno (Constant Consequents)")
    print("=" * 60)
    
    # Define universe and membership functions
    temp_universe = np.linspace(0, 40, 100)
    
    temp_cold = FuzzySet.from_membership_function(
        "cold", temp_universe, triangular, a=0, b=0, c=20
    )
    temp_medium = FuzzySet.from_membership_function(
        "medium", temp_universe, triangular, a=10, b=20, c=30
    )
    temp_hot = FuzzySet.from_membership_function(
        "hot", temp_universe, triangular, a=20, b=40, c=40
    )
    
    input_mfs = {
        "temperature": {
            "cold": temp_cold,
            "medium": temp_medium,
            "hot": temp_hot
        }
    }
    
    # Zero-order rules (constants)
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed = 20"),
        Rule("IF temperature is medium THEN fan_speed = 50"),
        Rule("IF temperature is hot THEN fan_speed = 80")
    ])
    
    # Create Sugeno inference system
    sugeno = SugenoInference()
    
    # Test scenarios
    test_temps = [5, 15, 20, 25, 35]
    
    print("\nTemperature Control System (Zero-Order)")
    print("-" * 60)
    print(f"{'Temperature (°C)':<20} {'Fan Speed (%)':<15} {'Calculation'}")
    print("-" * 60)
    
    for temp in test_temps:
        # Compute output
        result = sugeno.inference(
            {"temperature": temp},
            input_mfs,
            rules
        )
        
        # Show detailed calculation for one example
        if temp == 20:
            # Get fuzzified values
            fuzzified = sugeno.fuzzify({"temperature": temp}, input_mfs)
            
            print(f"\nDetailed calculation for Temperature = {temp}°C:")
            print(f"  Membership degrees:")
            for mf_name, degree in fuzzified["temperature"].items():
                print(f"    - {mf_name}: {degree:.3f}")
            
            print(f"  Rule outputs:")
            print(f"    - Rule 1 (cold -> 20):   w1 = {fuzzified['temperature']['cold']:.3f}")
            print(f"    - Rule 2 (medium -> 50): w2 = {fuzzified['temperature']['medium']:.3f}")
            print(f"    - Rule 3 (hot -> 80):    w3 = {fuzzified['temperature']['hot']:.3f}")
            
            w1 = fuzzified['temperature']['cold']
            w2 = fuzzified['temperature']['medium']
            w3 = fuzzified['temperature']['hot']
            
            numerator = w1 * 20 + w2 * 50 + w3 * 80
            denominator = w1 + w2 + w3
            
            print(f"\n  Weighted average:")
            print(f"    y = ({w1:.3f}x20 + {w2:.3f}x50 + {w3:.3f}x80) / {denominator:.3f}")
            print(f"    y = {numerator:.3f} / {denominator:.3f}")
            print(f"    y = {result['fan_speed']:.1f}%\n")
        
        print(f"{temp:<20} {result['fan_speed']:<15.1f} Weighted avg")


def first_order_example():
    """
    First-Order Sugeno: Adaptive Temperature Control
    ------------------------------------------------
    Input: Temperature (0-40°C)
    Output: Fan Speed (0-100%)
    
    Rules with linear consequents:
    1. IF temperature is cold THEN fan_speed = 0.5*temperature + 10
    2. IF temperature is hot THEN fan_speed = 2*temperature + 0
    
    The output adapts linearly based on temperature within each region.
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 2: First-Order Sugeno (Linear Consequents)")
    print("=" * 60)
    
    # Define membership functions
    temp_universe = np.linspace(0, 40, 100)
    
    temp_cold = FuzzySet.from_membership_function(
        "cold", temp_universe, triangular, a=0, b=0, c=20
    )
    temp_hot = FuzzySet.from_membership_function(
        "hot", temp_universe, triangular, a=20, b=40, c=40
    )
    
    input_mfs = {
        "temperature": {
            "cold": temp_cold,
            "hot": temp_hot
        }
    }
    
    # First-order rules (linear functions)
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed = 0.5*temperature + 10"),
        Rule("IF temperature is hot THEN fan_speed = 2*temperature + 0")
    ])
    
    sugeno = SugenoInference()
    
    print("\nAdaptive Temperature Control (First-Order)")
    print("-" * 60)
    print(f"{'Temperature (°C)':<20} {'Fan Speed (%)':<15} {'Active Rules'}")
    print("-" * 60)
    
    test_temps = [5, 10, 15, 20, 25, 30, 35]
    
    for temp in test_temps:
        result = sugeno.inference(
            {"temperature": temp},
            input_mfs,
            rules
        )
        
        # Determine which region
        fuzzified = sugeno.fuzzify({"temperature": temp}, input_mfs)
        cold_deg = fuzzified["temperature"]["cold"]
        hot_deg = fuzzified["temperature"]["hot"]
        
        if cold_deg > hot_deg:
            active = f"Mostly cold ({cold_deg:.2f})"
        elif hot_deg > cold_deg:
            active = f"Mostly hot ({hot_deg:.2f})"
        else:
            active = f"Equal ({cold_deg:.2f})"
        
        print(f"{temp:<20} {result['fan_speed']:<15.1f} {active}")
        
        # Show detailed calculation for boundary
        if temp == 20:
            print(f"\nDetailed calculation for Temperature = {temp}°C:")
            print(f"  Rule 1 (cold): z1 = 0.5x{temp} + 10 = {0.5*temp + 10:.1f}")
            print(f"  Rule 2 (hot):  z2 = 2x{temp} + 0 = {2*temp + 0:.1f}")
            print(f"  Weighted: y = ({cold_deg:.3f}x{0.5*temp + 10:.1f} + "
                  f"{hot_deg:.3f}x{2*temp + 0:.1f}) / {cold_deg + hot_deg:.3f}")
            print(f"  Result: {result['fan_speed']:.1f}%\n")


def multi_input_example():
    """
    Multi-Input Sugeno: HVAC Control
    ---------------------------------
    Inputs: Temperature (0-40°C), Humidity (0-100%)
    Output: Fan Speed (0-100%)
    
    Zero-order rules considering both inputs:
    1. IF temp is cold AND humidity is low THEN fan_speed = 10
    2. IF temp is cold AND humidity is high THEN fan_speed = 30
    3. IF temp is hot AND humidity is low THEN fan_speed = 60
    4. IF temp is hot AND humidity is high THEN fan_speed = 90
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 3: Multi-Input Sugeno (Temperature + Humidity)")
    print("=" * 60)
    
    # Define universes
    temp_universe = np.linspace(0, 40, 100)
    humidity_universe = np.linspace(0, 100, 100)
    
    # Temperature membership functions
    temp_cold = FuzzySet.from_membership_function(
        "cold", temp_universe, triangular, a=0, b=0, c=20
    )
    temp_hot = FuzzySet.from_membership_function(
        "hot", temp_universe, triangular, a=20, b=40, c=40
    )
    
    # Humidity membership functions
    humidity_low = FuzzySet.from_membership_function(
        "low", humidity_universe, triangular, a=0, b=0, c=50
    )
    humidity_high = FuzzySet.from_membership_function(
        "high", humidity_universe, triangular, a=50, b=100, c=100
    )
    
    input_mfs = {
        "temperature": {"cold": temp_cold, "hot": temp_hot},
        "humidity": {"low": humidity_low, "high": humidity_high}
    }
    
    # Zero-order rules with multiple inputs
    rules = RuleBase([
        Rule("IF temperature is cold AND humidity is low THEN fan_speed = 10"),
        Rule("IF temperature is cold AND humidity is high THEN fan_speed = 30"),
        Rule("IF temperature is hot AND humidity is low THEN fan_speed = 60"),
        Rule("IF temperature is hot AND humidity is high THEN fan_speed = 90")
    ])
    
    sugeno = SugenoInference()
    
    print("\nHVAC System Control")
    print("-" * 60)
    print(f"{'Temp (°C)':<12} {'Humidity (%)':<15} {'Fan Speed (%)':<15} {'Condition'}")
    print("-" * 60)
    
    # Test scenarios
    scenarios = [
        (10, 20, "Cold & Dry"),
        (10, 80, "Cold & Humid"),
        (30, 20, "Hot & Dry"),
        (30, 80, "Hot & Humid"),
        (20, 50, "Moderate")
    ]
    
    for temp, humidity, description in scenarios:
        result = sugeno.inference(
            {"temperature": temp, "humidity": humidity},
            input_mfs,
            rules
        )
        
        print(f"{temp:<12} {humidity:<15} {result['fan_speed']:<15.1f} {description}")


def linear_multi_input_example():
    """
    Multi-Input First-Order Sugeno: Investment Advisor
    --------------------------------------------------
    Inputs: Risk Tolerance (0-10), Market Performance (0-10)
    Output: Investment Percentage (0-100%)
    
    First-order rules:
    1. IF risk is low THEN invest = 2*risk + 5*market + 10
    2. IF risk is high THEN invest = 5*risk + 3*market + 20
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 4: First-Order Multi-Input (Investment Advisor)")
    print("=" * 60)
    
    # Define universes
    risk_universe = np.linspace(0, 10, 50)
    market_universe = np.linspace(0, 10, 50)
    
    # Membership functions
    risk_low = FuzzySet.from_membership_function(
        "low", risk_universe, trapezoidal, a=0, b=0, c=3, d=5
    )
    risk_high = FuzzySet.from_membership_function(
        "high", risk_universe, trapezoidal, a=5, b=7, c=10, d=10
    )
    
    market_poor = FuzzySet.from_membership_function(
        "poor", market_universe, trapezoidal, a=0, b=0, c=3, d=5
    )
    market_good = FuzzySet.from_membership_function(
        "good", market_universe, trapezoidal, a=5, b=7, c=10, d=10
    )
    
    input_mfs = {
        "risk": {"low": risk_low, "high": risk_high},
        "market": {"poor": market_poor, "good": market_good}
    }
    
    # First-order rules
    rules = RuleBase([
        Rule("IF risk is low AND market is poor THEN invest = 2*risk + 5*market + 10"),
        Rule("IF risk is low AND market is good THEN invest = 2*risk + 5*market + 15"),
        Rule("IF risk is high AND market is poor THEN invest = 5*risk + 3*market + 20"),
        Rule("IF risk is high AND market is good THEN invest = 5*risk + 3*market + 25")
    ])
    
    sugeno = SugenoInference()
    
    print("\nInvestment Recommendation System")
    print("-" * 60)
    print(f"{'Risk (0-10)':<15} {'Market (0-10)':<18} {'Invest (%)':<15} {'Profile'}")
    print("-" * 60)
    
    # Test scenarios
    scenarios = [
        (2, 2, "Low risk, poor market"),
        (2, 8, "Low risk, good market"),
        (8, 2, "High risk, poor market"),
        (8, 8, "High risk, good market"),
        (5, 5, "Moderate risk & market")
    ]
    
    for risk, market, description in scenarios:
        result = sugeno.inference(
            {"risk": risk, "market": market},
            input_mfs,
            rules
        )
        
        print(f"{risk:<15} {market:<18} {result['invest']:<15.1f} {description}")


def comparison_sugeno_types():
    """
    Comparison: Zero-Order vs First-Order Sugeno
    --------------------------------------------
    Shows how zero-order and first-order Sugeno differ
    for the same input scenario.
    """
    print("\n\n" + "=" * 60)
    print("EXAMPLE 5: Zero-Order vs First-Order Comparison")
    print("=" * 60)
    
    # Common setup
    universe = np.linspace(0, 10, 100)
    
    low = FuzzySet.from_membership_function(
        "low", universe, triangular, a=0, b=0, c=5
    )
    high = FuzzySet.from_membership_function(
        "high", universe, triangular, a=5, b=10, c=10
    )
    
    input_mfs = {"x": {"low": low, "high": high}}
    
    # Zero-order rules
    rules_zero = RuleBase([
        Rule("IF x is low THEN y = 20"),
        Rule("IF x is high THEN y = 80")
    ])
    
    # First-order rules
    rules_first = RuleBase([
        Rule("IF x is low THEN y = 4*x + 0"),
        Rule("IF x is high THEN y = 8*x + 0")
    ])
    
    sugeno = SugenoInference()
    
    print("\nComparison of Output Methods")
    print("-" * 60)
    print(f"{'Input x':<12} {'Zero-Order y':<18} {'First-Order y':<18} {'Difference'}")
    print("-" * 60)
    
    for x in [0, 2, 5, 7, 10]:
        result_zero = sugeno.inference({"x": x}, input_mfs, rules_zero)
        result_first = sugeno.inference({"x": x}, input_mfs, rules_first)
        
        diff = abs(result_zero["y"] - result_first["y"])
        
        print(f"{x:<12} {result_zero['y']:<18.1f} {result_first['y']:<18.1f} {diff:<.1f}")
    
    print("\nObservations:")
    print("  • Zero-order: Output interpolates between constant values")
    print("  • First-order: Output follows linear trends within fuzzy regions")
    print("  • First-order provides more adaptive behavior")


if __name__ == "__main__":
    print("\n")
    print("=" * 60)
    print("          SUGENO FUZZY INFERENCE DEMO")
    print("=" * 60)
    
    # Run all examples
    zero_order_example()
    first_order_example()
    multi_input_example()
    linear_multi_input_example()
    comparison_sugeno_types()
    
    print("\n\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    print("\nKey takeaways:")
    print("  • Sugeno inference uses functional consequents (not fuzzy sets)")
    print("  • Zero-order: Constant outputs (THEN y = c)")
    print("  • First-order: Linear outputs (THEN y = p1*x1 + p2*x2 + c)")
    print("  • Output computed as weighted average: Σ(w_i * z_i) / Σ(w_i)")
    print("  • First-order provides more adaptive, context-aware control")
    print("  • Computationally efficient (no defuzzification needed)")
    print("\n")
