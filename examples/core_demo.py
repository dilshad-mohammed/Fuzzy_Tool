"""
Demonstration of the High-Level Core API

This example shows how to use the simplified high-level API functions
to build and evaluate fuzzy logic systems quickly.
"""

from fuzzy_toolbox import (
    create_universe,
    build_variable,
    evaluate_case,
    create_fuzzy_variable
)


def demo_temperature_control():
    """Simple temperature control system using the high-level API."""
    print("=" * 60)
    print("DEMO 1: Simple Temperature Control (Mamdani)")
    print("=" * 60)
    
    # Create universe and variables in one step
    temp_universe, temp_mfs = create_fuzzy_variable(
        name='temperature',
        min_val=0,
        max_val=40,
        mfs={
            'cold': ('trimf', [0, 0, 20]),
            'medium': ('trimf', [10, 20, 30]),
            'hot': ('trimf', [20, 40, 40])
        }
    )
    
    fan_universe, fan_mfs = create_fuzzy_variable(
        name='fan_speed',
        min_val=0,
        max_val=100,
        mfs={
            'slow': ('trimf', [0, 0, 50]),
            'medium': ('trimf', [25, 50, 75]),
            'fast': ('trimf', [50, 100, 100])
        }
    )
    
    # Define fuzzy rules
    rules = [
        "IF temperature IS cold THEN fan_speed IS slow",
        "IF temperature IS medium THEN fan_speed IS medium",
        "IF temperature IS hot THEN fan_speed IS fast"
    ]
    
    # Test at different temperatures
    test_temperatures = [5, 15, 25, 35]
    
    for temp in test_temperatures:
        result = evaluate_case(
            inputs={'temperature': temp},
            rule_base=rules,
            input_variables={'temperature': temp_mfs},
            output_variables={'fan_speed': fan_mfs},
            engine='mamdani',
            defuzz='centroid'
        )
        print(f"Temperature: {temp:5.1f}°C → Fan Speed: {result['fan_speed']:5.1f}%")
    
    print()


def demo_hvac_system():
    """Multi-input HVAC system with temperature and humidity."""
    print("=" * 60)
    print("DEMO 2: HVAC System with Multiple Inputs (Mamdani)")
    print("=" * 60)
    
    # Temperature input
    _, temp = create_fuzzy_variable('temp', 0, 40, {
        'cold': ('trimf', [0, 5, 15]),
        'comfortable': ('trimf', [10, 20, 30]),
        'hot': ('trimf', [25, 35, 40])
    })
    
    # Humidity input
    _, humidity = create_fuzzy_variable('humidity', 0, 100, {
        'dry': ('trimf', [0, 0, 40]),
        'comfortable': ('trimf', [30, 50, 70]),
        'humid': ('trimf', [60, 100, 100])
    })
    
    # Fan output
    _, fan = create_fuzzy_variable('fan', 0, 100, {
        'off': ('trimf', [0, 0, 20]),
        'low': ('trimf', [10, 30, 50]),
        'medium': ('trimf', [40, 60, 80]),
        'high': ('trimf', [70, 100, 100])
    })
    
    # Heater output
    _, heater = create_fuzzy_variable('heater', 0, 100, {
        'off': ('trimf', [0, 0, 20]),
        'low': ('trimf', [10, 30, 50]),
        'medium': ('trimf', [40, 60, 80]),
        'high': ('trimf', [70, 100, 100])
    })
    
    # Fuzzy rules for HVAC control
    rules = [
        "IF temp IS cold THEN heater IS high",
        "IF temp IS hot THEN fan IS high",
        "IF temp IS comfortable AND humidity IS comfortable THEN fan IS low",
        "IF humidity IS humid THEN fan IS medium",
        "IF humidity IS dry THEN heater IS low"
    ]
    
    # Test scenarios
    scenarios = [
        (10, 30, "Cold and dry"),
        (20, 50, "Comfortable conditions"),
        (35, 80, "Hot and humid"),
        (15, 70, "Cool and humid")
    ]
    
    for temp_val, hum_val, description in scenarios:
        result = evaluate_case(
            inputs={'temp': temp_val, 'humidity': hum_val},
            rule_base=rules,
            input_variables={'temp': temp, 'humidity': humidity},
            output_variables={'fan': fan, 'heater': heater},
            engine='mamdani',
            defuzz='centroid'
        )
        print(f"{description:25s} (T={temp_val}°C, H={hum_val}%)")
        fan_val = result.get('fan', 0)
        heater_val = result.get('heater', 0)
        print(f"  → Fan: {fan_val:5.1f}%, Heater: {heater_val:5.1f}%")
    
    print()


def demo_sugeno_inference():
    """Sugeno inference with linear consequents."""
    print("=" * 60)
    print("DEMO 3: Sugeno Inference with Linear Consequents")
    print("=" * 60)
    
    # Input variable
    _, speed = create_fuzzy_variable('speed', 0, 120, {
        'slow': ('trimf', [0, 0, 60]),
        'medium': ('trimf', [30, 60, 90]),
        'fast': ('trimf', [60, 120, 120])
    })
    
    # Sugeno rules with linear consequents
    rules = [
        "IF speed IS slow THEN fuel_efficiency = 15",
        "IF speed IS medium THEN fuel_efficiency = 0.3*speed",
        "IF speed IS fast THEN fuel_efficiency = -0.2*speed + 30"
    ]
    
    # Test at different speeds
    test_speeds = [20, 40, 60, 80, 100]
    
    for spd in test_speeds:
        result = evaluate_case(
            inputs={'speed': spd},
            rule_base=rules,
            input_variables={'speed': speed},
            output_variables={},  # Sugeno doesn't need output MFs
            engine='sugeno'
        )
        print(f"Speed: {spd:3d} km/h → Fuel Efficiency: {result['fuel_efficiency']:5.2f} km/L")
    
    print()


def demo_different_mf_types():
    """Demonstrate different membership function types."""
    print("=" * 60)
    print("DEMO 4: Different Membership Function Types")
    print("=" * 60)
    
    # Create universe
    universe = create_universe(0, 100, 201)
    
    # Build variable with mixed MF types
    quality = build_variable('quality', universe, {
        'poor': ('trimf', [0, 0, 40]),           # Triangular
        'average': ('trapmf', [30, 45, 55, 70]), # Trapezoidal
        'good': ('gaussmf', [85, 10]),           # Gaussian
        'excellent': ('singleton', [100])         # Singleton
    })
    
    # Also supports custom points
    custom_universe = create_universe(0, 10, 11)
    custom_var = build_variable('custom', custom_universe, {
        'special': ('custom', ([0, 3, 5, 7, 10], [0, 0.5, 1, 0.5, 0]))
    })
    
    print(f"Created quality variable with {len(quality)} membership functions:")
    for name, fs in quality.items():
        print(f"  - {name:12s}: {len(fs.universe)} points, height={fs.height():.2f}")
    
    print(f"\nCreated custom variable with {len(custom_var)} membership function:")
    for name, fs in custom_var.items():
        print(f"  - {name:12s}: {len(fs.universe)} points, height={fs.height():.2f}")
    
    print()


def demo_defuzzification_methods():
    """Compare different defuzzification methods."""
    print("=" * 60)
    print("DEMO 5: Comparing Defuzzification Methods")
    print("=" * 60)
    
    # Simple system
    _, temp = create_fuzzy_variable('temp', 0, 100, {
        'cold': ('trimf', [0, 0, 50]),
        'hot': ('trimf', [50, 100, 100])
    })
    
    _, power = create_fuzzy_variable('power', 0, 100, {
        'low': ('trimf', [0, 0, 50]),
        'high': ('trimf', [50, 100, 100])
    })
    
    rules = [
        "IF temp IS cold THEN power IS high",
        "IF temp IS hot THEN power IS low"
    ]
    
    # Test at midpoint with different defuzzification methods
    test_input = {'temp': 50}
    defuzz_methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
    
    print(f"Input: Temperature = 50°C\n")
    
    for method in defuzz_methods:
        result = evaluate_case(
            inputs=test_input,
            rule_base=rules,
            input_variables={'temp': temp},
            output_variables={'power': power},
            engine='mamdani',
            defuzz=method
        )
        print(f"  {method:10s}: Power = {result['power']:6.2f}%")
    
    print()


def main():
    """Run all demonstrations."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "FUZZY TOOLBOX - HIGH-LEVEL API DEMO" + " " * 13 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    demo_temperature_control()
    demo_hvac_system()
    demo_sugeno_inference()
    demo_different_mf_types()
    demo_defuzzification_methods()
    
    print("=" * 60)
    print("All demonstrations completed successfully!")
    print("=" * 60)
    print()


if __name__ == "__main__":
    main()
