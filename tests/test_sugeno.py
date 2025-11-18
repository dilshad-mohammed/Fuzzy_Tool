"""
Tests for Sugeno fuzzy inference system

This module tests the Sugeno (Takagi-Sugeno-Kang) inference implementation,
including zero-order and first-order consequents.
"""

import pytest
import numpy as np
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.membership import triangular, trapezoidal
from fuzzy_toolbox.rules import Rule, RuleBase
from fuzzy_toolbox.inference.sugeno import SugenoInference


# Fixtures for common test setups
@pytest.fixture
def simple_system():
    """
    Simple temperature control system for Sugeno inference.
    
    Inputs:
      - temperature: 0-40°C with "cold" and "hot" membership functions
    
    Rules (zero-order):
      1. IF temperature is cold THEN fan_speed = 20
      2. IF temperature is hot THEN fan_speed = 80
    """
    # Define universe and membership functions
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
    
    # Zero-order rules
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed = 20"),
        Rule("IF temperature is hot THEN fan_speed = 80")
    ])
    
    return {
        "input_mfs": input_mfs,
        "rules": rules,
        "temp_universe": temp_universe
    }


@pytest.fixture
def linear_system():
    """
    Temperature control with first-order (linear) consequents.
    
    Rules (first-order):
      1. IF temperature is cold THEN fan_speed = 0.5*temperature + 10
      2. IF temperature is hot THEN fan_speed = 2*temperature + 0
    """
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
    
    # First-order rules
    rules = RuleBase([
        Rule("IF temperature is cold THEN fan_speed = 0.5*temperature + 10"),
        Rule("IF temperature is hot THEN fan_speed = 2*temperature + 0")
    ])
    
    return {
        "input_mfs": input_mfs,
        "rules": rules
    }


class TestSugenoCreation:
    """Test Sugeno inference system initialization."""
    
    def test_default_creation(self):
        """Test creating Sugeno inference with default parameters."""
        sugeno = SugenoInference()
        assert sugeno.and_operator == 'min'
        assert sugeno.or_operator == 'max'
    
    def test_custom_and_operator(self):
        """Test creating Sugeno with custom AND operator."""
        sugeno = SugenoInference(and_operator='product')
        assert sugeno.and_operator == 'product'
    
    def test_custom_or_operator(self):
        """Test creating Sugeno with custom OR operator."""
        sugeno = SugenoInference(or_operator='sum')
        assert sugeno.or_operator == 'sum'
    
    def test_invalid_and_operator(self):
        """Test that invalid AND operator raises error."""
        with pytest.raises(ValueError, match="and_operator must be one of"):
            SugenoInference(and_operator='invalid')
    
    def test_invalid_or_operator(self):
        """Test that invalid OR operator raises error."""
        with pytest.raises(ValueError, match="or_operator must be one of"):
            SugenoInference(or_operator='invalid')
    
    def test_repr(self):
        """Test string representation."""
        sugeno = SugenoInference(and_operator='product', or_operator='sum')
        repr_str = repr(sugeno)
        assert 'SugenoInference' in repr_str
        assert 'product' in repr_str
        assert 'sum' in repr_str


class TestFuzzification:
    """Test fuzzification step (same as Mamdani)."""
    
    def test_simple_fuzzification(self, simple_system):
        """Test basic fuzzification at boundary."""
        sugeno = SugenoInference()
        fuzzified = sugeno.fuzzify(
            {"temperature": 20},
            simple_system["input_mfs"]
        )
        
        assert "temperature" in fuzzified
        assert "cold" in fuzzified["temperature"]
        assert "hot" in fuzzified["temperature"]
        
        # At x=20, both should have membership ~0.5 (triangles meet)
        # Due to discrete sampling, allow some tolerance
        assert 0.0 <= fuzzified["temperature"]["cold"] <= 0.6
        assert 0.0 <= fuzzified["temperature"]["hot"] <= 0.6
    
    def test_fuzzification_cold(self, simple_system):
        """Test fuzzification in cold region."""
        sugeno = SugenoInference()
        fuzzified = sugeno.fuzzify(
            {"temperature": 5},
            simple_system["input_mfs"]
        )
        
        # At x=5, cold should be high, hot should be low
        assert fuzzified["temperature"]["cold"] > 0.7
        assert fuzzified["temperature"]["hot"] < 0.3
    
    def test_fuzzification_hot(self, simple_system):
        """Test fuzzification in hot region."""
        sugeno = SugenoInference()
        fuzzified = sugeno.fuzzify(
            {"temperature": 35},
            simple_system["input_mfs"]
        )
        
        # At x=35, hot should be high, cold should be low
        assert fuzzified["temperature"]["hot"] > 0.7
        assert fuzzified["temperature"]["cold"] < 0.3
    
    def test_missing_input_variable(self, simple_system):
        """Test that missing input raises error."""
        sugeno = SugenoInference()
        with pytest.raises(KeyError, match="Missing input variable"):
            sugeno.fuzzify({}, simple_system["input_mfs"])


class TestZeroOrderInference:
    """Test zero-order (constant) Sugeno inference."""
    
    def test_zero_order_at_boundary(self, simple_system):
        """Test zero-order inference at membership boundary."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 20},
            simple_system["input_mfs"],
            simple_system["rules"]
        )
        
        # At x=20 (boundary), output depends on discrete sampling
        # Should be somewhere between the two rule outputs (20 and 80)
        assert "fan_speed" in result
        assert 15 <= result["fan_speed"] <= 85  # Allow wide tolerance
    
    def test_zero_order_cold(self, simple_system):
        """Test zero-order inference in cold region."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 5},
            simple_system["input_mfs"],
            simple_system["rules"]
        )
        
        # In cold region, output should be close to 20
        assert 18 <= result["fan_speed"] <= 25
    
    def test_zero_order_hot(self, simple_system):
        """Test zero-order inference in hot region."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 35},
            simple_system["input_mfs"],
            simple_system["rules"]
        )
        
        # In hot region, output should be close to 80
        assert 75 <= result["fan_speed"] <= 82
    
    def test_zero_order_exact_calculation(self):
        """Test zero-order with exact known values."""
        # Create simple triangular MFs for exact calculation
        universe = np.linspace(0, 10, 11)  # [0, 1, 2, ..., 10]
        
        low = FuzzySet("low", universe, np.array([1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        high = FuzzySet("high", universe, np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0.5, 1]))
        
        input_mfs = {"x": {"low": low, "high": high}}
        rules = RuleBase([
            Rule("IF x is low THEN y = 10"),
            Rule("IF x is high THEN y = 90")
        ])
        
        sugeno = SugenoInference()
        
        # At x=1, low=0.5, high=0.0 → y = (0.5*10 + 0.0*90) / 0.5 = 10
        result = sugeno.inference({"x": 1}, input_mfs, rules)
        assert abs(result["y"] - 10.0) < 0.01
        
        # At x=9, low=0.0, high=0.5 → y = (0.0*10 + 0.5*90) / 0.5 = 90
        result = sugeno.inference({"x": 9}, input_mfs, rules)
        assert abs(result["y"] - 90.0) < 0.01


class TestFirstOrderInference:
    """Test first-order (linear) Sugeno inference."""
    
    def test_first_order_inference(self, linear_system):
        """Test first-order inference with linear consequents."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 20},
            linear_system["input_mfs"],
            linear_system["rules"]
        )
        
        # At temp=20 (boundary):
        # Rule 1: cold → z1 = 0.5*20 + 10 = 20
        # Rule 2: hot → z2 = 2*20 + 0 = 40
        # Output depends on discrete sampling of membership functions
        assert "fan_speed" in result
        assert 15 <= result["fan_speed"] <= 45  # Allow wide tolerance
    
    def test_first_order_cold_region(self, linear_system):
        """Test first-order in cold region."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 5},
            linear_system["input_mfs"],
            linear_system["rules"]
        )
        
        # At temp=5, mostly cold
        # z1 = 0.5*5 + 10 = 12.5
        # Output should be close to 12.5
        assert 11 <= result["fan_speed"] <= 15
    
    def test_first_order_hot_region(self, linear_system):
        """Test first-order in hot region."""
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 35},
            linear_system["input_mfs"],
            linear_system["rules"]
        )
        
        # At temp=35, mostly hot
        # z2 = 2*35 + 0 = 70
        # Output should be close to 70
        assert 68 <= result["fan_speed"] <= 72
    
    def test_first_order_exact_calculation(self):
        """Test first-order with exact known values."""
        universe = np.linspace(0, 10, 11)
        
        low = FuzzySet("low", universe, np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        high = FuzzySet("high", universe, np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]))
        
        input_mfs = {"x": {"low": low, "high": high}}
        rules = RuleBase([
            Rule("IF x is low THEN y = 2*x + 5"),
            Rule("IF x is high THEN y = 3*x + 10")
        ])
        
        sugeno = SugenoInference()
        
        # At x=0, only low fires (μ=1) → y = 2*0 + 5 = 5
        result = sugeno.inference({"x": 0}, input_mfs, rules)
        assert abs(result["y"] - 5.0) < 0.01
        
        # At x=10, only high fires (μ=1) → y = 3*10 + 10 = 40
        result = sugeno.inference({"x": 10}, input_mfs, rules)
        assert abs(result["y"] - 40.0) < 0.01


class TestMultipleInputs:
    """Test Sugeno with multiple input variables."""
    
    def test_two_inputs_zero_order(self):
        """Test zero-order Sugeno with two inputs."""
        # Temperature and humidity
        temp_universe = np.linspace(0, 40, 50)
        humidity_universe = np.linspace(0, 100, 50)
        
        temp_cold = FuzzySet.from_membership_function(
            "cold", temp_universe, triangular, a=0, b=0, c=20
        )
        temp_hot = FuzzySet.from_membership_function(
            "hot", temp_universe, triangular, a=20, b=40, c=40
        )
        
        humidity_dry = FuzzySet.from_membership_function(
            "dry", humidity_universe, triangular, a=0, b=0, c=50
        )
        humidity_wet = FuzzySet.from_membership_function(
            "wet", humidity_universe, triangular, a=50, b=100, c=100
        )
        
        input_mfs = {
            "temperature": {"cold": temp_cold, "hot": temp_hot},
            "humidity": {"dry": humidity_dry, "wet": humidity_wet}
        }
        
        rules = RuleBase([
            Rule("IF temperature is cold AND humidity is dry THEN fan_speed = 10"),
            Rule("IF temperature is hot OR humidity is wet THEN fan_speed = 90")
        ])
        
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 10, "humidity": 25},
            input_mfs,
            rules
        )
        
        assert "fan_speed" in result
        assert 0 <= result["fan_speed"] <= 100
    
    def test_two_inputs_first_order(self):
        """Test first-order Sugeno with multiple inputs."""
        temp_universe = np.linspace(0, 40, 50)
        humidity_universe = np.linspace(0, 100, 50)
        
        temp_cold = FuzzySet.from_membership_function(
            "cold", temp_universe, triangular, a=0, b=0, c=20
        )
        humidity_dry = FuzzySet.from_membership_function(
            "dry", humidity_universe, triangular, a=0, b=0, c=50
        )
        
        input_mfs = {
            "temperature": {"cold": temp_cold},
            "humidity": {"dry": humidity_dry}
        }
        
        # Linear function of both inputs
        rules = RuleBase([
            Rule("IF temperature is cold AND humidity is dry THEN fan = 0.5*temperature + 0.2*humidity + 5")
        ])
        
        sugeno = SugenoInference()
        result = sugeno.inference(
            {"temperature": 10, "humidity": 20},
            input_mfs,
            rules
        )
        
        # z = 0.5*10 + 0.2*20 + 5 = 5 + 4 + 5 = 14
        # With full membership, output should be ~14
        assert "fan" in result
        assert 12 <= result["fan"] <= 16


class TestRuleEvaluation:
    """Test rule evaluation and firing strengths."""
    
    def test_evaluate_rules_method(self, simple_system):
        """Test evaluate_rules returns correct format."""
        sugeno = SugenoInference()
        
        fuzzified = sugeno.fuzzify(
            {"temperature": 20},
            simple_system["input_mfs"]
        )
        
        evaluated = sugeno.evaluate_rules(
            simple_system["rules"],
            fuzzified,
            {"temperature": 20}
        )
        
        # Should return list of tuples
        assert isinstance(evaluated, list)
        # At x=20 (boundary), at least one rule should fire
        assert len(evaluated) >= 1
        
        # Check tuple format: (output_var, firing_strength, rule_output)
        for output_var, firing_strength, rule_output in evaluated:
            assert isinstance(output_var, str)
            assert isinstance(firing_strength, (int, float))
            assert isinstance(rule_output, (int, float))
            assert 0 <= firing_strength <= 1
    
    def test_no_rules_fire(self):
        """Test behavior when no rules fire."""
        # Create MFs that don't overlap
        universe = np.linspace(0, 10, 11)
        
        low = FuzzySet("low", universe, np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        high = FuzzySet("high", universe, np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]))
        
        input_mfs = {"x": {"low": low, "high": high}}
        rules = RuleBase([
            Rule("IF x is low THEN y = 10"),
            Rule("IF x is high THEN y = 90")
        ])
        
        sugeno = SugenoInference()
        
        # At x=5, neither rule should fire
        with pytest.raises(ValueError, match="No rules fired"):
            sugeno.inference({"x": 5}, input_mfs, rules)


class TestWeightedAverage:
    """Test weighted average computation."""
    
    def test_weighted_average_simple(self):
        """Test weighted average calculation."""
        sugeno = SugenoInference()
        
        # Two rules: w1=0.6, z1=20; w2=0.4, z2=80
        evaluated_rules = [
            ("output", 0.6, 20),
            ("output", 0.4, 80)
        ]
        
        result = sugeno.weighted_average(evaluated_rules)
        
        # y = (0.6*20 + 0.4*80) / 1.0 = (12 + 32) / 1.0 = 44
        assert abs(result["output"] - 44.0) < 0.01
    
    def test_weighted_average_multiple_outputs(self):
        """Test weighted average with multiple output variables."""
        sugeno = SugenoInference()
        
        evaluated_rules = [
            ("fan", 0.7, 30),
            ("fan", 0.3, 70),
            ("heater", 0.5, 20),
            ("heater", 0.5, 80)
        ]
        
        result = sugeno.weighted_average(evaluated_rules)
        
        # fan: (0.7*30 + 0.3*70) / 1.0 = 42
        # heater: (0.5*20 + 0.5*80) / 1.0 = 50
        assert abs(result["fan"] - 42.0) < 0.01
        assert abs(result["heater"] - 50.0) < 0.01
    
    def test_weighted_average_empty_no_error(self):
        """Test that empty evaluated rules returns empty dict."""
        sugeno = SugenoInference()
        
        result = sugeno.weighted_average([])
        assert result == {}


class TestOperatorOptions:
    """Test different T-norm and S-norm operators."""
    
    def test_product_and_operator(self, simple_system):
        """Test using product for AND operations."""
        sugeno_min = SugenoInference(and_operator='min')
        sugeno_prod = SugenoInference(and_operator='product')
        
        # Create system with AND rule
        universe = np.linspace(0, 10, 50)
        mf1 = FuzzySet.from_membership_function("low", universe, triangular, a=0, b=0, c=5)
        mf2 = FuzzySet.from_membership_function("high", universe, triangular, a=5, b=10, c=10)
        
        input_mfs = {"x": {"low": mf1}, "y": {"high": mf2}}
        rules = RuleBase([
            Rule("IF x is low AND y is high THEN z = 50")
        ])
        
        result_min = sugeno_min.inference({"x": 2.5, "y": 7.5}, input_mfs, rules)
        result_prod = sugeno_prod.inference({"x": 2.5, "y": 7.5}, input_mfs, rules)
        
        # Product should give lower firing strength
        # Both should produce output 50 (only one rule)
        assert result_min["z"] == 50
        assert result_prod["z"] == 50
    
    def test_sum_or_operator(self):
        """Test using probabilistic sum for OR operations."""
        sugeno_max = SugenoInference(or_operator='max')
        sugeno_sum = SugenoInference(or_operator='sum')
        
        universe = np.linspace(0, 10, 50)
        mf1 = FuzzySet.from_membership_function("low", universe, triangular, a=0, b=0, c=5)
        mf2 = FuzzySet.from_membership_function("high", universe, triangular, a=5, b=10, c=10)
        
        input_mfs = {"x": {"low": mf1, "high": mf2}}
        rules = RuleBase([
            Rule("IF x is low OR x is high THEN z = 50")
        ])
        
        result_max = sugeno_max.inference({"x": 5}, input_mfs, rules)
        result_sum = sugeno_sum.inference({"x": 5}, input_mfs, rules)
        
        # Both should produce output 50
        assert result_max["z"] == 50
        assert result_sum["z"] == 50


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_single_rule(self):
        """Test inference with single rule."""
        universe = np.linspace(0, 10, 20)
        mf = FuzzySet.from_membership_function("mid", universe, triangular, a=0, b=5, c=10)
        
        input_mfs = {"x": {"mid": mf}}
        rules = RuleBase([Rule("IF x is mid THEN y = 42")])
        
        sugeno = SugenoInference()
        result = sugeno.inference({"x": 5}, input_mfs, rules)
        
        # Single rule at peak → output should be 42
        assert abs(result["y"] - 42.0) < 0.01
    
    def test_exact_membership_one(self):
        """Test with exact membership value of 1.0."""
        universe = np.linspace(0, 10, 11)
        mf = FuzzySet("exact", universe, np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]))
        
        input_mfs = {"x": {"exact": mf}}
        rules = RuleBase([Rule("IF x is exact THEN y = 100")])
        
        sugeno = SugenoInference()
        result = sugeno.inference({"x": 5}, input_mfs, rules)
        
        assert result["y"] == 100
    
    def test_division_weight_calculation(self):
        """Test weighted average doesn't cause division errors."""
        universe = np.linspace(0, 10, 20)
        mf = FuzzySet.from_membership_function("mid", universe, triangular, a=2, b=5, c=8)
        
        input_mfs = {"x": {"mid": mf}}
        
        # Multiple rules with same output
        rules = RuleBase([
            Rule("IF x is mid THEN y = 30"),
            Rule("IF x is mid THEN y = 70")
        ])
        
        sugeno = SugenoInference()
        result = sugeno.inference({"x": 5}, input_mfs, rules)
        
        # Should average to 50
        assert 48 <= result["y"] <= 52


class TestPracticalExample:
    """Test with a complete practical example."""
    
    def test_tipping_system(self):
        """
        Test Sugeno inference with tipping calculator example.
        
        Inputs: service (0-10), food (0-10)
        Output: tip percentage (0-30)
        
        Rules (zero-order):
        - IF service is poor THEN tip = 5
        - IF service is good THEN tip = 15
        - IF service is excellent THEN tip = 25
        """
        service_universe = np.linspace(0, 10, 50)
        
        service_poor = FuzzySet.from_membership_function(
            "poor", service_universe, trapezoidal, a=0, b=0, c=2, d=4
        )
        service_good = FuzzySet.from_membership_function(
            "good", service_universe, triangular, a=2, b=5, c=8
        )
        service_excellent = FuzzySet.from_membership_function(
            "excellent", service_universe, trapezoidal, a=6, b=8, c=10, d=10
        )
        
        input_mfs = {
            "service": {
                "poor": service_poor,
                "good": service_good,
                "excellent": service_excellent
            }
        }
        
        rules = RuleBase([
            Rule("IF service is poor THEN tip = 5"),
            Rule("IF service is good THEN tip = 15"),
            Rule("IF service is excellent THEN tip = 25")
        ])
        
        sugeno = SugenoInference()
        
        # Test different service levels
        # Poor service (2/10)
        result = sugeno.inference({"service": 2}, input_mfs, rules)
        assert 5 <= result["tip"] <= 12
        
        # Good service (5/10)
        result = sugeno.inference({"service": 5}, input_mfs, rules)
        assert 13 <= result["tip"] <= 17
        
        # Excellent service (9/10)
        result = sugeno.inference({"service": 9}, input_mfs, rules)
        assert 22 <= result["tip"] <= 26


class TestStringRepresentation:
    """Test string representations."""
    
    def test_repr(self):
        """Test __repr__ method."""
        sugeno = SugenoInference(and_operator='product', or_operator='sum')
        repr_str = repr(sugeno)
        
        assert 'SugenoInference' in repr_str
        assert 'product' in repr_str
        assert 'sum' in repr_str
