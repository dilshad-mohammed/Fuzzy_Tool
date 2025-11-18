"""
Tests for inference engines (Mamdani and Sugeno)

Tests both Mamdani and Sugeno inference systems with known results,
verifying correctness of fuzzification, rule evaluation, aggregation,
and defuzzification/weighted average.
"""

import pytest
import numpy as np
from fuzzy_toolbox import (
    FuzzySet,
    create_universe,
    build_variable,
    create_fuzzy_variable,
    MamdaniInference,
    SugenoInference,
    triangular,
    trapezoidal
)
from fuzzy_toolbox.rules import Rule, RuleBase


class TestMamdaniInference:
    """Test Mamdani fuzzy inference system."""
    
    def test_simple_mamdani_known_result(self):
        """Test simple Mamdani case with known result."""
        # Create simple system: temperature -> fan
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN fan IS slow"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        rule_base = RuleBase(rules)
        
        # Create inference engine
        mamdani = MamdaniInference()
        
        # Test at temp=0 (fully cold)
        result = mamdani.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rule_base=rule_base,
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        # At temp=0, only "cold" rule fires, so output should be in lower range
        assert 'fan' in result
        assert 0 <= result['fan'] < 30
    
    def test_mamdani_midpoint_blending(self):
        """Test that Mamdani blends rules at midpoint."""
        # At temp=20 (boundary), both rules should fire equally
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN fan IS slow"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        result = mamdani.inference(
            crisp_inputs={'temp': 20},
            input_mfs={'temp': temp},
            rule_base=rule_base,
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        # Result should be around middle
        assert 'fan' in result
        assert 40 < result['fan'] < 60
    
    def test_mamdani_full_hot(self):
        """Test Mamdani at fully hot input."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN fan IS slow"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        result = mamdani.inference(
            crisp_inputs={'temp': 40},
            input_mfs={'temp': temp},
            rule_base=rule_base,
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        # At temp=40, only "hot" rule fires, so output should be in upper range
        assert 'fan' in result
        assert result['fan'] > 70
    
    def test_mamdani_and_operator(self):
        """Test Mamdani with AND in rule."""
        # Two inputs
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        humidity_u = create_universe(0, 100, 101)
        humidity = build_variable('humidity', humidity_u, {
            'low': ('trimf', [0, 0, 50]),
            'high': ('trimf', [50, 100, 100])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        # Rule: IF temp IS hot AND humidity IS high THEN fan IS fast
        rules = [Rule("IF temp IS hot AND humidity IS high THEN fan IS fast")]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        # Both conditions satisfied
        result = mamdani.inference(
            crisp_inputs={'temp': 40, 'humidity': 100},
            input_mfs={'temp': temp, 'humidity': humidity},
            rule_base=rule_base,
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        assert 'fan' in result
        assert result['fan'] > 50  # Should activate "fast"
    
    def test_mamdani_or_operator(self):
        """Test Mamdani with OR in rule."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        humidity_u = create_universe(0, 100, 101)
        humidity = build_variable('humidity', humidity_u, {
            'low': ('trimf', [0, 0, 50]),
            'high': ('trimf', [50, 100, 100])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        # Rule: IF temp IS hot OR humidity IS high THEN fan IS fast
        rules = [Rule("IF temp IS hot OR humidity IS high THEN fan IS fast")]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        # Only one condition satisfied (humidity low, but temp hot)
        result = mamdani.inference(
            crisp_inputs={'temp': 40, 'humidity': 0},
            input_mfs={'temp': temp, 'humidity': humidity},
            rule_base=rule_base,
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        assert 'fan' in result
        assert result['fan'] > 50  # Should still activate due to OR
    
    def test_mamdani_multiple_outputs(self):
        """Test Mamdani with multiple output variables."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        heater_u = create_universe(0, 100, 101)
        heater = build_variable('heater', heater_u, {
            'low': ('trimf', [0, 0, 50]),
            'high': ('trimf', [50, 100, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN heater IS high"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        result = mamdani.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rule_base=rule_base,
            output_mfs={'fan': fan, 'heater': heater},
            defuzz_method='centroid'
        )
        
        # Should have heater output (from cold rule)
        assert 'heater' in result
        assert result['heater'] > 50
    
    def test_mamdani_different_defuzz_methods(self):
        """Test that different defuzz methods give different results."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN fan IS slow"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        rule_base = RuleBase(rules)
        
        mamdani = MamdaniInference()
        
        results = {}
        for method in ['centroid', 'bisector', 'mom', 'som', 'lom']:
            result = mamdani.inference(
                crisp_inputs={'temp': 20},
                input_mfs={'temp': temp},
                rule_base=rule_base,
                output_mfs={'fan': fan},
                defuzz_method=method
            )
            results[method] = result['fan']
        
        # Not all methods should give exactly the same result
        unique_values = len(set(results.values()))
        assert unique_values >= 2  # At least some variation


class TestSugenoInference:
    """Test Sugeno fuzzy inference system."""
    
    def test_sugeno_zero_order_known_result(self):
        """Test Sugeno with zero-order (constant) consequents."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        # Zero-order Sugeno rules
        rules = [
            Rule("IF temp IS cold THEN output = 20"),
            Rule("IF temp IS hot THEN output = 80")
        ]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference()
        
        # At temp=0, only cold rule fires
        result = sugeno.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rules=rule_base
        )
        
        assert 'output' in result
        # Should be close to 20 (cold consequent)
        assert 15 < result['output'] < 25
    
    def test_sugeno_weighted_average(self):
        """Test that Sugeno uses weighted average correctly."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 25, 50]),
            'hot': ('trimf', [50, 75, 100])
        })
        
        rules = [
            Rule("IF temp IS cold THEN output = 20"),
            Rule("IF temp IS hot THEN output = 80")
        ]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference()
        
        # At temp=50, both rules have equal membership (0.0 for these MFs at boundary)
        # Let's test at temp=37.5 where cold has higher membership
        result = sugeno.inference(
            crisp_inputs={'temp': 37.5},
            input_mfs={'temp': temp},
            rules=rule_base
        )
        
        assert 'output' in result
        # Should be weighted toward cold (20) since temp closer to cold peak
        assert result['output'] < 50
    
    def test_sugeno_first_order_linear(self):
        """Test Sugeno with first-order (linear) consequents."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        # First-order rules with linear functions of input
        rules = [
            Rule("IF temp IS cold THEN output = 10"),
            Rule("IF temp IS hot THEN output = 2*temp - 50")
        ]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference()
        
        # At temp=75, hot rule dominates
        result = sugeno.inference(
            crisp_inputs={'temp': 75},
            input_mfs={'temp': temp},
            rules=rule_base
        )
        
        assert 'output' in result
        # Hot rule gives: 2*75 - 50 = 100
        # Should be close to 100 since temp=75 is in hot region
        assert result['output'] > 60
    
    def test_sugeno_multiple_inputs(self):
        """Test Sugeno with multiple input variables."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 20]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        humidity_u = create_universe(0, 100, 101)
        humidity = build_variable('humidity', humidity_u, {
            'low': ('trimf', [0, 0, 50]),
            'high': ('trimf', [50, 100, 100])
        })
        
        # Sugeno rules with multiple inputs
        rules = [
            Rule("IF temp IS cold AND humidity IS low THEN comfort = 40"),
            Rule("IF temp IS hot AND humidity IS high THEN comfort = 10"),
            Rule("IF temp IS cold AND humidity IS high THEN comfort = 30"),
            Rule("IF temp IS hot AND humidity IS low THEN comfort = 60")
        ]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference()
        
        result = sugeno.inference(
            crisp_inputs={'temp': 0, 'humidity': 0},
            input_mfs={'temp': temp, 'humidity': humidity},
            rules=rule_base
        )
        
        assert 'comfort' in result
        # Cold and low should give comfort = 40
        assert 35 < result['comfort'] < 45
    
    def test_sugeno_and_operator_min(self):
        """Test Sugeno AND operator using minimum."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 10, 20]),
            'hot': ('trimf', [20, 30, 40])
        })
        
        humidity_u = create_universe(0, 100, 101)
        humidity = build_variable('humidity', humidity_u, {
            'low': ('trimf', [0, 25, 50]),
            'high': ('trimf', [50, 75, 100])
        })
        
        rules = [Rule("IF temp IS cold AND humidity IS low THEN output = 50")]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference(and_operator='min')
        
        # At temp=10 (μ_cold=1.0) and humidity=25 (μ_low=1.0)
        # AND should use min, giving firing strength = min(1.0, 1.0) = 1.0
        result = sugeno.inference(
            crisp_inputs={'temp': 10, 'humidity': 25},
            input_mfs={'temp': temp, 'humidity': humidity},
            rules=rule_base
        )
        
        assert 'output' in result
        assert result['output'] == pytest.approx(50, abs=1)
    
    def test_sugeno_and_operator_prod(self):
        """Test Sugeno AND operator using product."""
        temp_u = create_universe(0, 40, 41)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 10, 20]),
            'medium': ('trimf', [15, 20, 25])
        })
        
        rules = [Rule("IF temp IS cold AND temp IS medium THEN output = 100")]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference(and_operator='prod')
        
        # At temp=17.5: μ_cold ≈ 0.75, μ_medium ≈ 0.5
        # Product: 0.75 * 0.5 = 0.375
        result = sugeno.inference(
            crisp_inputs={'temp': 17.5},
            input_mfs={'temp': temp},
            rules=rule_base
        )
        
        assert 'output' in result
        # Output should reflect the product strength
        assert result['output'] > 0
    
    def test_sugeno_or_operator_max(self):
        """Test Sugeno OR operator using maximum."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 30]),
            'hot': ('trimf', [70, 100, 100])
        })
        
        rules = [Rule("IF temp IS cold OR temp IS hot THEN output = 50")]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference(or_operator='max')
        
        # At temp=0: μ_cold=1.0, μ_hot=0.0
        # OR should use max: max(1.0, 0.0) = 1.0
        result = sugeno.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rules=rule_base
        )
        
        assert 'output' in result
        assert result['output'] == pytest.approx(50, abs=1)
    
    def test_sugeno_complex_expression(self):
        """Test Sugeno with complex consequent expression."""
        x_u = create_universe(0, 10, 101)
        x = build_variable('x', x_u, {
            'low': ('trimf', [0, 0, 5]),
            'high': ('trimf', [5, 10, 10])
        })
        
        y_u = create_universe(0, 10, 101)
        y = build_variable('y', y_u, {
            'low': ('trimf', [0, 0, 5]),
            'high': ('trimf', [5, 10, 10])
        })
        
        # First-order with multiple variables
        rules = [
            Rule("IF x IS low AND y IS low THEN z = 2*x + 3*y"),
            Rule("IF x IS high OR y IS high THEN z = x + y + 10")
        ]
        rule_base = RuleBase(rules)
        
        sugeno = SugenoInference()
        
        result = sugeno.inference(
            crisp_inputs={'x': 2, 'y': 3},
            input_mfs={'x': x, 'y': y},
            rules=rule_base
        )
        
        assert 'z' in result
        # At x=2, y=3: first rule gives 2*2 + 3*3 = 13
        # Should be close to 13
        assert 10 < result['z'] < 20


class TestInferenceComparison:
    """Compare Mamdani and Sugeno inference."""
    
    def test_similar_results_for_simple_case(self):
        """Test that Mamdani and Sugeno give similar results for comparable systems."""
        # Create same input MFs for both
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        # Mamdani system
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        mamdani_rules = [
            Rule("IF temp IS cold THEN fan IS slow"),
            Rule("IF temp IS hot THEN fan IS fast")
        ]
        
        mamdani = MamdaniInference()
        mamdani_result = mamdani.inference(
            crisp_inputs={'temp': 25},
            input_mfs={'temp': temp},
            rule_base=RuleBase(mamdani_rules),
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        # Sugeno system with similar consequents
        sugeno_rules = [
            Rule("IF temp IS cold THEN fan = 25"),
            Rule("IF temp IS hot THEN fan = 75")
        ]
        
        sugeno = SugenoInference()
        sugeno_result = sugeno.inference(
            crisp_inputs={'temp': 25},
            input_mfs={'temp': temp},
            rules=RuleBase(sugeno_rules)
        )
        
        # Results should be in similar range (both around 25-50)
        assert abs(mamdani_result['fan'] - sugeno_result['fan']) < 30
    
    def test_mamdani_vs_sugeno_extreme_values(self):
        """Test behavior at extreme input values."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        # At temp=0 (extreme cold)
        # Mamdani
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        mamdani = MamdaniInference()
        mamdani_result = mamdani.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rule_base=RuleBase([
                Rule("IF temp IS cold THEN fan IS slow"),
                Rule("IF temp IS hot THEN fan IS fast")
            ]),
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        # Sugeno
        sugeno = SugenoInference()
        sugeno_result = sugeno.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rules=RuleBase([
                Rule("IF temp IS cold THEN fan = 25"),
                Rule("IF temp IS hot THEN fan = 75")
            ])
        )
        
        # Both should give low fan values
        assert mamdani_result['fan'] < 40
        assert sugeno_result['fan'] < 40


class TestInferenceEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_no_rules_fire_sugeno(self):
        """Test Sugeno when no rules fire."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 30]),
            'hot': ('trimf', [70, 100, 100])
        })
        
        rules = [Rule("IF temp IS cold THEN output = 20")]
        
        sugeno = SugenoInference()
        
        # At temp=50, neither cold nor hot has membership
        # This should raise an error
        with pytest.raises(ValueError, match="No rules fired"):
            sugeno.inference(
                crisp_inputs={'temp': 50},
                input_mfs={'temp': temp},
                rules=RuleBase(rules)
            )
    
    def test_single_rule_mamdani(self):
        """Test Mamdani with single rule."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50])
        })
        
        rules = [Rule("IF temp IS cold THEN fan IS slow")]
        
        mamdani = MamdaniInference()
        result = mamdani.inference(
            crisp_inputs={'temp': 0},
            input_mfs={'temp': temp},
            rule_base=RuleBase(rules),
            output_mfs={'fan': fan},
            defuzz_method='centroid'
        )
        
        assert 'fan' in result
        assert result['fan'] >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
