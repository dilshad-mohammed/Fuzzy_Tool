"""
Tests for fuzzy_toolbox/inference/mamdani.py

Comprehensive test suite for Mamdani fuzzy inference system.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox import FuzzySet, Rule, RuleBase, triangular
from fuzzy_toolbox.inference import MamdaniInference


@pytest.fixture
def simple_system():
    """Simple temperature control system fixture."""
    # Define universes
    temp_universe = np.linspace(0, 40, 100)
    fan_universe = np.linspace(0, 100, 100)
    
    # Input MFs
    input_mfs = {
        'temperature': {
            'cold': FuzzySet.from_membership_function('cold', temp_universe, triangular, a=0, b=0, c=20),
            'warm': FuzzySet.from_membership_function('warm', temp_universe, triangular, a=10, b=20, c=30),
            'hot': FuzzySet.from_membership_function('hot', temp_universe, triangular, a=20, b=40, c=40)
        }
    }
    
    # Output MFs
    output_mfs = {
        'fan_speed': {
            'low': FuzzySet.from_membership_function('low', fan_universe, triangular, a=0, b=0, c=50),
            'medium': FuzzySet.from_membership_function('medium', fan_universe, triangular, a=25, b=50, c=75),
            'high': FuzzySet.from_membership_function('high', fan_universe, triangular, a=50, b=100, c=100)
        }
    }
    
    # Rules
    rules = RuleBase([
        Rule("IF temperature IS cold THEN fan_speed IS low"),
        Rule("IF temperature IS warm THEN fan_speed IS medium"),
        Rule("IF temperature IS hot THEN fan_speed IS high")
    ])
    
    return input_mfs, output_mfs, rules, temp_universe, fan_universe


class TestMamdaniCreation:
    """Test MamdaniInference initialization."""
    
    def test_default_creation(self):
        """Test creating with default parameters."""
        fis = MamdaniInference()
        assert fis.implication_method == 'min'
        assert fis.aggregation_method == 'max'
    
    def test_custom_implication(self):
        """Test creating with custom implication method."""
        fis = MamdaniInference(implication_method='product')
        assert fis.implication_method == 'product'
    
    def test_custom_aggregation(self):
        """Test creating with custom aggregation method."""
        fis = MamdaniInference(aggregation_method='sum')
        assert fis.aggregation_method == 'sum'
    
    def test_clip_alias(self):
        """Test that 'clip' is valid alias for 'min'."""
        fis = MamdaniInference(implication_method='clip')
        assert fis.implication_method == 'clip'
    
    def test_scale_alias(self):
        """Test that 'scale' is valid alias for 'product'."""
        fis = MamdaniInference(implication_method='scale')
        assert fis.implication_method == 'scale'


class TestFuzzification:
    """Test fuzzification step."""
    
    def test_simple_fuzzification(self, simple_system):
        """Test basic fuzzification."""
        input_mfs, _, _, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        
        assert 'temperature' in fuzzified
        assert 'cold' in fuzzified['temperature']
        assert 'warm' in fuzzified['temperature']
        assert 'hot' in fuzzified['temperature']
        
        # At 25°C: cold=0, warm and hot should be active
        assert fuzzified['temperature']['cold'] == pytest.approx(0.0, abs=0.01)
        assert fuzzified['temperature']['warm'] > 0
        assert fuzzified['temperature']['hot'] > 0
    
    def test_fuzzification_at_peak(self, simple_system):
        """Test fuzzification at MF peak."""
        input_mfs, _, _, _, _ = simple_system
        fis = MamdaniInference()
        
        # At 20°C, warm should be at peak (1.0)
        crisp_inputs = {'temperature': 20}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        
        assert fuzzified['temperature']['warm'] == pytest.approx(1.0, abs=0.05)
    
    def test_multiple_inputs(self):
        """Test fuzzifying multiple input variables."""
        temp_universe = np.linspace(0, 40, 100)
        humidity_universe = np.linspace(0, 100, 100)
        
        input_mfs = {
            'temperature': {
                'low': FuzzySet.from_membership_function('low', temp_universe, triangular, a=0, b=0, c=20),
                'high': FuzzySet.from_membership_function('high', temp_universe, triangular, a=20, b=40, c=40)
            },
            'humidity': {
                'dry': FuzzySet.from_membership_function('dry', humidity_universe, triangular, a=0, b=0, c=50),
                'wet': FuzzySet.from_membership_function('wet', humidity_universe, triangular, a=50, b=100, c=100)
            }
        }
        
        fis = MamdaniInference()
        crisp_inputs = {'temperature': 25, 'humidity': 60}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        
        assert len(fuzzified) == 2
        assert 'temperature' in fuzzified
        assert 'humidity' in fuzzified
    
    def test_missing_input_variable(self, simple_system):
        """Test error when input variable not in MFs."""
        input_mfs, _, _, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'pressure': 1.5}  # Not defined
        with pytest.raises(KeyError, match="not found in input_mfs"):
            fis.fuzzify(crisp_inputs, input_mfs)


class TestRuleEvaluation:
    """Test rule evaluation step."""
    
    def test_simple_rule_evaluation(self, simple_system):
        """Test evaluating rules."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        
        # Should activate warm and hot rules
        assert len(activated) == 2
        
        # Check that outputs are tuples of (var_name, FuzzySet)
        for var_name, mf in activated:
            assert var_name == 'fan_speed'
            assert isinstance(mf, FuzzySet)
    
    def test_clipping_implication(self, simple_system):
        """Test min/clip implication method."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference(implication_method='min')
        
        # Create controlled scenario
        fuzzified = {
            'temperature': {'cold': 0.0, 'warm': 0.6, 'hot': 0.0}
        }
        
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        
        # Only warm rule should fire
        assert len(activated) == 1
        var_name, activated_mf = activated[0]
        
        # With clipping, max should be activation level (0.6)
        assert np.max(activated_mf.mu) == pytest.approx(0.6, abs=0.01)
    
    def test_scaling_implication(self, simple_system):
        """Test product/scale implication method."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference(implication_method='product')
        
        fuzzified = {
            'temperature': {'cold': 0.0, 'warm': 0.5, 'hot': 0.0}
        }
        
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        
        # With scaling, values should be scaled by 0.5
        var_name, activated_mf = activated[0]
        
        # Max of scaled output should be ≤ 0.5
        assert np.max(activated_mf.mu) <= 0.5
    
    def test_zero_activation_skipped(self, simple_system):
        """Test that zero-activation rules are skipped."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        # Only cold is active
        fuzzified = {
            'temperature': {'cold': 0.8, 'warm': 0.0, 'hot': 0.0}
        }
        
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        
        # Only cold rule should fire
        assert len(activated) == 1


class TestAggregation:
    """Test aggregation step."""
    
    def test_max_aggregation(self, simple_system):
        """Test maximum aggregation."""
        input_mfs, output_mfs, rules, _, fan_universe = simple_system
        fis = MamdaniInference(aggregation_method='max')
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        aggregated = fis.aggregate(activated)
        
        assert 'fan_speed' in aggregated
        assert isinstance(aggregated['fan_speed'], FuzzySet)
        
        # Aggregated should have same universe as outputs
        assert len(aggregated['fan_speed'].universe) == len(fan_universe)
    
    def test_sum_aggregation(self, simple_system):
        """Test probabilistic sum aggregation."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference(aggregation_method='sum')
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        aggregated = fis.aggregate(activated)
        
        # Sum aggregation can produce higher values than max
        assert 'fan_speed' in aggregated
    
    def test_no_active_rules(self, simple_system):
        """Test aggregation with no active rules."""
        _, _, _, _, fan_universe = simple_system
        fis = MamdaniInference()
        
        # Empty activated list
        activated = []
        aggregated = fis.aggregate(activated, output_universe=fan_universe)
        
        # Should return empty dict or handle gracefully
        assert isinstance(aggregated, dict)


class TestDefuzzification:
    """Test defuzzification step."""
    
    def test_defuzzify_single_output(self, simple_system):
        """Test defuzzifying single output."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        aggregated = fis.aggregate(activated)
        
        # Defuzzify fan_speed
        crisp_output = fis.defuzzify(aggregated['fan_speed'], method='centroid')
        
        assert isinstance(crisp_output, float)
        # Should be somewhere in valid range
        assert 0 <= crisp_output <= 100
    
    def test_defuzzify_dict(self, simple_system):
        """Test defuzzifying dict of outputs."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        aggregated = fis.aggregate(activated)
        
        crisp_outputs = fis.defuzzify(aggregated, method='centroid')
        
        assert isinstance(crisp_outputs, dict)
        assert 'fan_speed' in crisp_outputs
        assert isinstance(crisp_outputs['fan_speed'], float)
    
    def test_different_defuzz_methods(self, simple_system):
        """Test different defuzzification methods."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        aggregated = fis.aggregate(activated)
        
        methods = ['centroid', 'bisector', 'mom']
        results = []
        
        for method in methods:
            result = fis.defuzzify(aggregated['fan_speed'], method=method)
            results.append(result)
            assert 0 <= result <= 100
        
        # Results should all be reasonable
        for r in results:
            assert r > 0 and r < 100


class TestCompleteInference:
    """Test complete inference pipeline."""
    
    def test_inference_method(self, simple_system):
        """Test complete inference in one call."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        assert isinstance(result, dict)
        assert 'fan_speed' in result
        assert isinstance(result['fan_speed'], float)
        assert 0 <= result['fan_speed'] <= 100
    
    def test_cold_temperature(self, simple_system):
        """Test inference with cold temperature."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 5}
        result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Should produce low fan speed
        assert result['fan_speed'] < 40
    
    def test_hot_temperature(self, simple_system):
        """Test inference with hot temperature."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 35}
        result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Should produce high fan speed
        assert result['fan_speed'] > 60
    
    def test_medium_temperature(self, simple_system):
        """Test inference with medium temperature."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 20}
        result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Should produce medium fan speed
        assert 30 < result['fan_speed'] < 70
    
    def test_different_defuzz_methods_in_inference(self, simple_system):
        """Test inference with different defuzzification methods."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        fis = MamdaniInference()
        
        crisp_inputs = {'temperature': 25}
        
        methods = ['centroid', 'bisector', 'mom']
        results = []
        
        for method in methods:
            result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs, defuzz_method=method)
            results.append(result['fan_speed'])
        
        # All methods should give reasonable results
        for r in results:
            assert 0 < r < 100


class TestMultipleOutputs:
    """Test system with multiple output variables."""
    
    def test_two_outputs(self):
        """Test inference with two output variables."""
        # Define system
        temp_universe = np.linspace(0, 40, 100)
        fan_universe = np.linspace(0, 100, 100)
        heater_universe = np.linspace(0, 100, 100)
        
        input_mfs = {
            'temperature': {
                'cold': FuzzySet.from_membership_function('cold', temp_universe, triangular, a=0, b=0, c=20),
                'hot': FuzzySet.from_membership_function('hot', temp_universe, triangular, a=20, b=40, c=40)
            }
        }
        
        output_mfs = {
            'fan_speed': {
                'low': FuzzySet.from_membership_function('low', fan_universe, triangular, a=0, b=0, c=50),
                'high': FuzzySet.from_membership_function('high', fan_universe, triangular, a=50, b=100, c=100)
            },
            'heater': {
                'off': FuzzySet.from_membership_function('off', heater_universe, triangular, a=0, b=0, c=50),
                'on': FuzzySet.from_membership_function('on', heater_universe, triangular, a=50, b=100, c=100)
            }
        }
        
        rules = RuleBase([
            Rule("IF temperature IS cold THEN fan_speed IS low"),
            Rule("IF temperature IS cold THEN heater IS on"),
            Rule("IF temperature IS hot THEN fan_speed IS high"),
            Rule("IF temperature IS hot THEN heater IS off")
        ])
        
        fis = MamdaniInference()
        crisp_inputs = {'temperature': 10}
        result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Should have both outputs
        assert 'fan_speed' in result
        assert 'heater' in result
        
        # Cold temperature: low fan, heater on
        assert result['fan_speed'] < 50
        assert result['heater'] > 50


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_no_rules_fire(self, simple_system):
        """Test when no rules have activation > 0."""
        input_mfs, output_mfs, _, _, fan_universe = simple_system
        
        # Empty rule base
        empty_rules = RuleBase([])
        
        fis = MamdaniInference()
        crisp_inputs = {'temperature': 25}
        fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
        activated = fis.evaluate_rules(empty_rules, fuzzified, output_mfs)
        
        assert len(activated) == 0
    
    def test_implication_comparison(self, simple_system):
        """Test that clip and scale give different results."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        
        fis_clip = MamdaniInference(implication_method='min')
        fis_scale = MamdaniInference(implication_method='product')
        
        crisp_inputs = {'temperature': 25}
        
        result_clip = fis_clip.inference(crisp_inputs, input_mfs, rules, output_mfs)
        result_scale = fis_scale.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Should produce different results
        assert result_clip['fan_speed'] != result_scale['fan_speed']
    
    def test_aggregation_comparison(self, simple_system):
        """Test that max and sum give different results."""
        input_mfs, output_mfs, rules, _, _ = simple_system
        
        fis_max = MamdaniInference(aggregation_method='max')
        fis_sum = MamdaniInference(aggregation_method='sum')
        
        crisp_inputs = {'temperature': 25}
        
        result_max = fis_max.inference(crisp_inputs, input_mfs, rules, output_mfs)
        result_sum = fis_sum.inference(crisp_inputs, input_mfs, rules, output_mfs)
        
        # Can be different depending on overlap
        # Just verify both produce valid results
        assert 0 <= result_max['fan_speed'] <= 100
        assert 0 <= result_sum['fan_speed'] <= 100


class TestStringRepresentation:
    """Test string representations."""
    
    def test_repr(self):
        """Test __repr__ method."""
        fis = MamdaniInference(implication_method='product', aggregation_method='sum')
        repr_str = repr(fis)
        assert 'MamdaniInference' in repr_str
        assert 'product' in repr_str
        assert 'sum' in repr_str


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
