"""
Tests for High-Level Core API

Tests the convenience functions for creating universes, building variables,
and evaluating fuzzy inference cases.
"""

import pytest
import numpy as np
from fuzzy_toolbox.core import (
    create_universe, build_variable, evaluate_case, create_fuzzy_variable
)
from fuzzy_toolbox import Rule, RuleBase, FuzzySet


class TestCreateUniverse:
    """Test universe of discourse creation."""
    
    def test_basic_universe(self):
        """Test basic universe creation."""
        u = create_universe(0, 100, 101)
        assert len(u) == 101
        assert u[0] == 0
        assert u[-1] == 100
    
    def test_default_points(self):
        """Test default number of points."""
        u = create_universe(0, 10)
        assert len(u) == 100
    
    def test_custom_points(self):
        """Test custom number of points."""
        u = create_universe(0, 1, 50)
        assert len(u) == 50
    
    def test_float_range(self):
        """Test floating point range."""
        u = create_universe(0.0, 1.0, 11)
        np.testing.assert_allclose(u, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 
                                       0.6, 0.7, 0.8, 0.9, 1.0], atol=1e-10)
    
    def test_negative_range(self):
        """Test negative value range."""
        u = create_universe(-10, 10, 21)
        assert u[0] == -10
        assert u[-1] == 10
        assert u[10] == 0
    
    def test_invalid_min_max(self):
        """Test error when min >= max."""
        with pytest.raises(ValueError, match="must be less than"):
            create_universe(10, 5)
    
    def test_invalid_n(self):
        """Test error when n < 2."""
        with pytest.raises(ValueError, match="must be at least 2"):
            create_universe(0, 10, 1)


class TestBuildVariable:
    """Test fuzzy variable construction."""
    
    def test_triangular_mfs(self):
        """Test building variable with triangular MFs."""
        u = create_universe(0, 100, 101)
        var = build_variable('temp', u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        assert 'cold' in var
        assert 'hot' in var
        assert isinstance(var['cold'], FuzzySet)
        assert isinstance(var['hot'], FuzzySet)
        assert var['cold'].name == 'temp_cold'
        assert var['hot'].name == 'temp_hot'
    
    def test_trapezoidal_mfs(self):
        """Test trapezoidal membership functions."""
        u = create_universe(0, 100, 101)
        var = build_variable('speed', u, {
            'slow': ('trapmf', [0, 0, 30, 50]),
            'fast': ('trapmf', [50, 70, 100, 100])
        })
        
        assert len(var) == 2
        # Verify trapezoid shape
        assert var['slow'].mu[0] == 1.0  # Flat at start
        assert var['slow'].mu[50] == 0.0  # Zero at 50
    
    def test_gaussian_mfs(self):
        """Test Gaussian membership functions."""
        u = create_universe(0, 100, 101)
        var = build_variable('distance', u, {
            'near': ('gaussmf', [20, 10]),
            'far': ('gaussmf', [80, 10])
        })
        
        assert len(var) == 2
        # Gaussian should peak at mean
        idx_20 = np.argmin(np.abs(u - 20))
        idx_80 = np.argmin(np.abs(u - 80))
        assert var['near'].mu[idx_20] == pytest.approx(1.0, abs=0.01)
        assert var['far'].mu[idx_80] == pytest.approx(1.0, abs=0.01)
    
    def test_singleton_mf(self):
        """Test singleton membership function."""
        u = create_universe(0, 10, 11)
        var = build_variable('point', u, {
            'five': ('singleton', [5])
        })
        
        assert 'five' in var
        # Should be 1.0 only at location 5
        assert var['five'].mu[5] == 1.0
        assert var['five'].mu[0] == 0.0
        assert var['five'].mu[10] == 0.0
    
    def test_custom_mf(self):
        """Test custom membership function from points."""
        u = create_universe(0, 10, 11)
        var = build_variable('custom', u, {
            'triangle': ('custom', ([0, 5, 10], [0, 1, 0]))
        })
        
        assert 'triangle' in var
        assert var['triangle'].mu[0] == pytest.approx(0.0)
        assert var['triangle'].mu[5] == pytest.approx(1.0)
        assert var['triangle'].mu[10] == pytest.approx(0.0)
    
    def test_mixed_mf_types(self):
        """Test variable with mixed MF types."""
        u = create_universe(0, 100, 101)
        var = build_variable('mixed', u, {
            'tri': ('trimf', [0, 25, 50]),
            'trap': ('trapmf', [40, 50, 60, 70]),
            'gauss': ('gaussmf', [75, 10])
        })
        
        assert len(var) == 3
        assert all(isinstance(v, FuzzySet) for v in var.values())
    
    def test_tuple_params(self):
        """Test that tuple parameters work (not just lists)."""
        u = create_universe(0, 10, 11)
        var = build_variable('test', u, {
            'a': ('trimf', (0, 5, 10))
        })
        assert 'a' in var
    
    def test_type_aliases(self):
        """Test MF type aliases work."""
        u = create_universe(0, 10, 11)
        
        # Test all aliases
        var1 = build_variable('v1', u, {'a': ('triangular', [0, 5, 10])})
        var2 = build_variable('v2', u, {'a': ('trimf', [0, 5, 10])})
        
        # Names should have same suffix
        assert var1['a'].name.endswith('_a')
        assert var2['a'].name.endswith('_a')
    
    def test_empty_mfs_raises_error(self):
        """Test error on empty MF dictionary."""
        u = create_universe(0, 10)
        with pytest.raises(ValueError, match="non-empty"):
            build_variable('empty', u, {})
    
    def test_unknown_mf_type_raises_error(self):
        """Test error on unknown MF type."""
        u = create_universe(0, 10)
        with pytest.raises(ValueError, match="Unknown MF type"):
            build_variable('bad', u, {'a': ('unknown', [1, 2, 3])})
    
    def test_wrong_param_count_raises_error(self):
        """Test error when wrong number of parameters."""
        u = create_universe(0, 10)
        
        # Triangular needs 3, not 2
        with pytest.raises(ValueError, match="3 params"):
            build_variable('bad', u, {'a': ('trimf', [0, 5])})
        
        # Trapezoidal needs 4, not 3
        with pytest.raises(ValueError, match="4 params"):
            build_variable('bad', u, {'a': ('trapmf', [0, 3, 7])})


class TestCreateFuzzyVariable:
    """Test convenience function for complete variable creation."""
    
    def test_basic_creation(self):
        """Test creating universe and variable together."""
        u, var = create_fuzzy_variable('temp', 0, 100, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        assert isinstance(u, np.ndarray)
        assert len(u) == 100  # Default
        assert u[0] == 0
        assert u[-1] == 100
        assert 'cold' in var
        assert 'hot' in var
    
    def test_custom_points(self):
        """Test with custom number of points."""
        u, var = create_fuzzy_variable('temp', 0, 10, {
            'low': ('trimf', [0, 0, 5])
        }, n=50)
        
        assert len(u) == 50
    
    def test_returns_tuple(self):
        """Test that function returns tuple."""
        result = create_fuzzy_variable('x', 0, 1, {
            'a': ('trimf', [0, 0.5, 1])
        })
        
        assert isinstance(result, tuple)
        assert len(result) == 2


class TestEvaluateCase:
    """Test complete fuzzy inference evaluation."""
    
    def test_simple_mamdani_case(self):
        """Test basic Mamdani inference."""
        # Create variables
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temperature', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        # Define rules
        rules = [
            "IF temperature IS cold THEN fan IS slow",
            "IF temperature IS hot THEN fan IS fast"
        ]
        
        # Evaluate at 75 (should be mostly hot -> fast)
        result = evaluate_case(
            inputs={'temperature': 75},
            rule_base=rules,
            input_variables={'temperature': temp},
            output_variables={'fan': fan}
        )
        
        assert 'fan' in result
        assert 50 < result['fan'] < 100  # Should be in upper half
    
    def test_mamdani_with_rule_base_object(self):
        """Test Mamdani with RuleBase object instead of strings."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rb = RuleBase()
        rb.add_rule(Rule("IF temp IS cold THEN fan IS slow"))
        rb.add_rule(Rule("IF temp IS hot THEN fan IS fast"))
        
        result = evaluate_case(
            inputs={'temp': 25},
            rule_base=rb,
            input_variables={'temp': temp},
            output_variables={'fan': fan}
        )
        
        assert 'fan' in result
        assert 0 < result['fan'] < 50  # Should be in lower half
    
    def test_sugeno_zero_order(self):
        """Test Sugeno inference with constant consequents."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 25, 50]),
            'hot': ('trimf', [50, 75, 100])
        })
        
        rules = [
            "IF temp IS cold THEN output = 20",
            "IF temp IS hot THEN output = 80"
        ]
        
        # Test at temp=50: both MFs meet at endpoints
        # At exactly 50, both have 0 membership (triangular endpoints)
        # So test at 37.5 where cold has higher membership
        result = evaluate_case(
            inputs={'temp': 37.5},
            rule_base=rules,
            input_variables={'temp': temp},
            output_variables={},
            engine='sugeno'
        )
        
        assert 'output' in result
        # At 37.5: cold has higher membership than hot
        # Should be weighted toward 20
        assert 20 <= result['output'] < 50
    
    def test_different_defuzz_methods(self):
        """Test different defuzzification methods."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50])
        })
        
        rules = ["IF temp IS cold THEN fan IS slow"]
        
        # Test different defuzz methods
        for method in ['centroid', 'bisector', 'mom', 'som', 'lom']:
            result = evaluate_case(
                inputs={'temp': 25},
                rule_base=rules,
                input_variables={'temp': temp},
                output_variables={'fan': fan},
                defuzz=method
            )
            assert 'fan' in result
            assert 0 <= result['fan'] <= 50
    
    def test_custom_operators(self):
        """Test custom implication and aggregation methods."""
        temp_u = create_universe(0, 100, 101)
        temp = build_variable('temp', temp_u, {
            'cold': ('trimf', [0, 0, 50]),
            'hot': ('trimf', [50, 100, 100])
        })
        
        fan_u = create_universe(0, 100, 101)
        fan = build_variable('fan', fan_u, {
            'slow': ('trimf', [0, 0, 50]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        rules = [
            "IF temp IS cold THEN fan IS slow",
            "IF temp IS hot THEN fan IS fast"
        ]
        
        result = evaluate_case(
            inputs={'temp': 60},
            rule_base=rules,
            input_variables={'temp': temp},
            output_variables={'fan': fan},
            implication_method='product',
            aggregation_method='sum'
        )
        
        assert 'fan' in result
    
    def test_empty_inputs_raises_error(self):
        """Test error on empty inputs."""
        with pytest.raises(ValueError, match="non-empty"):
            evaluate_case({}, [], {}, {})
    
    def test_empty_input_variables_raises_error(self):
        """Test error on empty input variables."""
        with pytest.raises(ValueError, match="non-empty"):
            evaluate_case({'x': 1}, [], {}, {})
    
    def test_invalid_engine_raises_error(self):
        """Test error on invalid engine type."""
        u = create_universe(0, 10)
        v = build_variable('x', u, {'a': ('trimf', [0, 5, 10])})
        
        with pytest.raises(ValueError, match="engine must be"):
            evaluate_case(
                {'x': 5}, [], {'x': v}, {'y': v},
                engine='invalid'
            )
    
    def test_mamdani_without_output_variables_raises_error(self):
        """Test error when Mamdani has no output variables."""
        u = create_universe(0, 10)
        v = build_variable('x', u, {'a': ('trimf', [0, 5, 10])})
        
        with pytest.raises(ValueError, match="requires non-empty output_variables"):
            evaluate_case(
                {'x': 5}, ["IF x IS a THEN y IS b"],
                {'x': v}, {},
                engine='mamdani'
            )


class TestIntegration:
    """Integration tests for complete workflows."""
    
    def test_complete_temperature_control(self):
        """Test complete temperature control system."""
        # Create variables using convenience function
        temp_u, temp = create_fuzzy_variable('temperature', 0, 40, {
            'cold': ('trimf', [0, 0, 20]),
            'medium': ('trimf', [10, 20, 30]),
            'hot': ('trimf', [20, 40, 40])
        })
        
        fan_u, fan = create_fuzzy_variable('fan', 0, 100, {
            'slow': ('trimf', [0, 0, 50]),
            'medium': ('trimf', [25, 50, 75]),
            'fast': ('trimf', [50, 100, 100])
        })
        
        # Define rules
        rules = [
            "IF temperature IS cold THEN fan IS slow",
            "IF temperature IS medium THEN fan IS medium",
            "IF temperature IS hot THEN fan IS fast"
        ]
        
        # Test at different temperatures
        test_cases = [
            (10, 0, 40),     # Cold -> slow
            (20, 30, 70),    # Medium -> medium
            (35, 70, 100)    # Hot -> fast
        ]
        
        for temp_val, min_fan, max_fan in test_cases:
            result = evaluate_case(
                inputs={'temperature': temp_val},
                rule_base=rules,
                input_variables={'temperature': temp},
                output_variables={'fan': fan}
            )
            
            assert min_fan <= result['fan'] <= max_fan, \
                f"At temp={temp_val}, fan={result['fan']:.1f} not in [{min_fan}, {max_fan}]"
    
    def test_multiple_inputs_and_outputs(self):
        """Test system with multiple inputs and outputs."""
        # Temperature and humidity inputs  
        temp_u, temp = create_fuzzy_variable('temp', 0, 40, {
            'cold': ('trimf', [0, 10, 20]),
            'hot': ('trimf', [20, 30, 40])
        })
        
        hum_u, hum = create_fuzzy_variable('humidity', 0, 100, {
            'low': ('trimf', [0, 25, 50]),
            'high': ('trimf', [50, 75, 100])
        })
        
        # Fan and heater outputs
        fan_u, fan = create_fuzzy_variable('fan', 0, 100, {
            'slow': ('trimf', [0, 25, 50]),
            'fast': ('trimf', [50, 75, 100])
        })
        
        heater_u, heater = create_fuzzy_variable('heater', 0, 100, {
            'low': ('trimf', [0, 25, 50]),
            'high': ('trimf', [50, 75, 100])
        })
        
        rules = [
            "IF temp IS hot AND humidity IS high THEN fan IS fast",
            "IF temp IS cold THEN heater IS high",
            "IF humidity IS low THEN fan IS slow"
        ]
        
        result = evaluate_case(
            inputs={'temp': 15, 'humidity': 40},
            rule_base=rules,
            input_variables={'temp': temp, 'humidity': hum},
            output_variables={'fan': fan, 'heater': heater}
        )
        
        assert 'fan' in result
        assert 'heater' in result
        assert isinstance(result['fan'], (int, float))
        assert isinstance(result['heater'], (int, float))
    
    def test_sugeno_first_order(self):
        """Test Sugeno with first-order consequents."""
        temp_u, temp = create_fuzzy_variable('temp', 0, 100, {
            'cold': ('trimf', [0, 25, 50]),
            'hot': ('trimf', [50, 75, 100])
        })
        
        rules = [
            "IF temp IS cold THEN output = 10",
            "IF temp IS hot THEN output = 2*temp - 50"
        ]
        
        # At temp=75: mostly hot
        result = evaluate_case(
            inputs={'temp': 75},
            rule_base=rules,
            input_variables={'temp': temp},
            output_variables={},
            engine='sugeno'
        )
        
        assert 'output' in result
        # Should be closer to hot rule output
        assert 50 < result['output'] <= 100


class TestDocstringExamples:
    """Test that docstring examples work."""
    
    def test_create_universe_examples(self):
        """Test create_universe docstring examples."""
        # Example 1
        temp = create_universe(0, 100, 101)
        assert temp.shape == (101,)
        assert temp[[0, 50, -1]][0] == 0
        assert temp[[0, 50, -1]][1] == 50
        assert temp[[0, 50, -1]][2] == 100
        
        # Example 2
        percent = create_universe(0, 100)
        assert len(percent) == 100
    
    def test_build_variable_examples(self):
        """Test build_variable docstring examples."""
        # Example 1
        temp_univ = create_universe(0, 100, 101)
        temperature = build_variable('temperature', temp_univ, {
            'cold': ('trimf', [0, 0, 50]),
            'medium': ('trimf', [0, 50, 100]),
            'hot': ('trimf', [50, 100, 100])
        })
        assert list(temperature.keys()) == ['cold', 'medium', 'hot']
        
        # Example 2
        speed_univ = create_universe(0, 120, 121)
        speed = build_variable('speed', speed_univ, {
            'slow': ('trapmf', [0, 0, 30, 50]),
            'medium': ('gaussmf', [60, 15]),
            'fast': ('trapmf', [70, 90, 120, 120])
        })
        assert 'slow' in speed
        assert 'medium' in speed
        assert 'fast' in speed
    
    def test_create_fuzzy_variable_examples(self):
        """Test create_fuzzy_variable docstring examples."""
        temp_univ, temp = create_fuzzy_variable(
            'temp', 0, 100, {
                'cold': ('trimf', [0, 0, 50]),
                'hot': ('trimf', [50, 100, 100])
            }
        )
        assert temp_univ.shape == (100,)
        assert list(temp.keys()) == ['cold', 'hot']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
