"""
Tests for fuzzy_toolbox/rules.py

Comprehensive test suite for fuzzy rule parsing and evaluation,
covering both Mamdani and Sugeno rule types.
"""

import pytest
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox.rules import (
    Rule, RuleBase, Condition, Consequent, 
    Operator, RuleType
)


class TestConditionParsing:
    """Test parsing of individual conditions."""
    
    def test_simple_condition(self):
        """Test parsing simple condition."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        assert len(rule.antecedent) == 1
        assert rule.antecedent[0].variable == "speed"
        assert rule.antecedent[0].membership_function == "high"
        assert rule.antecedent[0].negated is False
    
    def test_negated_condition(self):
        """Test parsing NOT condition."""
        rule = Rule("IF NOT pressure IS low THEN valve IS open")
        assert len(rule.antecedent) == 1
        assert rule.antecedent[0].variable == "pressure"
        assert rule.antecedent[0].membership_function == "low"
        assert rule.antecedent[0].negated is True
    
    def test_multiple_conditions_and(self):
        """Test parsing multiple conditions with AND."""
        rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
        assert len(rule.antecedent) == 2
        assert rule.antecedent[0].variable == "speed"
        assert rule.antecedent[1].variable == "distance"
        assert len(rule.operators) == 1
        assert rule.operators[0] == Operator.AND
    
    def test_multiple_conditions_or(self):
        """Test parsing multiple conditions with OR."""
        rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
        assert len(rule.antecedent) == 2
        assert rule.operators[0] == Operator.OR
    
    def test_three_conditions(self):
        """Test parsing three conditions."""
        rule = Rule("IF a IS x AND b IS y OR c IS z THEN d IS w")
        assert len(rule.antecedent) == 3
        assert len(rule.operators) == 2
        assert rule.operators[0] == Operator.AND
        assert rule.operators[1] == Operator.OR


class TestConsequentParsing:
    """Test parsing of consequents."""
    
    def test_mamdani_consequent(self):
        """Test parsing Mamdani-style consequent."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        assert rule.consequent.variable == "brake"
        assert rule.consequent.membership_function == "strong"
        assert rule.consequent.rule_type == RuleType.MAMDANI
        assert rule.rule_type == RuleType.MAMDANI
    
    def test_sugeno_consequent(self):
        """Test parsing Sugeno-style consequent."""
        rule = Rule("IF x IS low THEN y = 0.5*x + 1")
        assert rule.consequent.variable == "y"
        assert rule.consequent.expression == "0.5*x + 1"
        assert rule.consequent.rule_type == RuleType.SUGENO
        assert rule.rule_type == RuleType.SUGENO
    
    def test_sugeno_constant(self):
        """Test Sugeno with constant output."""
        rule = Rule("IF x IS low THEN y = 5")
        assert rule.consequent.expression == "5"
        assert rule.rule_type == RuleType.SUGENO
    
    def test_sugeno_multiple_variables(self):
        """Test Sugeno with multiple input variables."""
        rule = Rule("IF x IS low THEN z = 0.3*x + 0.7*y")
        assert rule.consequent.expression == "0.3*x + 0.7*y"
    
    def test_else_clause(self):
        """Test parsing ELSE clause."""
        rule = Rule("IF temp IS hot THEN fan IS high ELSE fan IS low")
        assert rule.consequent.membership_function == "high"
        assert rule.alternative_consequent is not None
        assert rule.alternative_consequent.membership_function == "low"


class TestRuleWeighting:
    """Test rule weighting functionality."""
    
    def test_default_weight(self):
        """Test default weight is 1.0."""
        rule = Rule("IF x IS a THEN y IS b")
        assert rule.weight == 1.0
    
    def test_custom_weight(self):
        """Test custom weight."""
        rule = Rule("IF x IS a THEN y IS b", weight=0.7)
        assert rule.weight == 0.7
    
    def test_invalid_weight_negative(self):
        """Test that negative weights are rejected."""
        with pytest.raises(ValueError, match="weight must be in"):
            Rule("IF x IS a THEN y IS b", weight=-0.1)
    
    def test_invalid_weight_too_large(self):
        """Test that weights > 1 are rejected."""
        with pytest.raises(ValueError, match="weight must be in"):
            Rule("IF x IS a THEN y IS b", weight=1.5)
    
    def test_weight_affects_activation(self):
        """Test that weight scales activation."""
        rule = Rule("IF speed IS high THEN brake IS strong", weight=0.5)
        inputs = {'speed': {'high': 0.8}}
        activation, _ = rule.evaluate(inputs)
        assert activation == pytest.approx(0.4)  # 0.8 * 0.5


class TestRuleEvaluationMamdani:
    """Test evaluation of Mamdani rules."""
    
    def test_simple_rule_evaluation(self):
        """Test evaluating simple rule."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        inputs = {'speed': {'high': 0.8, 'medium': 0.2}}
        
        activation, (var, mf) = rule.evaluate(inputs)
        assert activation == pytest.approx(0.8)
        assert var == "brake"
        assert mf == "strong"
    
    def test_and_operator_min(self):
        """Test AND operator with min t-norm."""
        rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
        inputs = {
            'speed': {'high': 0.8},
            'distance': {'small': 0.6}
        }
        
        activation, _ = rule.evaluate(inputs, t_norm='min')
        assert activation == pytest.approx(0.6)  # min(0.8, 0.6)
    
    def test_and_operator_product(self):
        """Test AND operator with product t-norm."""
        rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
        inputs = {
            'speed': {'high': 0.8},
            'distance': {'small': 0.6}
        }
        
        activation, _ = rule.evaluate(inputs, t_norm='product')
        assert activation == pytest.approx(0.48)  # 0.8 * 0.6
    
    def test_or_operator_max(self):
        """Test OR operator with max s-norm."""
        rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
        inputs = {
            'temp': {'hot': 0.3},
            'humidity': {'high': 0.9}
        }
        
        activation, _ = rule.evaluate(inputs, s_norm='max')
        assert activation == pytest.approx(0.9)  # max(0.3, 0.9)
    
    def test_or_operator_sum(self):
        """Test OR operator with algebraic sum."""
        rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
        inputs = {
            'temp': {'hot': 0.3},
            'humidity': {'high': 0.9}
        }
        
        activation, _ = rule.evaluate(inputs, s_norm='sum')
        # 0.3 + 0.9 - 0.3*0.9 = 0.93
        assert activation == pytest.approx(0.93)
    
    def test_not_operator(self):
        """Test NOT operator."""
        rule = Rule("IF NOT pressure IS low THEN valve IS open")
        inputs = {'pressure': {'low': 0.3}}
        
        activation, _ = rule.evaluate(inputs)
        assert activation == pytest.approx(0.7)  # 1 - 0.3
    
    def test_complex_expression(self):
        """Test complex rule with multiple operators."""
        rule = Rule("IF a IS x AND b IS y OR c IS z THEN d IS w")
        inputs = {
            'a': {'x': 0.8},
            'b': {'y': 0.6},
            'c': {'z': 0.4}
        }
        
        # Evaluation: (0.8 AND 0.6) OR 0.4 = min(0.8, 0.6) OR 0.4 = max(0.6, 0.4) = 0.6
        activation, _ = rule.evaluate(inputs, t_norm='min', s_norm='max')
        assert activation == pytest.approx(0.6)


class TestRuleEvaluationSugeno:
    """Test evaluation of Sugeno rules."""
    
    def test_sugeno_constant(self):
        """Test Sugeno rule with constant output."""
        rule = Rule("IF x IS low THEN y = 5")
        inputs = {'x': {'low': 0.8}}
        input_values = {'x': 2.0}
        
        activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        assert activation == pytest.approx(0.8)
        assert var == "y"
        assert value == pytest.approx(5.0)
    
    def test_sugeno_linear(self):
        """Test Sugeno rule with linear function."""
        rule = Rule("IF x IS low THEN y = 0.5*x + 1")
        inputs = {'x': {'low': 0.8}}
        input_values = {'x': 4.0}
        
        activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        assert activation == pytest.approx(0.8)
        assert value == pytest.approx(3.0)  # 0.5*4 + 1 = 3
    
    def test_sugeno_multiple_inputs(self):
        """Test Sugeno rule with multiple input variables."""
        rule = Rule("IF x IS low THEN z = 0.3*x + 0.7*y")
        inputs = {'x': {'low': 0.9}}
        input_values = {'x': 10.0, 'y': 5.0}
        
        activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        assert activation == pytest.approx(0.9)
        assert value == pytest.approx(6.5)  # 0.3*10 + 0.7*5 = 6.5
    
    def test_sugeno_division(self):
        """Test Sugeno with division."""
        rule = Rule("IF x IS low THEN y = x/2")
        inputs = {'x': {'low': 0.6}}
        input_values = {'x': 8.0}
        
        activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        assert value == pytest.approx(4.0)
    
    def test_sugeno_power(self):
        """Test Sugeno with power operation."""
        rule = Rule("IF x IS low THEN y = x**2")
        inputs = {'x': {'low': 0.7}}
        input_values = {'x': 3.0}
        
        activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        assert value == pytest.approx(9.0)
    
    def test_sugeno_missing_input_values(self):
        """Test that Sugeno rules require input_values."""
        rule = Rule("IF x IS low THEN y = 0.5*x + 1")
        inputs = {'x': {'low': 0.8}}
        
        with pytest.raises(ValueError, match="input_values required"):
            rule.evaluate(inputs)


class TestRuleValidation:
    """Test rule validation and error handling."""
    
    def test_missing_if(self):
        """Test that rules without IF are rejected."""
        with pytest.raises(ValueError, match="must contain 'IF'"):
            Rule("speed IS high THEN brake IS strong")
    
    def test_missing_then(self):
        """Test that rules without THEN are rejected."""
        with pytest.raises(ValueError, match="must contain.*'THEN'"):
            Rule("IF speed IS high brake IS strong")
    
    def test_invalid_condition_format(self):
        """Test that invalid condition format is rejected."""
        with pytest.raises(ValueError, match="Invalid condition format"):
            Rule("IF speed high THEN brake IS strong")
    
    def test_invalid_consequent_format(self):
        """Test that invalid consequent format is rejected."""
        with pytest.raises(ValueError, match="Invalid consequent format"):
            Rule("IF speed IS high THEN brake strong")
    
    def test_missing_variable_in_inputs(self):
        """Test error when variable not in inputs."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        inputs = {'distance': {'small': 0.5}}
        
        with pytest.raises(KeyError, match="Variable 'speed' not found"):
            rule.evaluate(inputs)
    
    def test_missing_mf_in_inputs(self):
        """Test error when membership function not in inputs."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        inputs = {'speed': {'medium': 0.5}}
        
        with pytest.raises(KeyError, match="Membership function 'high' not found"):
            rule.evaluate(inputs)
    
    def test_invalid_t_norm(self):
        """Test error with invalid t-norm."""
        rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
        inputs = {'speed': {'high': 0.8}, 'distance': {'small': 0.6}}
        
        with pytest.raises(ValueError, match="Unknown t-norm"):
            rule.evaluate(inputs, t_norm='invalid')
    
    def test_invalid_s_norm(self):
        """Test error with invalid s-norm."""
        rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
        inputs = {'temp': {'hot': 0.3}, 'humidity': {'high': 0.9}}
        
        with pytest.raises(ValueError, match="Unknown s-norm"):
            rule.evaluate(inputs, s_norm='invalid')


class TestRuleBase:
    """Test RuleBase functionality."""
    
    def test_empty_rule_base(self):
        """Test creating empty rule base."""
        rb = RuleBase()
        assert len(rb) == 0
    
    def test_add_single_rule(self):
        """Test adding a single rule."""
        rb = RuleBase()
        rule = Rule("IF speed IS high THEN brake IS strong")
        rb.add_rule(rule)
        assert len(rb) == 1
        assert rb[0] == rule
    
    def test_add_multiple_rules(self):
        """Test adding multiple rules."""
        rb = RuleBase()
        rules = [
            Rule("IF speed IS high THEN brake IS strong"),
            Rule("IF speed IS medium THEN brake IS medium"),
            Rule("IF speed IS low THEN brake IS weak")
        ]
        rb.add_rules(rules)
        assert len(rb) == 3
    
    def test_evaluate_all_rules(self):
        """Test evaluating all rules in rule base."""
        rb = RuleBase()
        rb.add_rule(Rule("IF speed IS high THEN brake IS strong"))
        rb.add_rule(Rule("IF speed IS medium THEN brake IS medium"))
        rb.add_rule(Rule("IF speed IS low THEN brake IS weak"))
        
        inputs = {
            'speed': {'high': 0.8, 'medium': 0.5, 'low': 0.2}
        }
        
        results = rb.evaluate_all(inputs)
        assert len(results) == 3
        
        # Check activations
        activations = [r[0] for r in results]
        assert activations[0] == pytest.approx(0.8)
        assert activations[1] == pytest.approx(0.5)
        assert activations[2] == pytest.approx(0.2)
        
        # Check consequents
        consequents = [r[1] for r in results]
        assert consequents[0] == ('brake', 'strong')
        assert consequents[1] == ('brake', 'medium')
        assert consequents[2] == ('brake', 'weak')
    
    def test_iterate_rules(self):
        """Test iterating over rules."""
        rb = RuleBase()
        rb.add_rule(Rule("IF a IS x THEN b IS y"))
        rb.add_rule(Rule("IF c IS z THEN d IS w"))
        
        count = 0
        for rule in rb:
            assert isinstance(rule, Rule)
            count += 1
        assert count == 2
    
    def test_rule_base_with_mixed_types(self):
        """Test rule base with both Mamdani and Sugeno rules."""
        rb = RuleBase()
        rb.add_rule(Rule("IF x IS low THEN y IS small"))
        rb.add_rule(Rule("IF x IS high THEN z = 0.5*x + 1"))
        
        inputs = {'x': {'low': 0.7, 'high': 0.3}}
        input_values = {'x': 6.0}
        
        results = rb.evaluate_all(inputs, input_values=input_values)
        assert len(results) == 2
        
        # First is Mamdani
        assert results[0][1] == ('y', 'small')
        
        # Second is Sugeno
        assert results[1][1][0] == 'z'
        assert results[1][1][1] == pytest.approx(4.0)  # 0.5*6 + 1


class TestPracticalExamples:
    """Test practical rule applications."""
    
    def test_temperature_control_system(self):
        """Test a temperature control system with multiple rules."""
        rb = RuleBase()
        rb.add_rule(Rule("IF temp IS cold THEN heater IS high"))
        rb.add_rule(Rule("IF temp IS cool THEN heater IS medium"))
        rb.add_rule(Rule("IF temp IS warm THEN heater IS low"))
        rb.add_rule(Rule("IF temp IS hot THEN heater IS off"))
        
        # Room is cool-to-warm
        inputs = {
            'temp': {'cold': 0.0, 'cool': 0.6, 'warm': 0.4, 'hot': 0.0}
        }
        
        results = rb.evaluate_all(inputs)
        
        # Should activate cool and warm rules
        active_results = [r for r in results if r[0] > 0]
        assert len(active_results) == 2
        assert active_results[0] == (0.6, ('heater', 'medium'))
        assert active_results[1] == (0.4, ('heater', 'low'))
    
    def test_braking_system_and_operator(self):
        """Test braking system with AND conditions."""
        rule = Rule("IF speed IS high AND distance IS small THEN brake IS emergency")
        
        inputs = {
            'speed': {'high': 0.9, 'medium': 0.1, 'low': 0.0},
            'distance': {'small': 0.8, 'medium': 0.2, 'large': 0.0}
        }
        
        activation, (var, mf) = rule.evaluate(inputs)
        assert activation == pytest.approx(0.8)  # min(0.9, 0.8)
        assert mf == 'emergency'
    
    def test_hvac_system_or_operator(self):
        """Test HVAC system with OR conditions."""
        rule = Rule("IF temp IS hot OR humidity IS high THEN ac IS on")
        
        inputs = {
            'temp': {'hot': 0.3, 'warm': 0.7},
            'humidity': {'high': 0.8, 'medium': 0.2}
        }
        
        activation, _ = rule.evaluate(inputs)
        assert activation == pytest.approx(0.8)  # max(0.3, 0.8)
    
    def test_sugeno_tip_calculator(self):
        """Test Sugeno-style tip calculation."""
        rb = RuleBase()
        rb.add_rule(Rule("IF service IS poor THEN tip = 0.10*bill"))
        rb.add_rule(Rule("IF service IS good THEN tip = 0.15*bill"))
        rb.add_rule(Rule("IF service IS excellent THEN tip = 0.20*bill"))
        
        inputs = {
            'service': {'poor': 0.0, 'good': 0.7, 'excellent': 0.3}
        }
        input_values = {'bill': 100.0}
        
        results = rb.evaluate_all(inputs, input_values=input_values)
        
        # Get active rules
        active_results = [r for r in results if r[0] > 0]
        assert len(active_results) == 2
        
        # Good service: 0.7 activation, $15 tip
        assert active_results[0][0] == pytest.approx(0.7)
        assert active_results[0][1][1] == pytest.approx(15.0)
        
        # Excellent service: 0.3 activation, $20 tip
        assert active_results[1][0] == pytest.approx(0.3)
        assert active_results[1][1][1] == pytest.approx(20.0)
        
        # Weighted average: (0.7*15 + 0.3*20) / (0.7+0.3) = 16.5
        weighted_tip = sum(r[0] * r[1][1] for r in active_results) / sum(r[0] for r in active_results)
        assert weighted_tip == pytest.approx(16.5)


class TestStringRepresentations:
    """Test string representations of rule objects."""
    
    def test_condition_str(self):
        """Test Condition string representation."""
        cond = Condition("speed", "high", negated=False)
        assert str(cond) == "speed IS high"
    
    def test_condition_str_negated(self):
        """Test negated Condition string."""
        cond = Condition("pressure", "low", negated=True)
        assert str(cond) == "NOT pressure IS low"
    
    def test_consequent_str_mamdani(self):
        """Test Mamdani Consequent string."""
        cons = Consequent("brake", "strong", rule_type=RuleType.MAMDANI)
        assert str(cons) == "brake IS strong"
    
    def test_consequent_str_sugeno(self):
        """Test Sugeno Consequent string."""
        cons = Consequent("y", expression="0.5*x + 1", rule_type=RuleType.SUGENO)
        assert str(cons) == "y = 0.5*x + 1"
    
    def test_rule_str(self):
        """Test Rule string representation."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        assert str(rule) == "IF speed IS high THEN brake IS strong"
    
    def test_rule_base_str(self):
        """Test RuleBase string representation."""
        rb = RuleBase()
        rb.add_rule(Rule("IF x IS a THEN y IS b"))
        assert "RuleBase with 1 rules" in str(rb)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_zero_activation(self):
        """Test rule with zero activation."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        inputs = {'speed': {'high': 0.0}}
        
        activation, _ = rule.evaluate(inputs)
        assert activation == pytest.approx(0.0)
    
    def test_full_activation(self):
        """Test rule with full activation."""
        rule = Rule("IF speed IS high THEN brake IS strong")
        inputs = {'speed': {'high': 1.0}}
        
        activation, _ = rule.evaluate(inputs)
        assert activation == pytest.approx(1.0)
    
    def test_case_insensitive_keywords(self):
        """Test that keywords are case-insensitive."""
        # Lowercase
        rule1 = Rule("if speed is high then brake is strong")
        assert rule1.antecedent[0].variable == "speed"
        
        # Mixed case
        rule2 = Rule("If Speed Is High Then Brake Is Strong")
        assert rule2.antecedent[0].variable == "Speed"
    
    def test_extra_whitespace(self):
        """Test handling of extra whitespace."""
        rule = Rule("  IF   speed   IS   high   THEN   brake   IS   strong  ")
        assert rule.antecedent[0].variable == "speed"
        assert rule.antecedent[0].membership_function == "high"
    
    def test_sugeno_no_spaces_around_equals(self):
        """Test Sugeno expression without spaces around =."""
        rule = Rule("IF x IS low THEN y=0.5*x+1")
        assert rule.consequent.expression == "0.5*x+1"
    
    def test_empty_rule_base_evaluate_all(self):
        """Test evaluating empty rule base."""
        rb = RuleBase()
        results = rb.evaluate_all({'x': {'a': 0.5}})
        assert results == []


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
