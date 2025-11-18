"""
Sugeno Fuzzy Inference System

This module implements the Sugeno (Takagi-Sugeno-Kang) fuzzy inference method,
which differs from Mamdani by using functional consequents instead of fuzzy sets.

The Sugeno inference process:
1. Fuzzification: Convert crisp inputs to membership degrees
2. Rule Evaluation: Apply fuzzy rules and compute firing strengths
3. Weighted Average: Compute crisp output as weighted average of rule outputs

Sugeno supports two types of consequents:
- Zero-order (constant): y = c
- First-order (linear): y = p1*x1 + p2*x2 + ... + c

Author: Fuzzy Logic Toolbox
"""

from typing import Dict, List, Tuple, Literal, Union
import numpy as np
from ..fuzzyset import FuzzySet
from ..rules import RuleBase, Rule


class SugenoInference:
    """
    Sugeno (Takagi-Sugeno-Kang) fuzzy inference system.
    
    Unlike Mamdani inference which uses fuzzy sets for outputs, Sugeno uses
    functional consequents (constant or linear functions of inputs).
    
    The output is computed as a weighted average:
        y = Σ(w_i * z_i) / Σ(w_i)
    
    where:
        w_i = firing strength of rule i
        z_i = output of rule i (constant or linear function)
    
    Parameters
    ----------
    and_operator : str, default='min'
        T-norm operator for AND in rule antecedents.
        Options: 'min', 'product'
    
    or_operator : str, default='max'
        S-norm operator for OR in rule antecedents.
        Options: 'max', 'sum' (probabilistic sum)
    
    Examples
    --------
    Zero-order Sugeno (constant consequents):
    
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet, SugenoInference
    >>> from fuzzy_toolbox.membership import triangular
    >>> from fuzzy_toolbox.rules import Rule, RuleBase
    >>> 
    >>> # Define membership functions
    >>> temp_universe = np.linspace(0, 40, 100)
    >>> temp_cold = FuzzySet.from_membership_function(
    ...     "cold", temp_universe, triangular, a=0, b=0, c=20
    ... )
    >>> temp_hot = FuzzySet.from_membership_function(
    ...     "hot", temp_universe, triangular, a=20, b=40, c=40
    ... )
    >>> 
    >>> input_mfs = {"temperature": {"cold": temp_cold, "hot": temp_hot}}
    >>> 
    >>> # Zero-order rules (constant outputs)
    >>> rules = RuleBase([
    ...     Rule("IF temperature is cold THEN fan_speed = 20"),
    ...     Rule("IF temperature is hot THEN fan_speed = 80")
    ... ])
    >>> 
    >>> # Create inference system
    >>> sugeno = SugenoInference()
    >>> result = sugeno.inference({"temperature": 25}, input_mfs, rules)
    >>> print(f"Fan speed: {result['fan_speed']:.1f}%")
    
    First-order Sugeno (linear consequents):
    
    >>> # First-order rules (linear functions)
    >>> rules = RuleBase([
    ...     Rule("IF temperature is cold THEN fan_speed = 0.5*temperature + 10"),
    ...     Rule("IF temperature is hot THEN fan_speed = 2*temperature + 0")
    ... ])
    >>> 
    >>> result = sugeno.inference({"temperature": 25}, input_mfs, rules)
    >>> print(f"Fan speed: {result['fan_speed']:.1f}%")
    """
    
    def __init__(
        self,
        and_operator: Literal['min', 'product'] = 'min',
        or_operator: Literal['max', 'sum'] = 'max'
    ):
        """
        Initialize Sugeno inference system.
        
        Parameters
        ----------
        and_operator : str
            T-norm for AND operations ('min' or 'product')
        or_operator : str
            S-norm for OR operations ('max' or 'sum')
        """
        valid_and = ['min', 'product']
        valid_or = ['max', 'sum']
        
        if and_operator not in valid_and:
            raise ValueError(f"and_operator must be one of {valid_and}, got '{and_operator}'")
        if or_operator not in valid_or:
            raise ValueError(f"or_operator must be one of {valid_or}, got '{or_operator}'")
        
        self.and_operator = and_operator
        self.or_operator = or_operator
    
    def __repr__(self) -> str:
        """String representation of the Sugeno inference system."""
        return (f"SugenoInference(and_operator='{self.and_operator}', "
                f"or_operator='{self.or_operator}')")
    
    def fuzzify(
        self,
        crisp_inputs: Dict[str, float],
        input_mfs: Dict[str, Dict[str, FuzzySet]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Convert crisp inputs to fuzzy membership degrees.
        
        This step is identical to Mamdani fuzzification.
        
        Parameters
        ----------
        crisp_inputs : dict
            Dictionary mapping variable names to crisp values.
            Example: {"temperature": 25, "humidity": 60}
        
        input_mfs : dict
            Nested dictionary of input membership functions.
            Example: {"temperature": {"cold": FuzzySet(...), "hot": FuzzySet(...)}}
        
        Returns
        -------
        dict
            Nested dictionary of membership degrees.
            Example: {"temperature": {"cold": 0.5, "hot": 0.5}}
        
        Raises
        ------
        KeyError
            If a required input variable is missing from crisp_inputs
        """
        fuzzified = {}
        
        for var_name, mf_dict in input_mfs.items():
            if var_name not in crisp_inputs:
                raise KeyError(f"Missing input variable: '{var_name}'")
            
            crisp_value = crisp_inputs[var_name]
            fuzzified[var_name] = {}
            
            for mf_name, mf in mf_dict.items():
                # Find the membership degree at the crisp value
                idx = np.argmin(np.abs(mf.universe - crisp_value))
                membership = mf.mu[idx]
                fuzzified[var_name][mf_name] = float(membership)
        
        return fuzzified
    
    def evaluate_rules(
        self,
        rules: RuleBase,
        fuzzified_inputs: Dict[str, Dict[str, float]],
        crisp_inputs: Dict[str, float]
    ) -> List[Tuple[str, float, float]]:
        """
        Evaluate fuzzy rules and compute firing strengths and outputs.
        
        For Sugeno inference, rules have functional consequents:
        - Zero-order: "THEN output = c" (constant)
        - First-order: "THEN output = p1*x1 + p2*x2 + ... + c" (linear)
        
        Parameters
        ----------
        rules : RuleBase
            Collection of fuzzy rules to evaluate
        
        fuzzified_inputs : dict
            Output from fuzzify() method
        
        crisp_inputs : dict
            Original crisp input values (needed for first-order consequents)
        
        Returns
        -------
        list of tuples
            Each tuple is (output_variable, firing_strength, rule_output)
            - output_variable: Name of the output variable
            - firing_strength: Activation level of the rule (w_i)
            - rule_output: Result of consequent function (z_i)
        
        Notes
        -----
        Only rules with firing strength > 0 are included in the output.
        """
        evaluated_rules = []
        
        for rule in rules:
            # Compute firing strength (same as Mamdani)
            # For Sugeno rules, we need to pass input_values to evaluate the consequent
            # Rule.evaluate() returns (activation, (variable, output))
            activation, (output_var, rule_output) = rule.evaluate(
                fuzzified_inputs,
                input_values=crisp_inputs,
                t_norm=self.and_operator,
                s_norm=self.or_operator
            )
            
            # Skip rules that don't fire
            if activation <= 0:
                continue
            
            # For Sugeno, rule_output is the computed value from the consequent
            evaluated_rules.append((output_var, activation, rule_output))
        
        return evaluated_rules
    
    def weighted_average(
        self,
        evaluated_rules: List[Tuple[str, float, float]]
    ) -> Dict[str, float]:
        """
        Compute crisp outputs as weighted average of rule outputs.
        
        For each output variable:
            y = Σ(w_i * z_i) / Σ(w_i)
        
        where w_i is the firing strength and z_i is the rule output.
        
        Parameters
        ----------
        evaluated_rules : list of tuples
            Output from evaluate_rules() method
            Each tuple: (output_variable, firing_strength, rule_output)
        
        Returns
        -------
        dict
            Dictionary mapping output variables to crisp values.
            Example: {"fan_speed": 65.3}
            Returns empty dict if no rules fired.
        
        Raises
        ------
        ValueError
            If sum of weights is zero for an output variable (shouldn't happen
            if rules are properly filtered in evaluate_rules)
        
        Notes
        -----
        If multiple rules affect the same output variable, their weighted
        contributions are combined.
        """
        # Return empty dict if no rules
        if not evaluated_rules:
            return {}
        
        # Group by output variable
        outputs = {}
        
        for output_var, firing_strength, rule_output in evaluated_rules:
            if output_var not in outputs:
                outputs[output_var] = {'numerator': 0.0, 'denominator': 0.0}
            
            outputs[output_var]['numerator'] += firing_strength * rule_output
            outputs[output_var]['denominator'] += firing_strength
        
        # Compute weighted averages
        crisp_outputs = {}
        for output_var, sums in outputs.items():
            if sums['denominator'] == 0:
                raise ValueError(
                    f"No rules fired for output '{output_var}'. "
                    "Cannot compute weighted average."
                )
            
            crisp_outputs[output_var] = sums['numerator'] / sums['denominator']
        
        return crisp_outputs
    
    def inference(
        self,
        crisp_inputs: Dict[str, float],
        input_mfs: Dict[str, Dict[str, FuzzySet]],
        rules: RuleBase
    ) -> Dict[str, float]:
        """
        Perform complete Sugeno inference in a single call.
        
        This is a convenience method that executes the full inference pipeline:
        1. Fuzzify inputs
        2. Evaluate rules
        3. Compute weighted average
        
        Parameters
        ----------
        crisp_inputs : dict
            Crisp input values
            Example: {"temperature": 25}
        
        input_mfs : dict
            Input membership functions
            Example: {"temperature": {"cold": FuzzySet(...), "hot": FuzzySet(...)}}
        
        rules : RuleBase
            Fuzzy rules with Sugeno consequents
            Example: Rule("IF temperature is cold THEN fan_speed = 20")
        
        Returns
        -------
        dict
            Crisp output values
            Example: {"fan_speed": 65.3}
        
        Examples
        --------
        >>> import numpy as np
        >>> from fuzzy_toolbox import FuzzySet, SugenoInference
        >>> from fuzzy_toolbox.membership import triangular
        >>> from fuzzy_toolbox.rules import Rule, RuleBase
        >>> 
        >>> # Setup
        >>> universe = np.linspace(0, 40, 100)
        >>> cold = FuzzySet.from_membership_function("cold", universe, triangular, a=0, b=0, c=20)
        >>> hot = FuzzySet.from_membership_function("hot", universe, triangular, a=20, b=40, c=40)
        >>> input_mfs = {"temp": {"cold": cold, "hot": hot}}
        >>> 
        >>> # Zero-order Sugeno
        >>> rules = RuleBase([
        ...     Rule("IF temp is cold THEN output = 10"),
        ...     Rule("IF temp is hot THEN output = 90")
        ... ])
        >>> 
        >>> sugeno = SugenoInference()
        >>> result = sugeno.inference({"temp": 20}, input_mfs, rules)
        >>> print(result)
        {'output': 50.0}
        """
        # Step 1: Fuzzification
        fuzzified = self.fuzzify(crisp_inputs, input_mfs)
        
        # Step 2: Rule Evaluation
        evaluated_rules = self.evaluate_rules(rules, fuzzified, crisp_inputs)
        
        # Check if any rules fired
        if not evaluated_rules:
            raise ValueError(
                "No rules fired for the given inputs. "
                "Cannot perform Sugeno inference."
            )
        
        # Step 3: Weighted Average
        crisp_outputs = self.weighted_average(evaluated_rules)
        
        return crisp_outputs


def compare_sugeno_mamdani(
    crisp_inputs: Dict[str, float],
    input_mfs: Dict[str, Dict[str, FuzzySet]],
    sugeno_rules: RuleBase,
    mamdani_rules: RuleBase,
    output_mfs: Dict[str, Dict[str, FuzzySet]],
    defuzz_method: str = 'centroid'
) -> Dict[str, Tuple[float, float]]:
    """
    Compare Sugeno and Mamdani inference outputs for the same inputs.
    
    This utility function helps understand the differences between
    Sugeno and Mamdani inference systems.
    
    Parameters
    ----------
    crisp_inputs : dict
        Crisp input values
    
    input_mfs : dict
        Input membership functions
    
    sugeno_rules : RuleBase
        Rules with Sugeno consequents
    
    mamdani_rules : RuleBase
        Rules with Mamdani consequents
    
    output_mfs : dict
        Output membership functions (for Mamdani)
    
    defuzz_method : str
        Defuzzification method for Mamdani
    
    Returns
    -------
    dict
        Dictionary mapping output variables to (sugeno_value, mamdani_value) tuples
    
    Examples
    --------
    >>> # Compare outputs
    >>> comparison = compare_sugeno_mamdani(
    ...     crisp_inputs={"temp": 25},
    ...     input_mfs=input_mfs,
    ...     sugeno_rules=sugeno_rules,
    ...     mamdani_rules=mamdani_rules,
    ...     output_mfs=output_mfs
    ... )
    >>> print(f"Sugeno: {comparison['output'][0]:.1f}, Mamdani: {comparison['output'][1]:.1f}")
    """
    from .mamdani import MamdaniInference
    
    # Sugeno inference
    sugeno = SugenoInference()
    sugeno_output = sugeno.inference(crisp_inputs, input_mfs, sugeno_rules)
    
    # Mamdani inference
    mamdani = MamdaniInference()
    mamdani_output = mamdani.inference(
        crisp_inputs, input_mfs, mamdani_rules, output_mfs, defuzz_method
    )
    
    # Combine results
    comparison = {}
    all_vars = set(sugeno_output.keys()) | set(mamdani_output.keys())
    
    for var in all_vars:
        sugeno_val = sugeno_output.get(var, None)
        mamdani_val = mamdani_output.get(var, None)
        comparison[var] = (sugeno_val, mamdani_val)
    
    return comparison
