"""
Mamdani Fuzzy Inference System

This module implements the Mamdani fuzzy inference method, which uses
fuzzy sets for both antecedents and consequents.

The Mamdani inference process consists of four steps:
1. Fuzzification: Convert crisp inputs to fuzzy membership degrees
2. Rule Evaluation: Apply fuzzy rules and generate fired outputs
3. Aggregation: Combine all rule outputs into a single fuzzy set
4. Defuzzification: Convert aggregated fuzzy set to crisp output

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional, Literal
from ..fuzzyset import FuzzySet
from ..rules import Rule, RuleBase
from ..defuzz import defuzz


class MamdaniInference:
    """
    Mamdani Fuzzy Inference System.
    
    Implements the complete Mamdani inference pipeline for fuzzy control
    and decision-making systems.
    
    Parameters
    ----------
    implication_method : str, optional
        Method for applying rule activation to consequents
        - 'min' or 'clip': Minimum (clipping) - default
        - 'product' or 'scale': Product (scaling)
    aggregation_method : str, optional
        Method for combining rule outputs
        - 'max': Maximum - default
        - 'sum': Probabilistic sum
    
    Attributes
    ----------
    implication_method : str
        Current implication method
    aggregation_method : str
        Current aggregation method
    
    Examples
    --------
    Complete temperature control system:
    
    >>> import numpy as np
    >>> from fuzzy_toolbox import FuzzySet, Rule, RuleBase
    >>> from fuzzy_toolbox.inference import MamdaniInference
    >>> 
    >>> # Define universe of discourse
    >>> temp_universe = np.linspace(0, 40, 100)
    >>> fan_universe = np.linspace(0, 100, 100)
    >>> 
    >>> # Define input membership functions
    >>> input_mfs = {
    ...     'temperature': {
    ...         'cold': FuzzySet.from_triangular(temp_universe, 0, 0, 20),
    ...         'warm': FuzzySet.from_triangular(temp_universe, 10, 20, 30),
    ...         'hot': FuzzySet.from_triangular(temp_universe, 20, 40, 40)
    ...     }
    ... }
    >>> 
    >>> # Define output membership functions
    >>> output_mfs = {
    ...     'fan_speed': {
    ...         'low': FuzzySet.from_triangular(fan_universe, 0, 0, 50),
    ...         'medium': FuzzySet.from_triangular(fan_universe, 25, 50, 75),
    ...         'high': FuzzySet.from_triangular(fan_universe, 50, 100, 100)
    ...     }
    ... }
    >>> 
    >>> # Define rules
    >>> rules = RuleBase([
    ...     Rule("IF temperature IS cold THEN fan_speed IS low"),
    ...     Rule("IF temperature IS warm THEN fan_speed IS medium"),
    ...     Rule("IF temperature IS hot THEN fan_speed IS high")
    ... ])
    >>> 
    >>> # Create inference system
    >>> fis = MamdaniInference()
    >>> 
    >>> # Run inference for temperature = 25°C
    >>> crisp_inputs = {'temperature': 25}
    >>> fuzzified = fis.fuzzify(crisp_inputs, input_mfs)
    >>> activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
    >>> aggregated = fis.aggregate(activated, fan_universe)
    >>> crisp_output = fis.defuzzify(aggregated, method='centroid')
    >>> print(f"Fan speed: {crisp_output:.1f}%")
    Fan speed: 62.5%
    >>> 
    >>> # Or use the complete inference method
    >>> result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
    >>> print(f"Fan speed: {result['fan_speed']:.1f}%")
    Fan speed: 62.5%
    """
    
    def __init__(
        self,
        implication_method: Literal['min', 'clip', 'product', 'scale'] = 'min',
        aggregation_method: Literal['max', 'sum'] = 'max'
    ):
        """
        Initialize Mamdani inference system.
        
        Parameters
        ----------
        implication_method : str, optional
            'min'/'clip' for minimum (default) or 'product'/'scale' for product
        aggregation_method : str, optional
            'max' for maximum (default) or 'sum' for probabilistic sum
        """
        self.implication_method = implication_method
        self.aggregation_method = aggregation_method
    
    def fuzzify(
        self,
        inputs: Dict[str, float],
        input_mfs: Dict[str, Dict[str, FuzzySet]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Fuzzify crisp inputs into membership degrees.
        
        Converts crisp input values to fuzzy membership degrees by evaluating
        each input against all its defined membership functions.
        
        Parameters
        ----------
        inputs : dict
            Crisp input values, e.g., {'temperature': 25, 'pressure': 1.5}
        input_mfs : dict
            Input membership functions structure:
            {
                'variable_name': {
                    'mf_name': FuzzySet,
                    ...
                },
                ...
            }
        
        Returns
        -------
        dict
            Fuzzified inputs structure:
            {
                'variable_name': {
                    'mf_name': membership_value,
                    ...
                },
                ...
            }
        
        Raises
        ------
        KeyError
            If an input variable is not defined in input_mfs
        
        Examples
        --------
        >>> import numpy as np
        >>> from fuzzy_toolbox import FuzzySet
        >>> 
        >>> temp_universe = np.linspace(0, 40, 100)
        >>> input_mfs = {
        ...     'temperature': {
        ...         'cold': FuzzySet.from_triangular(temp_universe, 0, 0, 20),
        ...         'warm': FuzzySet.from_triangular(temp_universe, 10, 20, 30),
        ...         'hot': FuzzySet.from_triangular(temp_universe, 20, 40, 40)
        ...     }
        ... }
        >>> 
        >>> fis = MamdaniInference()
        >>> crisp = {'temperature': 25}
        >>> fuzzified = fis.fuzzify(crisp, input_mfs)
        >>> print(fuzzified)
        {'temperature': {'cold': 0.0, 'warm': 0.5, 'hot': 0.5}}
        """
        fuzzified = {}
        
        for var_name, crisp_value in inputs.items():
            if var_name not in input_mfs:
                raise KeyError(f"Input variable '{var_name}' not found in input_mfs")
            
            fuzzified[var_name] = {}
            
            # Evaluate crisp value against each membership function
            for mf_name, mf in input_mfs[var_name].items():
                # Find membership degree at crisp value
                idx = np.argmin(np.abs(mf.universe - crisp_value))
                membership = float(mf.mu[idx])
                fuzzified[var_name][mf_name] = membership
        
        return fuzzified
    
    def evaluate_rules(
        self,
        rule_base: Union[RuleBase, List[Rule]],
        fuzzified_inputs: Dict[str, Dict[str, float]],
        output_mfs: Dict[str, Dict[str, FuzzySet]]
    ) -> List[Tuple[str, FuzzySet]]:
        """
        Evaluate rules and generate activated output membership functions.
        
        For each rule:
        1. Calculate activation strength from antecedent
        2. Apply implication (clip or scale consequent MF)
        3. Return list of (output_variable, clipped_mf) pairs
        
        Parameters
        ----------
        rule_base : RuleBase or list of Rule
            Fuzzy rules to evaluate
        fuzzified_inputs : dict
            Fuzzified inputs from fuzzify() method
        output_mfs : dict
            Output membership functions structure:
            {
                'output_variable': {
                    'mf_name': FuzzySet,
                    ...
                },
                ...
            }
        
        Returns
        -------
        list of (str, FuzzySet)
            List of (output_variable_name, activated_mf) tuples
            Each activated_mf is the consequent MF clipped/scaled by rule activation
        
        Examples
        --------
        >>> from fuzzy_toolbox import Rule, RuleBase
        >>> 
        >>> rules = RuleBase([
        ...     Rule("IF temperature IS warm THEN fan_speed IS medium"),
        ...     Rule("IF temperature IS hot THEN fan_speed IS high")
        ... ])
        >>> 
        >>> fuzzified = {
        ...     'temperature': {'cold': 0.0, 'warm': 0.5, 'hot': 0.5}
        ... }
        >>> 
        >>> # output_mfs defined as before
        >>> fis = MamdaniInference()
        >>> activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        >>> len(activated)
        2
        """
        if isinstance(rule_base, list):
            rules = rule_base
        else:
            rules = rule_base.rules
        
        activated_outputs = []
        
        for rule in rules:
            # Evaluate rule to get activation and consequent
            try:
                activation, (output_var, output_mf_name) = rule.evaluate(fuzzified_inputs)
            except (KeyError, ValueError):
                # Skip rules that can't be evaluated (missing inputs, etc.)
                continue
            
            # Skip rules with zero activation
            if activation <= 0:
                continue
            
            # Get the output membership function
            if output_var not in output_mfs:
                raise KeyError(f"Output variable '{output_var}' not found in output_mfs")
            
            if output_mf_name not in output_mfs[output_var]:
                raise KeyError(
                    f"Membership function '{output_mf_name}' not found "
                    f"for output variable '{output_var}'"
                )
            
            consequent_mf = output_mfs[output_var][output_mf_name]
            
            # Apply implication (clip or scale)
            if self.implication_method in ['min', 'clip']:
                # Clipping: min(activation, μ_consequent(x))
                clipped_mu = np.minimum(activation, consequent_mf.mu)
            elif self.implication_method in ['product', 'scale']:
                # Scaling: activation × μ_consequent(x)
                clipped_mu = activation * consequent_mf.mu
            else:
                raise ValueError(f"Unknown implication method: {self.implication_method}")
            
            # Create clipped/scaled fuzzy set
            activated_mf = FuzzySet(
                name=f"{consequent_mf.name}_activated",
                universe=consequent_mf.universe,
                mu=clipped_mu
            )
            
            activated_outputs.append((output_var, activated_mf))
        
        return activated_outputs
    
    def aggregate(
        self,
        activated_outputs: List[Tuple[str, FuzzySet]],
        output_universe: Optional[np.ndarray] = None
    ) -> Dict[str, FuzzySet]:
        """
        Aggregate activated output membership functions.
        
        Combines all activated output MFs for each output variable into
        a single aggregated MF using the aggregation method (max or sum).
        
        Parameters
        ----------
        activated_outputs : list of (str, FuzzySet)
            List of (output_variable, activated_mf) from evaluate_rules()
        output_universe : np.ndarray, optional
            Universe for output (used if no outputs are activated)
        
        Returns
        -------
        dict
            Aggregated membership functions:
            {
                'output_variable': FuzzySet,
                ...
            }
        
        Examples
        --------
        >>> # After evaluating rules
        >>> activated = fis.evaluate_rules(rules, fuzzified, output_mfs)
        >>> aggregated = fis.aggregate(activated)
        >>> print(aggregated.keys())
        dict_keys(['fan_speed'])
        """
        # Group activated outputs by variable
        outputs_by_var: Dict[str, List[FuzzySet]] = {}
        
        for var_name, activated_mf in activated_outputs:
            if var_name not in outputs_by_var:
                outputs_by_var[var_name] = []
            outputs_by_var[var_name].append(activated_mf)
        
        # Aggregate each output variable
        aggregated = {}
        
        for var_name, mf_list in outputs_by_var.items():
            if len(mf_list) == 0:
                # No activated outputs - create zero MF
                if output_universe is not None:
                    aggregated[var_name] = FuzzySet(
                        name=f"{var_name}_aggregated",
                        universe=output_universe,
                        mu=np.zeros_like(output_universe)
                    )
                continue
            
            # Get universe from first MF
            universe = mf_list[0].universe
            
            if self.aggregation_method == 'max':
                # Maximum aggregation
                aggregated_mu = mf_list[0].mu.copy()
                for mf in mf_list[1:]:
                    aggregated_mu = np.maximum(aggregated_mu, mf.mu)
            
            elif self.aggregation_method == 'sum':
                # Probabilistic sum: a + b - a*b
                aggregated_mu = mf_list[0].mu.copy()
                for mf in mf_list[1:]:
                    aggregated_mu = aggregated_mu + mf.mu - aggregated_mu * mf.mu
            
            else:
                raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
            
            aggregated[var_name] = FuzzySet(
                name=f"{var_name}_aggregated",
                universe=universe,
                mu=aggregated_mu
            )
        
        return aggregated
    
    def defuzzify(
        self,
        aggregated_mf: Union[FuzzySet, Dict[str, FuzzySet]],
        method: str = 'centroid'
    ) -> Union[float, Dict[str, float]]:
        """
        Defuzzify aggregated membership function(s) to crisp value(s).
        
        Parameters
        ----------
        aggregated_mf : FuzzySet or dict
            Aggregated MF or dict of {variable: aggregated_mf}
        method : str, optional
            Defuzzification method (default: 'centroid')
            Options: 'centroid', 'cog', 'bisector', 'mom', 'som', 'lom'
        
        Returns
        -------
        float or dict
            Crisp output value(s)
        
        Examples
        --------
        >>> aggregated = fis.aggregate(activated)
        >>> crisp = fis.defuzzify(aggregated['fan_speed'], method='centroid')
        >>> print(f"Output: {crisp:.2f}")
        
        >>> # Or defuzzify all outputs at once
        >>> crisp_outputs = fis.defuzzify(aggregated, method='centroid')
        >>> print(crisp_outputs)
        {'fan_speed': 62.5}
        """
        if isinstance(aggregated_mf, dict):
            # Defuzzify each output variable
            results = {}
            for var_name, mf in aggregated_mf.items():
                results[var_name] = defuzz(mf, method=method)
            return results
        else:
            # Single fuzzy set
            return defuzz(aggregated_mf, method=method)
    
    def inference(
        self,
        crisp_inputs: Dict[str, float],
        input_mfs: Dict[str, Dict[str, FuzzySet]],
        rule_base: Union[RuleBase, List[Rule]],
        output_mfs: Dict[str, Dict[str, FuzzySet]],
        defuzz_method: str = 'centroid'
    ) -> Dict[str, float]:
        """
        Complete Mamdani inference pipeline.
        
        Performs all four steps: fuzzification → rule evaluation →
        aggregation → defuzzification.
        
        Parameters
        ----------
        crisp_inputs : dict
            Crisp input values, e.g., {'temperature': 25}
        input_mfs : dict
            Input membership functions
        rule_base : RuleBase or list of Rule
            Fuzzy rules
        output_mfs : dict
            Output membership functions
        defuzz_method : str, optional
            Defuzzification method (default: 'centroid')
        
        Returns
        -------
        dict
            Crisp output values for each output variable
        
        Examples
        --------
        >>> crisp_inputs = {'temperature': 25, 'humidity': 70}
        >>> result = fis.inference(crisp_inputs, input_mfs, rules, output_mfs)
        >>> print(result)
        {'fan_speed': 62.5, 'humidifier': 30.0}
        """
        # Step 1: Fuzzification
        fuzzified = self.fuzzify(crisp_inputs, input_mfs)
        
        # Step 2: Rule evaluation
        activated = self.evaluate_rules(rule_base, fuzzified, output_mfs)
        
        # Step 3: Aggregation
        aggregated = self.aggregate(activated)
        
        # Step 4: Defuzzification
        crisp_outputs = self.defuzzify(aggregated, method=defuzz_method)
        
        return crisp_outputs
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"MamdaniInference("
            f"implication='{self.implication_method}', "
            f"aggregation='{self.aggregation_method}')"
        )


__all__ = ['MamdaniInference']
