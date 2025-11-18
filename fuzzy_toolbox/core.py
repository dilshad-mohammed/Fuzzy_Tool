"""
High-Level API for Fuzzy Logic Toolbox

This module provides convenient high-level functions that glue together
membership functions, fuzzy sets, operations, inference engines, and
defuzzification into easy-to-use workflows.

The core API simplifies common fuzzy logic tasks:
- Creating universes of discourse
- Building fuzzy variables with multiple membership functions  
- Evaluating cases through complete inference pipelines

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import numpy as np
from typing import Dict, List, Tuple, Union, Optional, Literal, Any
from .membership import triangular, trapezoidal, gaussian, singleton, custom_from_points
from .fuzzyset import FuzzySet
from .inference import MamdaniInference, SugenoInference
from .rules import Rule, RuleBase


def create_universe(min_val: float, max_val: float, n: int = 100) -> np.ndarray:
    """
    Create a universe of discourse (domain) for fuzzy variables.
    
    Generates a linearly spaced array representing the range of possible
    values for a fuzzy variable.
    
    Parameters
    ----------
    min_val : float
        Minimum value of the universe
    max_val : float
        Maximum value of the universe
    n : int, default=100
        Number of discrete points in the universe
    
    Returns
    -------
    np.ndarray
        Array of n evenly spaced values from min_val to max_val
    
    Raises
    ------
    ValueError
        If min_val >= max_val or n < 2
    
    Examples
    --------
    Create a temperature universe from 0 to 100°C:
    
    >>> temp = create_universe(0, 100, 101)
    >>> temp.shape
    (101,)
    >>> temp[[0, 50, -1]]
    array([  0.,  50., 100.])
    
    Create a percentage universe:
    
    >>> percent = create_universe(0, 100)
    >>> len(percent)
    100
    
    Usage in fuzzy systems:
    
    >>> # Define temperature range for fuzzy control
    >>> temp_universe = create_universe(0, 40, 100)
    >>> # Now use this universe to build membership functions
    
    Notes
    -----
    - Higher n provides more precision but increases computation
    - Typical values: 50-200 points depending on application
    - For integer domains, use n = max_val - min_val + 1
    """
    if min_val >= max_val:
        raise ValueError(f"min_val ({min_val}) must be less than max_val ({max_val})")
    if n < 2:
        raise ValueError(f"n ({n}) must be at least 2")
    
    return np.linspace(min_val, max_val, n)


def build_variable(
    name: str,
    universe: np.ndarray,
    mfs: Dict[str, Tuple[str, Union[List, Tuple]]]
) -> Dict[str, FuzzySet]:
    """
    Build a fuzzy variable with multiple membership functions.
    
    Creates a complete fuzzy variable by defining several membership functions
    over the same universe of discourse.
    
    Parameters
    ----------
    name : str
        Name of the variable (e.g., 'temperature', 'speed')
    universe : np.ndarray
        Universe of discourse (use create_universe)
    mfs : dict
        Dictionary mapping MF names to (type, parameters) tuples.
        
        Format: {mf_name: (mf_type, params)}
        
        Supported types and parameters:
        - 'triangular' or 'trimf': (a, b, c)
        - 'trapezoidal' or 'trapmf': (a, b, c, d)
        - 'gaussian' or 'gaussmf': (mean, sigma)
        - 'singleton': (value,)
        - 'custom': (points, values) - lists or arrays
    
    Returns
    -------
    dict
        Dictionary mapping MF names to FuzzySet objects
    
    Examples
    --------
    Create a temperature variable:
    
    >>> temp_univ = create_universe(0, 100, 101)
    >>> temperature = build_variable('temperature', temp_univ, {
    ...     'cold': ('trimf', [0, 0, 50]),
    ...     'medium': ('trimf', [0, 50, 100]),
    ...     'hot': ('trimf', [50, 100, 100])
    ... })
    >>> list(temperature.keys())
    ['cold', 'medium', 'hot']
    
    Using different MF types:
    
    >>> speed_univ = create_universe(0, 120, 121)
    >>> speed = build_variable('speed', speed_univ, {
    ...     'slow': ('trapmf', [0, 0, 30, 50]),
    ...     'medium': ('gaussmf', [60, 15]),
    ...     'fast': ('trapmf', [70, 90, 120, 120])
    ... })
    
    With custom membership function:
    
    >>> x = create_universe(0, 10, 11)
    >>> var = build_variable('var', x, {
    ...     'custom': ('custom', ([0, 5, 10], [0, 1, 0]))
    ... })
    
    Complete workflow:
    
    >>> # 1. Create universe
    >>> u = create_universe(0, 40, 100)
    >>> 
    >>> # 2. Build variable with MFs
    >>> temp = build_variable('temp', u, {
    ...     'low': ('trimf', [0, 0, 20]),
    ...     'high': ('trimf', [20, 40, 40])
    ... })
    >>> 
    >>> # 3. Use in rules
    >>> # "IF temp IS low THEN ..."
    
    Notes
    -----
    - All MFs share the same universe
    - MF names become linguistic terms in rules
    - Parameters can be lists or tuples
    """
    if not isinstance(mfs, dict) or len(mfs) == 0:
        raise ValueError("mfs must be a non-empty dictionary")
    
    fuzzy_sets = {}
    
    for mf_name, (mf_type, params) in mfs.items():
        mf_type_lower = mf_type.lower()
        
        # Convert params to list if needed
        if isinstance(params, tuple):
            params = list(params)
        
        try:
            # Create membership function based on type
            if mf_type_lower in ['triangular', 'trimf']:
                if len(params) != 3:
                    raise ValueError(f"Triangular requires 3 params, got {len(params)}")
                mu = triangular(universe, *params)
            
            elif mf_type_lower in ['trapezoidal', 'trapmf']:
                if len(params) != 4:
                    raise ValueError(f"Trapezoidal requires 4 params, got {len(params)}")
                mu = trapezoidal(universe, *params)
            
            elif mf_type_lower in ['gaussian', 'gaussmf']:
                if len(params) != 2:
                    raise ValueError(f"Gaussian requires 2 params, got {len(params)}")
                mu = gaussian(universe, *params)
            
            elif mf_type_lower == 'singleton':
                if len(params) != 1:
                    raise ValueError(f"Singleton requires 1 param, got {len(params)}")
                mu = singleton(universe, params[0])
            
            elif mf_type_lower == 'custom':
                if len(params) != 2:
                    raise ValueError(f"Custom requires 2 params (points, values), got {len(params)}")
                points_x, points_mu = params
                # Convert to list of tuples for custom_from_points
                points_list = list(zip(points_x, points_mu))
                mu = custom_from_points(universe, points_list)
            
            else:
                raise ValueError(f"Unknown MF type: '{mf_type}'")
            
            # Create FuzzySet with name
            full_name = f"{name}_{mf_name}"
            fuzzy_sets[mf_name] = FuzzySet(full_name, universe, mu)
        
        except Exception as e:
            raise ValueError(f"Error creating MF '{mf_name}': {e}") from e
    
    return fuzzy_sets


def evaluate_case(
    inputs: Dict[str, float],
    rule_base: Union[RuleBase, List[str], List[Rule]],
    input_variables: Dict[str, Dict[str, FuzzySet]],
    output_variables: Optional[Dict[str, Dict[str, FuzzySet]]] = None,
    engine: Literal['mamdani', 'sugeno'] = 'mamdani',
    defuzz: str = 'centroid',
    **kwargs
) -> Dict[str, float]:
    """
    Evaluate a fuzzy inference case from inputs to outputs.
    
    High-level function that performs complete fuzzy inference pipeline.
    
    Parameters
    ----------
    inputs : dict
        Crisp input values, e.g., {'temperature': 25}
    rule_base : RuleBase, list of str, or list of Rule
        Fuzzy rules. Can be:
        - RuleBase object
        - List of rule strings: ["IF temp IS cold THEN fan IS slow", ...]
        - List of Rule objects
    input_variables : dict
        Input variable MFs: {'temperature': {'cold': fs, 'hot': fs}}
    output_variables : dict, optional
        Output variable MFs (required for Mamdani, optional for Sugeno)
    engine : {'mamdani', 'sugeno'}, default='mamdani'
        Inference engine type
    defuzz : str, default='centroid'
        Defuzzification method (for Mamdani):
        'centroid', 'bisector', 'mom', 'som', 'lom', etc.
    **kwargs
        Engine-specific options:
        - implication_method: 'min' or 'product' (Mamdani)
        - aggregation_method: 'max' or 'sum' (Mamdani)
        - and_operator: 'min' or 'product' (Sugeno)
        - or_operator: 'max' or 'sum' (Sugeno)
    
    Returns
    -------
    dict
        Crisp output values: {'fan': 75.5}
    
    Examples
    --------
    Mamdani temperature control:
    
    >>> # Create variables
    >>> temp_univ = create_universe(0, 100, 101)
    >>> temp = build_variable('temperature', temp_univ, {
    ...     'cold': ('trimf', [0, 0, 50]),
    ...     'hot': ('trimf', [50, 100, 100])
    ... })
    >>> 
    >>> fan_univ = create_universe(0, 100, 101)
    >>> fan = build_variable('fan', fan_univ, {
    ...     'slow': ('trimf', [0, 0, 50]),
    ...     'fast': ('trimf', [50, 100, 100])
    ... })
    >>> 
    >>> # Define rules
    >>> rules = [
    ...     "IF temperature IS cold THEN fan IS slow",
    ...     "IF temperature IS hot THEN fan IS fast"
    ... ]
    >>> 
    >>> # Evaluate
    >>> result = evaluate_case(
    ...     inputs={'temperature': 75},
    ...     rule_base=rules,
    ...     input_variables={'temperature': temp},
    ...     output_variables={'fan': fan}
    ... )
    >>> print(f"Fan: {result['fan']:.1f}")
    Fan: 75.0
    
    Sugeno with linear consequents:
    
    >>> sugeno_rules = [
    ...     "IF temperature IS cold THEN output = 20",
    ...     "IF temperature IS hot THEN output = 80"
    ... ]
    >>> 
    >>> result = evaluate_case(
    ...     inputs={'temperature': 60},
    ...     rule_base=sugeno_rules,
    ...     input_variables={'temperature': temp},
    ...     output_variables={},
    ...     engine='sugeno'
    ... )
    
    Custom defuzzification:
    
    >>> result = evaluate_case(
    ...     inputs={'temperature': 30},
    ...     rule_base=rules,
    ...     input_variables={'temperature': temp},
    ...     output_variables={'fan': fan},
    ...     defuzz='bisector'
    ... )
    
    Notes
    -----
    - Handles all steps: fuzzify → evaluate → aggregate → defuzzify
    - Creates new engine instance for each call
    - For batch processing, call multiple times
    """
    # Validate inputs
    if not inputs or not isinstance(inputs, dict):
        raise ValueError("inputs must be a non-empty dictionary")
    if not input_variables or not isinstance(input_variables, dict):
        raise ValueError("input_variables must be a non-empty dictionary")
    
    engine = engine.lower()
    if engine not in ['mamdani', 'sugeno']:
        raise ValueError(f"engine must be 'mamdani' or 'sugeno', got '{engine}'")
    
    # Build RuleBase if needed
    if isinstance(rule_base, RuleBase):
        rb = rule_base
    elif isinstance(rule_base, list):
        rb = RuleBase()
        for r in rule_base:
            if isinstance(r, str):
                rb.add_rule(Rule(r))
            elif isinstance(r, Rule):
                rb.add_rule(r)
            else:
                raise ValueError(f"Rule must be string or Rule object, got {type(r)}")
    else:
        raise ValueError(f"rule_base must be RuleBase or list, got {type(rule_base)}")
    
    # Execute inference
    if engine == 'mamdani':
        if not output_variables:
            raise ValueError("Mamdani requires non-empty output_variables")
        
        # Extract Mamdani options
        impl = kwargs.get('implication_method', 'min')
        aggr = kwargs.get('aggregation_method', 'max')
        
        # Create engine
        inf = MamdaniInference(implication_method=impl, aggregation_method=aggr)
        
        # Run inference
        result = inf.inference(
            crisp_inputs=inputs,
            input_mfs=input_variables,
            rule_base=rb,
            output_mfs=output_variables,
            defuzz_method=defuzz
        )
    
    else:  # sugeno
        # Extract Sugeno options
        and_op = kwargs.get('and_operator', 'min')
        or_op = kwargs.get('or_operator', 'max')
        
        # Create engine
        inf = SugenoInference(and_operator=and_op, or_operator=or_op)
        
        # Run inference
        result = inf.inference(
            crisp_inputs=inputs,
            input_mfs=input_variables,
            rules=rb
        )
    
    return result


# Convenience alias
def create_fuzzy_variable(
    name: str,
    min_val: float,
    max_val: float,
    mfs: Dict[str, Tuple[str, Union[List, Tuple]]],
    n: int = 100
) -> Tuple[np.ndarray, Dict[str, FuzzySet]]:
    """
    Create universe and variable in one call.
    
    Convenience function combining create_universe + build_variable.
    
    Parameters
    ----------
    name : str
        Variable name
    min_val : float
        Universe minimum
    max_val : float
        Universe maximum
    mfs : dict
        MF definitions (see build_variable)
    n : int, default=100
        Number of universe points
    
    Returns
    -------
    universe : np.ndarray
        The universe
    variable : dict
        MF dictionary
    
    Examples
    --------
    >>> temp_univ, temp = create_fuzzy_variable(
    ...     'temp', 0, 100, {
    ...         'cold': ('trimf', [0, 0, 50]),
    ...         'hot': ('trimf', [50, 100, 100])
    ...     }
    ... )
    >>> temp_univ.shape
    (100,)
    >>> list(temp.keys())
    ['cold', 'hot']
    """
    universe = create_universe(min_val, max_val, n)
    variable = build_variable(name, universe, mfs)
    return universe, variable


__all__ = [
    'create_universe',
    'build_variable',
    'evaluate_case',
    'create_fuzzy_variable',
]
