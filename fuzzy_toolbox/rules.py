"""
Fuzzy Rules Module

This module provides classes for representing and evaluating fuzzy IF-THEN rules,
supporting both Mamdani and Sugeno fuzzy inference systems.

Features:
- Natural language rule parsing
- Support for AND, OR, NOT operators
- Rule weighting
- Mamdani rules (fuzzy consequents)
- Sugeno rules (crisp/functional consequents)
- Rule evaluation with fuzzified inputs

Author: Fuzzy Logic Toolbox
Date: November 15, 2025
"""

import re
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
from enum import Enum


class Operator(Enum):
    """Logical operators for fuzzy rules."""
    AND = "AND"
    OR = "OR"
    NOT = "NOT"


class RuleType(Enum):
    """Type of fuzzy rule."""
    MAMDANI = "MAMDANI"  # Fuzzy consequent (e.g., THEN brake IS strong)
    SUGENO = "SUGENO"    # Crisp/functional consequent (e.g., THEN y = 0.5*x + 1)


@dataclass
class Condition:
    """
    Represents a single fuzzy condition (e.g., "speed IS high").
    
    Attributes
    ----------
    variable : str
        Input variable name (e.g., "speed")
    membership_function : str
        Membership function name (e.g., "high")
    negated : bool
        Whether the condition is negated (NOT)
    """
    variable: str
    membership_function: str
    negated: bool = False
    
    def __str__(self) -> str:
        neg = "NOT " if self.negated else ""
        return f"{neg}{self.variable} IS {self.membership_function}"
    
    def __repr__(self) -> str:
        return f"Condition({self.variable}, {self.membership_function}, negated={self.negated})"


@dataclass
class Consequent:
    """
    Represents a rule consequent (output).
    
    For Mamdani: variable IS membership_function
    For Sugeno: variable = expression (crisp or functional)
    
    Attributes
    ----------
    variable : str
        Output variable name
    membership_function : Optional[str]
        MF name for Mamdani rules
    expression : Optional[str]
        Expression for Sugeno rules (e.g., "0.5*x + 1")
    rule_type : RuleType
        Type of rule (MAMDANI or SUGENO)
    """
    variable: str
    membership_function: Optional[str] = None
    expression: Optional[str] = None
    rule_type: RuleType = RuleType.MAMDANI
    
    def __str__(self) -> str:
        if self.rule_type == RuleType.MAMDANI:
            return f"{self.variable} IS {self.membership_function}"
        else:
            return f"{self.variable} = {self.expression}"
    
    def __repr__(self) -> str:
        return f"Consequent({self.variable}, {self.membership_function or self.expression}, {self.rule_type.value})"


class Rule:
    """
    Fuzzy IF-THEN rule with support for Mamdani and Sugeno inference.
    
    Supports natural language parsing of rules like:
    - "IF speed IS high AND distance IS small THEN brake IS strong"
    - "IF temp IS hot OR humidity IS high THEN fan IS on"
    - "IF NOT pressure IS low THEN valve IS open"
    - "IF x IS low THEN y = 0.5*x + 1" (Sugeno)
    
    Parameters
    ----------
    text : str
        Rule in natural language format
    weight : float, optional
        Rule weight/importance (default: 1.0)
    
    Attributes
    ----------
    antecedent : List[Condition]
        List of input conditions
    operators : List[Operator]
        Operators connecting conditions (AND/OR)
    consequent : Consequent
        Rule output
    alternative_consequent : Optional[Consequent]
        ELSE clause consequent (optional)
    weight : float
        Rule weight
    rule_type : RuleType
        MAMDANI or SUGENO
    original_text : str
        Original rule text
    
    Examples
    --------
    Basic Mamdani rule:
    
    >>> rule = Rule("IF speed IS high THEN brake IS strong")
    >>> rule.antecedent
    [Condition(speed, high, negated=False)]
    >>> rule.consequent
    Consequent(brake, strong, MAMDANI)
    
    Rule with AND operator:
    
    >>> rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
    >>> len(rule.antecedent)
    2
    >>> rule.operators
    [<Operator.AND: 'AND'>]
    
    Rule with OR operator:
    
    >>> rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
    >>> rule.operators
    [<Operator.OR: 'OR'>]
    
    Rule with NOT:
    
    >>> rule = Rule("IF NOT pressure IS low THEN valve IS open")
    >>> rule.antecedent[0].negated
    True
    
    Rule with ELSE clause:
    
    >>> rule = Rule("IF temp IS hot THEN fan IS high ELSE fan IS low")
    >>> rule.alternative_consequent
    Consequent(fan, low, MAMDANI)
    
    Sugeno rule:
    
    >>> rule = Rule("IF x IS low THEN y = 0.5*x + 1")
    >>> rule.rule_type
    <RuleType.SUGENO: 'SUGENO'>
    >>> rule.consequent.expression
    '0.5*x + 1'
    
    Weighted rule:
    
    >>> rule = Rule("IF speed IS high THEN brake IS strong", weight=0.8)
    >>> rule.weight
    0.8
    
    Evaluating a rule:
    
    >>> rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
    >>> inputs = {
    ...     'speed': {'high': 0.8, 'medium': 0.2, 'low': 0.0},
    ...     'distance': {'small': 0.6, 'medium': 0.3, 'large': 0.1}
    ... }
    >>> activation, consequent = rule.evaluate(inputs)
    >>> activation  # min(0.8, 0.6) = 0.6 (AND operator)
    0.6
    >>> consequent
    ('brake', 'strong')
    """
    
    def __init__(self, text: str, weight: float = 1.0):
        """
        Initialize a fuzzy rule from natural language text.
        
        Parameters
        ----------
        text : str
            Rule in natural language (e.g., "IF x IS high THEN y IS low")
        weight : float, optional
            Rule weight/importance, must be in [0, 1] (default: 1.0)
        
        Raises
        ------
        ValueError
            If rule text cannot be parsed or weight is invalid
        """
        if not 0 <= weight <= 1:
            raise ValueError(f"Rule weight must be in [0, 1], got {weight}")
        
        self.original_text = text.strip()
        self.weight = weight
        self.antecedent: List[Condition] = []
        self.operators: List[Operator] = []
        self.consequent: Optional[Consequent] = None
        self.alternative_consequent: Optional[Consequent] = None
        self.rule_type: RuleType = RuleType.MAMDANI
        
        self._parse(text)
    
    def _parse(self, text: str) -> None:
        """
        Parse rule text into antecedent and consequent.
        
        Parameters
        ----------
        text : str
            Rule text to parse
        
        Raises
        ------
        ValueError
            If rule format is invalid
        """
        text = text.strip()
        
        # Check for IF...THEN structure
        if_match = re.search(r'\bIF\b', text, re.IGNORECASE)
        then_match = re.search(r'\bTHEN\b', text, re.IGNORECASE)
        
        if not if_match or not then_match:
            raise ValueError(f"Rule must contain 'IF' and 'THEN' keywords: {text}")
        
        # Extract antecedent (between IF and THEN)
        antecedent_text = text[if_match.end():then_match.start()].strip()
        
        # Extract consequent (after THEN)
        consequent_text = text[then_match.end():].strip()
        
        # Check for ELSE clause
        else_match = re.search(r'\bELSE\b', consequent_text, re.IGNORECASE)
        alternative_text = None
        if else_match:
            alternative_text = consequent_text[else_match.end():].strip()
            consequent_text = consequent_text[:else_match.start()].strip()
        
        # Parse antecedent
        self._parse_antecedent(antecedent_text)
        
        # Parse consequent
        self.consequent = self._parse_consequent(consequent_text)
        if alternative_text:
            self.alternative_consequent = self._parse_consequent(alternative_text)
        
        # Determine rule type
        if self.consequent.rule_type == RuleType.SUGENO:
            self.rule_type = RuleType.SUGENO
    
    def _parse_antecedent(self, text: str) -> None:
        """
        Parse antecedent into conditions and operators.
        
        Parameters
        ----------
        text : str
            Antecedent text (e.g., "speed IS high AND distance IS small")
        """
        # Split by AND/OR operators while preserving them
        parts = re.split(r'\b(AND|OR)\b', text, flags=re.IGNORECASE)
        
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            
            # Check if it's an operator
            if part.upper() in ['AND', 'OR']:
                self.operators.append(Operator[part.upper()])
            else:
                # Parse condition
                condition = self._parse_condition(part)
                self.antecedent.append(condition)
    
    def _parse_condition(self, text: str) -> Condition:
        """
        Parse a single condition.
        
        Parameters
        ----------
        text : str
            Condition text (e.g., "speed IS high" or "NOT pressure IS low")
        
        Returns
        -------
        Condition
            Parsed condition object
        
        Raises
        ------
        ValueError
            If condition format is invalid
        """
        text = text.strip()
        negated = False
        
        # Check for NOT
        not_match = re.match(r'\bNOT\b\s+(.+)', text, re.IGNORECASE)
        if not_match:
            negated = True
            text = not_match.group(1).strip()
        
        # Parse "variable IS membership_function"
        is_match = re.match(r'(\w+)\s+IS\s+(\w+)', text, re.IGNORECASE)
        if not is_match:
            raise ValueError(f"Invalid condition format: '{text}'. Expected 'variable IS membership_function'")
        
        variable = is_match.group(1).strip()
        mf = is_match.group(2).strip()
        
        return Condition(variable=variable, membership_function=mf, negated=negated)
    
    def _parse_consequent(self, text: str) -> Consequent:
        """
        Parse consequent (THEN clause).
        
        Parameters
        ----------
        text : str
            Consequent text (e.g., "brake IS strong" or "y = 0.5*x + 1")
        
        Returns
        -------
        Consequent
            Parsed consequent object
        
        Raises
        ------
        ValueError
            If consequent format is invalid
        """
        text = text.strip()
        
        # Check for Sugeno-style (variable = expression)
        sugeno_match = re.match(r'(\w+)\s*=\s*(.+)', text)
        if sugeno_match:
            variable = sugeno_match.group(1).strip()
            expression = sugeno_match.group(2).strip()
            return Consequent(
                variable=variable,
                expression=expression,
                rule_type=RuleType.SUGENO
            )
        
        # Check for Mamdani-style (variable IS membership_function)
        mamdani_match = re.match(r'(\w+)\s+IS\s+(\w+)', text, re.IGNORECASE)
        if mamdani_match:
            variable = mamdani_match.group(1).strip()
            mf = mamdani_match.group(2).strip()
            return Consequent(
                variable=variable,
                membership_function=mf,
                rule_type=RuleType.MAMDANI
            )
        
        raise ValueError(f"Invalid consequent format: '{text}'. Expected 'variable IS mf' or 'variable = expression'")
    
    def evaluate(
        self,
        inputs: Dict[str, Dict[str, float]],
        t_norm: str = 'min',
        s_norm: str = 'max',
        input_values: Optional[Dict[str, float]] = None
    ) -> Tuple[float, Tuple[str, Union[str, float]]]:
        """
        Evaluate the rule given fuzzified inputs.
        
        Parameters
        ----------
        inputs : dict
            Fuzzified inputs in the form:
            {
                'variable_name': {
                    'mf_name': membership_value,
                    ...
                },
                ...
            }
        t_norm : str, optional
            T-norm for AND operator: 'min' or 'product' (default: 'min')
        s_norm : str, optional
            S-norm for OR operator: 'max' or 'sum' (default: 'max')
        input_values : dict, optional
            Crisp input values for Sugeno rules (e.g., {'x': 5.0})
            Required if rule is Sugeno-type
        
        Returns
        -------
        activation : float
            Rule activation strength (firing strength)
        consequent : tuple
            For Mamdani: (variable_name, membership_function_name)
            For Sugeno: (variable_name, crisp_output_value)
        
        Raises
        ------
        ValueError
            If required inputs are missing or input_values needed for Sugeno
        KeyError
            If referenced variable or MF not found in inputs
        
        Examples
        --------
        >>> rule = Rule("IF speed IS high AND distance IS small THEN brake IS strong")
        >>> inputs = {
        ...     'speed': {'high': 0.8, 'medium': 0.2, 'low': 0.0},
        ...     'distance': {'small': 0.6, 'medium': 0.3, 'large': 0.1}
        ... }
        >>> activation, (var, mf) = rule.evaluate(inputs)
        >>> activation
        0.6
        >>> var, mf
        ('brake', 'strong')
        
        >>> # OR operator
        >>> rule = Rule("IF temp IS hot OR humidity IS high THEN fan IS on")
        >>> inputs = {
        ...     'temp': {'hot': 0.3, 'warm': 0.7},
        ...     'humidity': {'high': 0.9, 'low': 0.1}
        ... }
        >>> activation, _ = rule.evaluate(inputs)
        >>> activation  # max(0.3, 0.9) = 0.9
        0.9
        
        >>> # Sugeno rule
        >>> rule = Rule("IF x IS low THEN y = 0.5*x + 1")
        >>> inputs = {'x': {'low': 0.8, 'high': 0.2}}
        >>> input_values = {'x': 2.0}
        >>> activation, (var, value) = rule.evaluate(inputs, input_values=input_values)
        >>> activation
        0.8
        >>> value  # 0.5*2 + 1 = 2.0
        2.0
        """
        # Evaluate each condition
        condition_values = []
        for condition in self.antecedent:
            # Get membership value for this condition
            if condition.variable not in inputs:
                raise KeyError(f"Variable '{condition.variable}' not found in inputs")
            
            var_memberships = inputs[condition.variable]
            
            if condition.membership_function not in var_memberships:
                raise KeyError(
                    f"Membership function '{condition.membership_function}' "
                    f"not found for variable '{condition.variable}'"
                )
            
            value = var_memberships[condition.membership_function]
            
            # Apply negation if needed
            if condition.negated:
                value = 1.0 - value
            
            condition_values.append(value)
        
        # Combine conditions using operators
        activation = condition_values[0]
        for i, op in enumerate(self.operators):
            next_value = condition_values[i + 1]
            
            if op == Operator.AND:
                if t_norm == 'min':
                    activation = min(activation, next_value)
                elif t_norm == 'product':
                    activation = activation * next_value
                else:
                    raise ValueError(f"Unknown t-norm: {t_norm}")
            
            elif op == Operator.OR:
                if s_norm == 'max':
                    activation = max(activation, next_value)
                elif s_norm == 'sum':
                    activation = activation + next_value - activation * next_value
                else:
                    raise ValueError(f"Unknown s-norm: {s_norm}")
        
        # Apply rule weight
        activation = activation * self.weight
        
        # Determine which consequent to use (for ELSE clauses)
        # For now, always use primary consequent
        # (ELSE clause support can be extended based on activation threshold)
        active_consequent = self.consequent
        
        # Prepare output
        if active_consequent.rule_type == RuleType.MAMDANI:
            output = (active_consequent.variable, active_consequent.membership_function)
        else:
            # Sugeno: evaluate expression
            if input_values is None:
                raise ValueError("input_values required for Sugeno-type rules")
            
            output_value = self._evaluate_sugeno_expression(
                active_consequent.expression,
                input_values
            )
            output = (active_consequent.variable, output_value)
        
        return activation, output
    
    def _evaluate_sugeno_expression(
        self,
        expression: str,
        input_values: Dict[str, float]
    ) -> float:
        """
        Evaluate a Sugeno consequent expression.
        
        Parameters
        ----------
        expression : str
            Mathematical expression (e.g., "0.5*x + 1" or "x + y")
        input_values : dict
            Crisp input values (e.g., {'x': 5.0, 'y': 3.0})
        
        Returns
        -------
        float
            Evaluated result
        
        Examples
        --------
        >>> rule = Rule("IF x IS low THEN y = 0.5*x + 1")
        >>> result = rule._evaluate_sugeno_expression("0.5*x + 1", {'x': 4.0})
        >>> result
        3.0
        """
        # Simple expression evaluator
        # Replace variable names with their values
        expr = expression
        for var, value in input_values.items():
            # Replace whole word occurrences
            expr = re.sub(r'\b' + var + r'\b', str(value), expr)
        
        # Safely evaluate the expression
        try:
            # Use eval with restricted namespace for safety
            result = eval(expr, {"__builtins__": {}}, {})
            return float(result)
        except Exception as e:
            raise ValueError(f"Failed to evaluate expression '{expression}': {e}")
    
    def __str__(self) -> str:
        """String representation of the rule."""
        return self.original_text
    
    def __repr__(self) -> str:
        """Detailed representation of the rule."""
        return (
            f"Rule(antecedent={self.antecedent}, "
            f"operators={self.operators}, "
            f"consequent={self.consequent}, "
            f"weight={self.weight}, "
            f"type={self.rule_type.value})"
        )


class RuleBase:
    """
    Collection of fuzzy rules for inference.
    
    Manages multiple rules and provides batch evaluation.
    
    Parameters
    ----------
    rules : list of Rule, optional
        Initial rules to add
    
    Examples
    --------
    >>> rb = RuleBase()
    >>> rb.add_rule(Rule("IF speed IS high THEN brake IS strong"))
    >>> rb.add_rule(Rule("IF speed IS low THEN brake IS weak"))
    >>> len(rb)
    2
    """
    
    def __init__(self, rules: Optional[List[Rule]] = None):
        """Initialize rule base."""
        self.rules: List[Rule] = rules or []
    
    def add_rule(self, rule: Rule) -> None:
        """Add a rule to the rule base."""
        self.rules.append(rule)
    
    def add_rules(self, rules: List[Rule]) -> None:
        """Add multiple rules to the rule base."""
        self.rules.extend(rules)
    
    def evaluate_all(
        self,
        inputs: Dict[str, Dict[str, float]],
        t_norm: str = 'min',
        s_norm: str = 'max',
        input_values: Optional[Dict[str, float]] = None
    ) -> List[Tuple[float, Tuple[str, Union[str, float]]]]:
        """
        Evaluate all rules in the rule base.
        
        Parameters
        ----------
        inputs : dict
            Fuzzified inputs
        t_norm : str
            T-norm for AND
        s_norm : str
            S-norm for OR
        input_values : dict, optional
            Crisp values for Sugeno rules
        
        Returns
        -------
        list of (activation, consequent)
            Results from all rules
        """
        results = []
        for rule in self.rules:
            try:
                result = rule.evaluate(inputs, t_norm, s_norm, input_values)
                results.append(result)
            except (KeyError, ValueError) as e:
                # Skip rules that can't be evaluated with current inputs
                continue
        return results
    
    def __len__(self) -> int:
        """Return number of rules in the rule base."""
        return len(self.rules)
    
    def __getitem__(self, index: int) -> Rule:
        """Get rule by index."""
        return self.rules[index]
    
    def __iter__(self):
        """Iterate over rules."""
        return iter(self.rules)
    
    def __str__(self) -> str:
        """String representation of rule base."""
        return f"RuleBase with {len(self)} rules"
    
    def __repr__(self) -> str:
        """Detailed representation."""
        rules_str = "\n  ".join(str(rule) for rule in self.rules)
        return f"RuleBase(\n  {rules_str}\n)"


__all__ = [
    'Rule',
    'RuleBase',
    'Condition',
    'Consequent',
    'Operator',
    'RuleType',
]
