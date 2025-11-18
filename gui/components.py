"""
Streamlit UI Components for Fuzzy Logic GUI

This module provides reusable UI components for building fuzzy logic systems
in Streamlit. Each component is self-contained and returns structured data.
"""

import streamlit as st
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from fuzzy_toolbox import FuzzySet
from fuzzy_toolbox.rules import Rule


def mf_editor_component(
    var_name: str,
    universe: np.ndarray,
    key_prefix: str = "mf_editor"
) -> Dict[str, Tuple[str, List]]:
    """
    Interactive membership function editor component.
    
    Allows users to create multiple membership functions for a variable
    using different MF types (triangular, trapezoidal, gaussian, etc.).
    
    Parameters
    ----------
    var_name : str
        Name of the variable (e.g., 'temperature', 'speed')
    universe : np.ndarray
        Universe of discourse
    key_prefix : str, optional
        Prefix for Streamlit widget keys to avoid conflicts
    
    Returns
    -------
    dict
        Dictionary mapping MF names to (type, parameters) tuples
        Example: {'cold': ('trimf', [0, 0, 50]), 'hot': ('trimf', [50, 100, 100])}
    
    Examples
    --------
    >>> import numpy as np
    >>> universe = np.linspace(0, 100, 101)
    >>> mfs = mf_editor_component('temperature', universe)
    >>> # User creates MFs via UI
    >>> print(mfs)
    {'cold': ('trimf', [0, 0, 50]), 'hot': ('trimf', [50, 100, 100])}
    """
    with st.expander(f"📊 Membership Functions for '{var_name}'", expanded=True):
        # Initialize session state for this variable's MFs
        state_key = f"{key_prefix}_{var_name}_mfs"
        if state_key not in st.session_state:
            st.session_state[state_key] = {}
        
        # Get universe bounds
        u_min, u_max = float(universe.min()), float(universe.max())
        
        # Controls in columns
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            mf_name = st.text_input(
                "MF Name",
                value="",
                placeholder="e.g., cold, medium, hot",
                key=f"{key_prefix}_{var_name}_name"
            )
        
        with col2:
            mf_type = st.selectbox(
                "MF Type",
                options=['trimf', 'trapmf', 'gaussmf', 'singleton', 'custom'],
                format_func=lambda x: {
                    'trimf': 'Triangular',
                    'trapmf': 'Trapezoidal',
                    'gaussmf': 'Gaussian',
                    'singleton': 'Singleton',
                    'custom': 'Custom Points'
                }[x],
                key=f"{key_prefix}_{var_name}_type"
            )
        
        with col3:
            st.write("")  # Spacing
            st.write("")  # Spacing
        
        # Parameter inputs based on MF type
        st.write("**Parameters:**")
        
        if mf_type == 'trimf':
            cols = st.columns(3)
            with cols[0]:
                a = st.number_input("a (left)", value=u_min, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_tri_a")
            with cols[1]:
                b = st.number_input("b (peak)", value=(u_min + u_max) / 2, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_tri_b")
            with cols[2]:
                c = st.number_input("c (right)", value=u_max, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_tri_c")
            params = [a, b, c]
        
        elif mf_type == 'trapmf':
            cols = st.columns(4)
            with cols[0]:
                a = st.number_input("a (left)", value=u_min, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_trap_a")
            with cols[1]:
                b = st.number_input("b (left peak)", value=(u_min + u_max) / 3, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_trap_b")
            with cols[2]:
                c = st.number_input("c (right peak)", value=2 * (u_min + u_max) / 3, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_trap_c")
            with cols[3]:
                d = st.number_input("d (right)", value=u_max, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_trap_d")
            params = [a, b, c, d]
        
        elif mf_type == 'gaussmf':
            cols = st.columns(2)
            with cols[0]:
                mean = st.number_input("Mean (μ)", value=(u_min + u_max) / 2, min_value=u_min, max_value=u_max,
                                      key=f"{key_prefix}_{var_name}_gauss_mean")
            with cols[1]:
                sigma = st.number_input("Std Dev (σ)", value=(u_max - u_min) / 6, min_value=0.01,
                                       key=f"{key_prefix}_{var_name}_gauss_sigma")
            params = [mean, sigma]
        
        elif mf_type == 'singleton':
            value = st.number_input("Value", value=(u_min + u_max) / 2, min_value=u_min, max_value=u_max,
                                   key=f"{key_prefix}_{var_name}_singleton_val")
            params = [value]
        
        else:  # custom
            st.info("Enter custom points as comma-separated values")
            cols = st.columns(2)
            with cols[0]:
                x_str = st.text_input("X values", value=f"{u_min}, {(u_min+u_max)/2}, {u_max}",
                                     key=f"{key_prefix}_{var_name}_custom_x")
            with cols[1]:
                mu_str = st.text_input("μ values", value="0, 1, 0",
                                      key=f"{key_prefix}_{var_name}_custom_mu")
            
            try:
                x_vals = [float(x.strip()) for x in x_str.split(',')]
                mu_vals = [float(m.strip()) for m in mu_str.split(',')]
                params = [x_vals, mu_vals]
            except:
                st.error("Invalid custom point format")
                params = [[u_min, u_max], [0, 0]]
        
        # Add MF button
        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("➕ Add MF", key=f"{key_prefix}_{var_name}_add", use_container_width=True):
                if mf_name and mf_name.strip():
                    st.session_state[state_key][mf_name.strip()] = (mf_type, params)
                    st.success(f"Added '{mf_name}'")
                    st.rerun()
                else:
                    st.error("Please enter a name")
        
        # Display existing MFs
        if st.session_state[state_key]:
            st.write("**Current Membership Functions:**")
            for mf_n, (mf_t, mf_p) in st.session_state[state_key].items():
                col1, col2, col3 = st.columns([2, 3, 1])
                with col1:
                    st.write(f"**{mf_n}**")
                with col2:
                    st.write(f"{mf_t}: {mf_p}")
                with col3:
                    if st.button("🗑️", key=f"{key_prefix}_{var_name}_del_{mf_n}"):
                        del st.session_state[state_key][mf_n]
                        st.rerun()
        else:
            st.info("No membership functions defined yet")
    
    return st.session_state[state_key].copy()


def fuzzy_set_selector(
    label: str,
    fuzzy_vars: Dict[str, Dict[str, FuzzySet]],
    key: str = "fs_selector"
) -> Optional[Tuple[str, str, FuzzySet]]:
    """
    Selector for choosing a fuzzy set from available variables.
    
    Presents a two-level selection: first choose the variable,
    then choose the specific membership function.
    
    Parameters
    ----------
    label : str
        Label for the selector
    fuzzy_vars : dict
        Dictionary mapping variable names to their MF dictionaries
        Example: {'temp': {'cold': FuzzySet(...), 'hot': FuzzySet(...)}}
    key : str, optional
        Unique key for Streamlit widget
    
    Returns
    -------
    tuple or None
        (variable_name, mf_name, FuzzySet) if selection is valid, None otherwise
    
    Examples
    --------
    >>> fuzzy_vars = {
    ...     'temperature': {'cold': FuzzySet(...), 'hot': FuzzySet(...)},
    ...     'humidity': {'low': FuzzySet(...), 'high': FuzzySet(...)}
    ... }
    >>> selection = fuzzy_set_selector("Choose input", fuzzy_vars)
    >>> if selection:
    ...     var_name, mf_name, fs = selection
    ...     print(f"Selected {var_name}.{mf_name}")
    """
    if not fuzzy_vars:
        st.warning(f"{label}: No fuzzy variables available")
        return None
    
    col1, col2 = st.columns(2)
    
    with col1:
        var_name = st.selectbox(
            "Variable",
            options=list(fuzzy_vars.keys()),
            key=f"{key}_var"
        )
    
    with col2:
        if var_name and var_name in fuzzy_vars:
            mf_options = list(fuzzy_vars[var_name].keys())
            if mf_options:
                mf_name = st.selectbox(
                    "Membership Function",
                    options=mf_options,
                    key=f"{key}_mf"
                )
                
                if mf_name:
                    return (var_name, mf_name, fuzzy_vars[var_name][mf_name])
    
    return None


def rule_editor_component(
    existing_vars: List[str],
    existing_mfs: Dict[str, List[str]],
    key_prefix: str = "rule_editor",
    return_type: str = "text"
) -> Union[List[str], List[Rule]]:
    """
    Interactive rule editor component.
    
    Allows users to create fuzzy rules using either a visual builder
    or direct text input. Supports both Mamdani and Sugeno rule formats.
    
    Parameters
    ----------
    existing_vars : list of str
        List of available variable names
    existing_mfs : dict
        Mapping of variable names to their MF names
        Example: {'temp': ['cold', 'hot'], 'fan': ['slow', 'fast']}
    key_prefix : str, optional
        Prefix for widget keys
    return_type : str, optional
        'text' to return rule strings, 'objects' to return Rule instances
    
    Returns
    -------
    list
        List of rule strings or Rule objects
    
    Examples
    --------
    >>> vars = ['temperature', 'fan_speed']
    >>> mfs = {'temperature': ['cold', 'hot'], 'fan_speed': ['slow', 'fast']}
    >>> rules = rule_editor_component(vars, mfs)
    >>> print(rules)
    ['IF temperature IS cold THEN fan_speed IS slow',
     'IF temperature IS hot THEN fan_speed IS fast']
    """
    with st.expander("📜 Fuzzy Rules", expanded=True):
        # Initialize session state
        state_key = f"{key_prefix}_rules"
        if state_key not in st.session_state:
            st.session_state[state_key] = []
        
        # Choose input method
        input_method = st.radio(
            "Input Method",
            options=['Visual Builder', 'Text Input'],
            horizontal=True,
            key=f"{key_prefix}_method"
        )
        
        if input_method == 'Visual Builder':
            st.write("**Build Rule:**")
            
            # Separate input and output variables
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**IF (Antecedent)**")
                
                # Number of conditions
                num_conditions = st.number_input(
                    "Number of conditions",
                    min_value=1,
                    max_value=5,
                    value=1,
                    key=f"{key_prefix}_num_conditions"
                )
                
                conditions = []
                operators = []
                
                for i in range(int(num_conditions)):
                    st.write(f"*Condition {i+1}:*")
                    c1, c2 = st.columns(2)
                    
                    with c1:
                        var = st.selectbox(
                            "Variable",
                            options=existing_vars if existing_vars else ["No variables"],
                            key=f"{key_prefix}_cond_var_{i}"
                        )
                    
                    with c2:
                        if var in existing_mfs and existing_mfs[var]:
                            mf = st.selectbox(
                                "IS",
                                options=existing_mfs[var],
                                key=f"{key_prefix}_cond_mf_{i}"
                            )
                            conditions.append(f"{var} IS {mf}")
                        else:
                            st.warning("No MFs available")
                    
                    # Operator between conditions (except for last)
                    if i < num_conditions - 1:
                        op = st.selectbox(
                            "Operator",
                            options=['AND', 'OR'],
                            key=f"{key_prefix}_op_{i}"
                        )
                        operators.append(op)
            
            with col2:
                st.write("**THEN (Consequent)**")
                
                # Consequent type
                consequent_type = st.radio(
                    "Type",
                    options=['Mamdani (MF)', 'Sugeno (Function)'],
                    key=f"{key_prefix}_cons_type"
                )
                
                if consequent_type == 'Mamdani (MF)':
                    c1, c2 = st.columns(2)
                    with c1:
                        out_var = st.selectbox(
                            "Output Variable",
                            options=existing_vars if existing_vars else ["No variables"],
                            key=f"{key_prefix}_out_var"
                        )
                    with c2:
                        if out_var in existing_mfs and existing_mfs[out_var]:
                            out_mf = st.selectbox(
                                "IS",
                                options=existing_mfs[out_var],
                                key=f"{key_prefix}_out_mf"
                            )
                            consequent = f"{out_var} IS {out_mf}"
                        else:
                            st.warning("No MFs available")
                            consequent = ""
                else:
                    # Sugeno consequent
                    c1, c2 = st.columns(2)
                    with c1:
                        out_var = st.text_input(
                            "Output Name",
                            value="output",
                            key=f"{key_prefix}_sugeno_name"
                        )
                    with c2:
                        func = st.text_input(
                            "Function",
                            value="0",
                            placeholder="e.g., 10 or 2*x + 3*y",
                            key=f"{key_prefix}_sugeno_func"
                        )
                    consequent = f"{out_var} = {func}"
            
            # Build rule string
            if conditions and consequent:
                # Combine conditions with operators
                antecedent = conditions[0]
                for i, op in enumerate(operators):
                    if i + 1 < len(conditions):
                        antecedent += f" {op} {conditions[i+1]}"
                
                rule_text = f"IF {antecedent} THEN {consequent}"
                
                # Show preview
                st.info(f"**Preview:** {rule_text}")
                
                # Add rule button
                if st.button("➕ Add Rule", key=f"{key_prefix}_add_visual"):
                    st.session_state[state_key].append(rule_text)
                    st.success("Rule added!")
                    st.rerun()
        
        else:  # Text Input
            st.write("**Enter Rule(s) Directly:**")
            st.caption("Format: IF condition THEN consequent")
            st.caption("Examples:")
            st.caption("- Mamdani: IF temp IS cold THEN fan IS slow")
            st.caption("- Sugeno: IF temp IS hot THEN output = 2*temp + 10")
            
            rule_text = st.text_area(
                "Rule Text",
                height=100,
                placeholder="IF temperature IS cold THEN fan_speed IS slow",
                key=f"{key_prefix}_text_input"
            )
            
            if st.button("➕ Add Rule", key=f"{key_prefix}_add_text"):
                if rule_text.strip():
                    st.session_state[state_key].append(rule_text.strip())
                    st.success("Rule added!")
                    st.rerun()
        
        # Display existing rules
        st.write("---")
        st.write(f"**Current Rules ({len(st.session_state[state_key])}):**")
        
        if st.session_state[state_key]:
            for idx, rule in enumerate(st.session_state[state_key]):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.write(f"{idx + 1}. {rule}")
                with col2:
                    if st.button("🗑️", key=f"{key_prefix}_del_rule_{idx}"):
                        st.session_state[state_key].pop(idx)
                        st.rerun()
            
            # Clear all button
            if st.button("🗑️ Clear All Rules", key=f"{key_prefix}_clear_all"):
                st.session_state[state_key] = []
                st.rerun()
        else:
            st.info("No rules defined yet")
    
    # Return rules in requested format
    if return_type == 'text':
        return st.session_state[state_key].copy()
    else:  # 'objects'
        # Convert to Rule objects
        try:
            from fuzzy_toolbox.rules import Rule
            return [Rule(rule_text) for rule_text in st.session_state[state_key]]
        except Exception as e:
            st.error(f"Error creating Rule objects: {e}")
            return st.session_state[state_key].copy()


def defuzz_selector(
    key: str = "defuzz_selector",
    include_method: bool = True,
    include_advanced: bool = True
) -> Dict[str, Any]:
    """
    Defuzzification method selector component.
    
    Allows users to choose defuzzification method and configure
    advanced settings like resolution and tolerance.
    
    Parameters
    ----------
    key : str, optional
        Unique key for widget
    include_method : bool, optional
        Whether to include method selection (default: True)
    include_advanced : bool, optional
        Whether to include advanced settings (default: True)
    
    Returns
    -------
    dict
        Configuration dictionary with keys:
        - 'method': defuzzification method name
        - 'resolution': number of points for defuzzification
        - 'tolerance': numerical tolerance
    
    Examples
    --------
    >>> config = defuzz_selector()
    >>> print(config)
    {'method': 'centroid', 'resolution': 1000, 'tolerance': 1e-6}
    """
    config = {}
    
    if include_method:
        method = st.selectbox(
            "Defuzzification Method",
            options=['centroid', 'bisector', 'mom', 'som', 'lom'],
            format_func=lambda x: {
                'centroid': 'Centroid (Center of Gravity)',
                'bisector': 'Bisector',
                'mom': 'Mean of Maximum',
                'som': 'Smallest of Maximum',
                'lom': 'Largest of Maximum'
            }[x],
            key=f"{key}_method",
            help="Method used to convert fuzzy output to crisp value"
        )
        config['method'] = method
        
        # Show description
        descriptions = {
            'centroid': "Computes the center of area under the membership function curve. Most common method.",
            'bisector': "Finds the vertical line that divides the area into two equal parts.",
            'mom': "Takes the average of all points with maximum membership.",
            'som': "Returns the smallest value with maximum membership.",
            'lom': "Returns the largest value with maximum membership."
        }
        st.caption(f"ℹ️ {descriptions[method]}")
    
    if include_advanced:
        with st.expander("⚙️ Advanced Settings"):
            col1, col2 = st.columns(2)
            
            with col1:
                resolution = st.number_input(
                    "Resolution",
                    min_value=100,
                    max_value=10000,
                    value=1000,
                    step=100,
                    key=f"{key}_resolution",
                    help="Number of points to evaluate for defuzzification"
                )
                config['resolution'] = resolution
            
            with col2:
                tolerance = st.select_slider(
                    "Tolerance",
                    options=[1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3],
                    value=1e-6,
                    format_func=lambda x: f"{x:.0e}",
                    key=f"{key}_tolerance",
                    help="Numerical tolerance for calculations"
                )
                config['tolerance'] = tolerance
    
    return config


def inference_engine_selector(
    key: str = "engine_selector"
) -> Dict[str, Any]:
    """
    Inference engine configuration component.
    
    Allows selection between Mamdani and Sugeno inference
    and configuration of engine-specific parameters.
    
    Parameters
    ----------
    key : str, optional
        Unique key for widget
    
    Returns
    -------
    dict
        Configuration with keys:
        - 'engine': 'mamdani' or 'sugeno'
        - 'implication_method': for Mamdani
        - 'aggregation_method': for Mamdani
        - 'and_operator': for Sugeno
        - 'or_operator': for Sugeno
    
    Examples
    --------
    >>> config = inference_engine_selector()
    >>> print(config['engine'])
    'mamdani'
    """
    config = {}
    
    engine = st.radio(
        "Inference Engine",
        options=['mamdani', 'sugeno'],
        format_func=lambda x: x.capitalize(),
        horizontal=True,
        key=f"{key}_engine",
        help="Mamdani: Uses fuzzy sets for outputs. Sugeno: Uses functions for outputs."
    )
    config['engine'] = engine
    
    with st.expander(f"⚙️ {engine.capitalize()} Settings"):
        if engine == 'mamdani':
            col1, col2 = st.columns(2)
            
            with col1:
                impl = st.selectbox(
                    "Implication Method",
                    options=['min', 'prod'],
                    format_func=lambda x: {
                        'min': 'Minimum (Mamdani)',
                        'prod': 'Product (Larsen)'
                    }[x],
                    key=f"{key}_impl"
                )
                config['implication_method'] = impl
            
            with col2:
                aggr = st.selectbox(
                    "Aggregation Method",
                    options=['max', 'sum', 'probor'],
                    format_func=lambda x: {
                        'max': 'Maximum',
                        'sum': 'Bounded Sum',
                        'probor': 'Probabilistic OR'
                    }[x],
                    key=f"{key}_aggr"
                )
                config['aggregation_method'] = aggr
        
        else:  # sugeno
            col1, col2 = st.columns(2)
            
            with col1:
                and_op = st.selectbox(
                    "AND Operator",
                    options=['min', 'prod'],
                    format_func=lambda x: {
                        'min': 'Minimum',
                        'prod': 'Product'
                    }[x],
                    key=f"{key}_and"
                )
                config['and_operator'] = and_op
            
            with col2:
                or_op = st.selectbox(
                    "OR Operator",
                    options=['max', 'probor'],
                    format_func=lambda x: {
                        'max': 'Maximum',
                        'probor': 'Probabilistic OR'
                    }[x],
                    key=f"{key}_or"
                )
                config['or_operator'] = or_op
    
    return config


def crisp_input_component(
    variables: List[str],
    universes: Dict[str, np.ndarray],
    key_prefix: str = "crisp_input"
) -> Dict[str, float]:
    """
    Component for entering crisp input values.
    
    Provides sliders or number inputs for each input variable.
    
    Parameters
    ----------
    variables : list of str
        List of input variable names
    universes : dict
        Mapping of variable names to their universes
    key_prefix : str, optional
        Prefix for widget keys
    
    Returns
    -------
    dict
        Mapping of variable names to crisp input values
    
    Examples
    --------
    >>> vars = ['temperature', 'humidity']
    >>> universes = {
    ...     'temperature': np.linspace(0, 40, 100),
    ...     'humidity': np.linspace(0, 100, 100)
    ... }
    >>> inputs = crisp_input_component(vars, universes)
    >>> print(inputs)
    {'temperature': 25.0, 'humidity': 60.0}
    """
    st.write("**Input Values:**")
    
    inputs = {}
    
    for var in variables:
        if var in universes:
            u = universes[var]
            u_min, u_max = float(u.min()), float(u.max())
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                value = st.slider(
                    var.replace('_', ' ').title(),
                    min_value=u_min,
                    max_value=u_max,
                    value=(u_min + u_max) / 2,
                    key=f"{key_prefix}_{var}_slider"
                )
            
            with col2:
                value = st.number_input(
                    "Value",
                    min_value=u_min,
                    max_value=u_max,
                    value=value,
                    key=f"{key_prefix}_{var}_input",
                    label_visibility="collapsed"
                )
            
            inputs[var] = value
        else:
            st.warning(f"No universe defined for '{var}'")
    
    return inputs


__all__ = [
    'mf_editor_component',
    'fuzzy_set_selector',
    'rule_editor_component',
    'defuzz_selector',
    'inference_engine_selector',
    'crisp_input_component'
]
