"""
Fuzzy Logic Toolbox - Interactive Web Application

A comprehensive Streamlit-based GUI for designing, testing, and simulating
fuzzy logic systems with support for Mamdani and Sugeno inference.

Author: Fuzzy Toolbox Team
Date: November 2025
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import io
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import fuzzy toolbox modules
from fuzzy_toolbox import (
    FuzzySet,
    create_universe,
    build_variable,
    evaluate_case,
    create_fuzzy_variable,
    MamdaniInference,
    SugenoInference,
    defuzz,
    AND, OR, NOT,
    complement,
    intersection_min,
    union_max,
    __version__
)
from fuzzy_toolbox.rules import Rule, RuleBase
from fuzzy_toolbox.viz import plot_mfs, plot_fuzzy_set

# Import GUI components
from gui.components import (
    mf_editor_component,
    fuzzy_set_selector,
    rule_editor_component,
    defuzz_selector,
    inference_engine_selector,
    crisp_input_component
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fuzzy Logic Toolbox",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/fuzzy-toolbox',
        'Report a bug': 'https://github.com/yourusername/fuzzy-toolbox/issues',
        'About': f"""
        # Fuzzy Logic Toolbox
        
        A comprehensive Python library for fuzzy logic systems.
        
        **Features:**
        - Multiple membership function types
        - Mamdani & Sugeno inference
        - Visual rule design
        - Interactive simulation
        
        Version: {__version__}
        """
    }
)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def initialize_session_state():
    """Initialize all session state variables."""
    if 'universes' not in st.session_state:
        st.session_state.universes = {}
    
    if 'fuzzy_variables' not in st.session_state:
        st.session_state.fuzzy_variables = {}
    
    if 'rules' not in st.session_state:
        st.session_state.rules = []
    
    if 'inference_results' not in st.session_state:
        st.session_state.inference_results = None
    
    if 'current_example' not in st.session_state:
        st.session_state.current_example = None

initialize_session_state()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_example(example_name: str):
    """Load a predefined example configuration."""
    examples = {
        "Temperature Control": {
            "variables": {
                "temperature": {
                    "universe": (0, 40, 101),
                    "mfs": {
                        "cold": ("trimf", [0, 0, 20]),
                        "medium": ("trimf", [10, 20, 30]),
                        "hot": ("trimf", [20, 40, 40])
                    }
                },
                "fan_speed": {
                    "universe": (0, 100, 101),
                    "mfs": {
                        "slow": ("trimf", [0, 0, 50]),
                        "medium": ("trimf", [25, 50, 75]),
                        "fast": ("trimf", [50, 100, 100])
                    }
                }
            },
            "rules": [
                "IF temperature IS cold THEN fan_speed IS slow",
                "IF temperature IS medium THEN fan_speed IS medium",
                "IF temperature IS hot THEN fan_speed IS fast"
            ]
        },
        "Tipping System": {
            "variables": {
                "service": {
                    "universe": (0, 10, 101),
                    "mfs": {
                        "poor": ("trimf", [0, 0, 5]),
                        "good": ("trimf", [0, 5, 10]),
                        "excellent": ("trimf", [5, 10, 10])
                    }
                },
                "food": {
                    "universe": (0, 10, 101),
                    "mfs": {
                        "bad": ("trimf", [0, 0, 5]),
                        "good": ("trimf", [0, 5, 10]),
                        "delicious": ("trimf", [5, 10, 10])
                    }
                },
                "tip": {
                    "universe": (0, 30, 101),
                    "mfs": {
                        "low": ("trimf", [0, 0, 15]),
                        "medium": ("trimf", [5, 15, 25]),
                        "high": ("trimf", [15, 30, 30])
                    }
                }
            },
            "rules": [
                "IF service IS poor OR food IS bad THEN tip IS low",
                "IF service IS good THEN tip IS medium",
                "IF service IS excellent OR food IS delicious THEN tip IS high"
            ]
        },
        "Sugeno Example": {
            "variables": {
                "speed": {
                    "universe": (0, 120, 121),
                    "mfs": {
                        "slow": ("trimf", [0, 0, 60]),
                        "medium": ("trimf", [30, 60, 90]),
                        "fast": ("trimf", [60, 120, 120])
                    }
                }
            },
            "rules": [
                "IF speed IS slow THEN fuel_efficiency = 15",
                "IF speed IS medium THEN fuel_efficiency = 0.3*speed",
                "IF speed IS fast THEN fuel_efficiency = -0.2*speed + 30"
            ]
        }
    }
    
    if example_name in examples:
        example = examples[example_name]
        
        # Clear existing data
        st.session_state.universes = {}
        st.session_state.fuzzy_variables = {}
        st.session_state.rules = example["rules"].copy()
        
        # Load variables
        for var_name, var_data in example["variables"].items():
            u_min, u_max, n = var_data["universe"]
            universe = create_universe(u_min, u_max, n)
            st.session_state.universes[var_name] = universe
            
            fuzzy_var = build_variable(var_name, universe, var_data["mfs"])
            st.session_state.fuzzy_variables[var_name] = fuzzy_var
        
        st.session_state.current_example = example_name
        st.success(f"✅ Loaded example: {example_name}")
        st.rerun()


def export_configuration() -> str:
    """Export current configuration as JSON."""
    config = {
        "universes": {
            name: {
                "min": float(u.min()),
                "max": float(u.max()),
                "points": len(u)
            }
            for name, u in st.session_state.universes.items()
        },
        "variables": {
            var_name: {
                mf_name: {
                    "type": "fuzzy_set",
                    "points": len(fs.universe),
                    "height": float(fs.height())
                }
                for mf_name, fs in mfs.items()
            }
            for var_name, mfs in st.session_state.fuzzy_variables.items()
        },
        "rules": st.session_state.rules
    }
    return json.dumps(config, indent=2)


def plot_to_bytes(fig) -> bytes:
    """Convert matplotlib figure to bytes for download."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()


def main():
    """Main application entry point."""
    
    # ========================================================================
    # SIDEBAR
    # ========================================================================
    
    with st.sidebar:
        st.markdown("# 🧠 Fuzzy Toolbox")
        st.markdown(f"*Version {__version__}*")
        
        st.markdown("---")
        
        st.header("🎯 Quick Start")
        
        # Load examples
        st.subheader("📚 Load Example")
        example_choice = st.selectbox(
            "Choose an example",
            options=["None", "Temperature Control", "Tipping System", "Sugeno Example"],
            key="example_selector"
        )
        
        if st.button("Load Example", use_container_width=True):
            if example_choice != "None":
                load_example(example_choice)
        
        st.markdown("---")
        
        # Universe settings
        st.subheader("🌐 Universe Settings")
        
        with st.expander("Create New Universe", expanded=False):
            var_name = st.text_input("Variable Name", placeholder="e.g., temperature")
            
            col1, col2 = st.columns(2)
            with col1:
                u_min = st.number_input("Min", value=0.0)
            with col2:
                u_max = st.number_input("Max", value=100.0)
            
            u_points = st.slider("Points", min_value=10, max_value=1000, value=101)
            
            if st.button("Create Universe", use_container_width=True):
                if var_name and var_name.strip():
                    universe = create_universe(u_min, u_max, u_points)
                    st.session_state.universes[var_name.strip()] = universe
                    st.session_state.fuzzy_variables[var_name.strip()] = {}
                    st.success(f"Created universe: {var_name.strip()}")
                    st.rerun()
                else:
                    st.error("Please enter a variable name")
        
        # Show existing universes
        if st.session_state.universes:
            st.write("**Active Variables:**")
            for var in st.session_state.universes.keys():
                num_mfs = len(st.session_state.fuzzy_variables.get(var, {}))
                st.write(f"- **{var}** ({num_mfs} MFs)")
        else:
            st.info("No variables created yet")
        
        st.markdown("---")
        
        # Statistics
        st.subheader("📊 System Info")
        st.metric("Variables", len(st.session_state.universes))
        total_mfs = sum(len(mfs) for mfs in st.session_state.fuzzy_variables.values())
        st.metric("Total MFs", total_mfs)
        st.metric("Rules", len(st.session_state.rules))
        
        st.markdown("---")
        
        # Export/Import
        st.subheader("💾 Export/Import")
        
        if st.button("📥 Export Configuration", use_container_width=True):
            config_json = export_configuration()
            st.download_button(
                label="Download JSON",
                data=config_json,
                file_name="fuzzy_config.json",
                mime="application/json",
                use_container_width=True
            )
        
        # Help & Links
        st.markdown("---")
        st.subheader("📖 Help & Resources")
        st.markdown("""
        - [📘 Documentation](https://github.com/yourusername/fuzzy-toolbox)
        - [💡 Examples](https://github.com/yourusername/fuzzy-toolbox/tree/main/examples)
        - [🐛 Report Issues](https://github.com/yourusername/fuzzy-toolbox/issues)
        """)
    
    # ========================================================================
    # MAIN CONTENT
    # ========================================================================
    
    st.title("🧠 Fuzzy Logic Toolbox")
    st.markdown("""
    Welcome to the **Fuzzy Logic Toolbox** - an interactive platform for designing,
    testing, and simulating fuzzy logic systems with both Mamdani and Sugeno inference.
    """)
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎨 Design MFs",
        "🔧 Operations",
        "📜 Rules & Inference",
        "📊 Defuzzification",
        "🎮 Simulation"
    ])
    
    # ========================================================================
    # TAB 1: DESIGN MEMBERSHIP FUNCTIONS
    # ========================================================================
    
    with tab1:
        st.header("🎨 Membership Function Designer")
        st.markdown("""
        Design membership functions for your fuzzy variables. Create universes first in the sidebar,
        then add membership functions here.
        """)
        
        if not st.session_state.universes:
            st.warning("⚠️ No universes defined. Create a universe in the sidebar first!")
        else:
            # Select variable to design
            selected_var = st.selectbox(
                "Select Variable to Design",
                options=list(st.session_state.universes.keys()),
                key="design_var_selector"
            )
            
            if selected_var:
                universe = st.session_state.universes[selected_var]
                
                # MF Editor Component
                mfs_dict = mf_editor_component(selected_var, universe, key_prefix="design")
                
                # Update session state
                if mfs_dict:
                    # Build the fuzzy variable
                    fuzzy_var = build_variable(selected_var, universe, mfs_dict)
                    st.session_state.fuzzy_variables[selected_var] = fuzzy_var
                    
                    # Visualization
                    st.subheader("📈 Visualization")
                    
                    try:
                        fig, ax = plt.subplots(figsize=(12, 5))
                        
                        for mf_name, fs in fuzzy_var.items():
                            ax.plot(fs.universe, fs.mu, label=mf_name, linewidth=2)
                        
                        ax.set_xlabel(selected_var.replace('_', ' ').title(), fontsize=12)
                        ax.set_ylabel("Membership Degree", fontsize=12)
                        ax.set_title(f"Membership Functions for '{selected_var}'", fontsize=14, fontweight='bold')
                        ax.legend(loc='best')
                        ax.grid(True, alpha=0.3)
                        ax.set_ylim([-0.05, 1.05])
                        
                        st.pyplot(fig)
                        
                        # Download plot
                        col1, col2, col3 = st.columns([1, 1, 2])
                        with col1:
                            plot_bytes = plot_to_bytes(fig)
                            st.download_button(
                                label="📥 Download Plot",
                                data=plot_bytes,
                                file_name=f"{selected_var}_mfs.png",
                                mime="image/png"
                            )
                        
                        plt.close(fig)
                        
                    except Exception as e:
                        st.error(f"Error plotting: {e}")
    
    # ========================================================================
    # TAB 2: FUZZY SET OPERATIONS
    # ========================================================================
    
    with tab2:
        st.header("🔧 Fuzzy Set Operations")
        st.markdown("""
        Perform operations on fuzzy sets such as complement, intersection, and union.
        Select fuzzy sets from your defined variables and view the results.
        """)
        
        if not st.session_state.fuzzy_variables:
            st.warning("⚠️ No fuzzy sets defined. Design membership functions first!")
        else:
            # Operation selector
            operation = st.selectbox(
                "Select Operation",
                options=["Complement (NOT)", "Intersection (AND)", "Union (OR)"],
                key="operation_selector"
            )
            
            st.markdown("---")
            
            if operation == "Complement (NOT)":
                st.subheader("Complement Operation")
                st.markdown("Compute the complement (NOT) of a fuzzy set: μ'(x) = 1 - μ(x)")
                
                selection = fuzzy_set_selector(
                    "Select Fuzzy Set",
                    st.session_state.fuzzy_variables,
                    key="complement_selector"
                )
                
                if selection:
                    var_name, mf_name, fs = selection
                    
                    # Compute complement
                    result_fs = complement(fs)
                    
                    # Plot
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.plot(fs.universe, fs.mu, label=f"{var_name}.{mf_name} (Original)", linewidth=2)
                    ax.plot(result_fs.universe, result_fs.mu, label=f"NOT {var_name}.{mf_name}", 
                           linewidth=2, linestyle='--')
                    ax.set_xlabel(var_name.replace('_', ' ').title(), fontsize=12)
                    ax.set_ylabel("Membership Degree", fontsize=12)
                    ax.set_title("Complement Operation", fontsize=14, fontweight='bold')
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([-0.05, 1.05])
                    st.pyplot(fig)
                    plt.close(fig)
            
            else:
                # Binary operations
                op_type = "Intersection" if "Intersection" in operation else "Union"
                st.subheader(f"{op_type} Operation")
                
                if op_type == "Intersection":
                    st.markdown("Compute the intersection (AND): μ(x) = min(μ₁(x), μ₂(x))")
                else:
                    st.markdown("Compute the union (OR): μ(x) = max(μ₁(x), μ₂(x))")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**First Fuzzy Set:**")
                    selection1 = fuzzy_set_selector(
                        "Set A",
                        st.session_state.fuzzy_variables,
                        key="binary_op_a"
                    )
                
                with col2:
                    st.write("**Second Fuzzy Set:**")
                    selection2 = fuzzy_set_selector(
                        "Set B",
                        st.session_state.fuzzy_variables,
                        key="binary_op_b"
                    )
                
                if selection1 and selection2:
                    var1, mf1, fs1 = selection1
                    var2, mf2, fs2 = selection2
                    
                    # Check universe compatibility
                    if not np.array_equal(fs1.universe, fs2.universe):
                        st.error("⚠️ Fuzzy sets must have the same universe for operations!")
                    else:
                        # Compute operation
                        if op_type == "Intersection":
                            result_fs = intersection_min(fs1, fs2)
                            op_symbol = "∩"
                        else:
                            result_fs = union_max(fs1, fs2)
                            op_symbol = "∪"
                        
                        # Plot
                        fig, ax = plt.subplots(figsize=(12, 5))
                        ax.plot(fs1.universe, fs1.mu, label=f"{var1}.{mf1}", linewidth=2, alpha=0.7)
                        ax.plot(fs2.universe, fs2.mu, label=f"{var2}.{mf2}", linewidth=2, alpha=0.7)
                        ax.plot(result_fs.universe, result_fs.mu, 
                               label=f"Result: {var1}.{mf1} {op_symbol} {var2}.{mf2}", 
                               linewidth=3, linestyle='--', color='red')
                        ax.fill_between(result_fs.universe, 0, result_fs.mu, alpha=0.2, color='red')
                        ax.set_xlabel("Universe", fontsize=12)
                        ax.set_ylabel("Membership Degree", fontsize=12)
                        ax.set_title(f"{op_type} Operation", fontsize=14, fontweight='bold')
                        ax.legend(loc='best')
                        ax.grid(True, alpha=0.3)
                        ax.set_ylim([-0.05, 1.05])
                        st.pyplot(fig)
                        
                        # Show statistics
                        st.subheader("📊 Result Statistics")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Height", f"{result_fs.height():.3f}")
                        with col2:
                            st.metric("Support Size", f"{np.sum(result_fs.mu > 0)}")
                        with col3:
                            st.metric("Core Size", f"{np.sum(result_fs.mu == 1.0)}")
                        
                        plt.close(fig)
    
    # ========================================================================
    # TAB 3: RULES & INFERENCE
    # ========================================================================
    
    with tab3:
        st.header("📜 Fuzzy Rules & Inference Engine")
        st.markdown("""
        Design fuzzy rules and run inference using Mamdani or Sugeno methods.
        The system will show intermediate steps and final results.
        """)
        
        if not st.session_state.fuzzy_variables:
            st.warning("⚠️ No fuzzy variables defined. Design membership functions first!")
        else:
            # Prepare variables and MFs for rule editor
            existing_vars = list(st.session_state.fuzzy_variables.keys())
            existing_mfs = {
                var: list(mfs.keys())
                for var, mfs in st.session_state.fuzzy_variables.items()
            }
            
            # Rule editor
            rules = rule_editor_component(
                existing_vars,
                existing_mfs,
                key_prefix="inference",
                return_type="text"
            )
            
            # Update session state
            st.session_state.rules = rules
            
            st.markdown("---")
            
            # Inference engine configuration
            st.subheader("⚙️ Inference Configuration")
            
            engine_config = inference_engine_selector(key="main_inference")
            
            st.markdown("---")
            
            # Input values
            st.subheader("📥 Input Values")
            
            crisp_inputs = crisp_input_component(
                existing_vars,
                st.session_state.universes,
                key_prefix="inference_inputs"
            )
            
            st.markdown("---")
            
            # Run inference
            if st.button("▶️ Run Inference", type="primary", use_container_width=True):
                if not rules:
                    st.error("⚠️ No rules defined!")
                else:
                    try:
                        with st.spinner("Running inference..."):
                            # Determine which variables are inputs vs outputs based on rules
                            # Simple heuristic: variables that appear in THEN are outputs
                            output_var_names = set()
                            for rule in rules:
                                if "THEN" in rule:
                                    then_part = rule.split("THEN")[1]
                                    for var in existing_vars:
                                        if var in then_part:
                                            output_var_names.add(var)
                            
                            input_var_names = set(existing_vars) - output_var_names
                            
                            # Filter inputs
                            filtered_inputs = {k: v for k, v in crisp_inputs.items() if k in input_var_names}
                            
                            if engine_config['engine'] == 'mamdani':
                                # === MAMDANI INFERENCE WITH DETAILED STEPS ===
                                
                                input_variables = {
                                    var: st.session_state.fuzzy_variables[var]
                                    for var in input_var_names
                                    if var in st.session_state.fuzzy_variables
                                }
                                
                                output_variables = {
                                    var: st.session_state.fuzzy_variables[var]
                                    for var in output_var_names
                                    if var in st.session_state.fuzzy_variables
                                }
                                
                                if not output_variables:
                                    st.error("⚠️ No output variables detected. Make sure rules have THEN clauses with output variables.")
                                else:
                                    # Step 1: Fuzzify inputs
                                    mamdani_engine = MamdaniInference(
                                        implication_method=engine_config.get('implication_method', 'min'),
                                        aggregation_method=engine_config.get('aggregation_method', 'max')
                                    )
                                    
                                    fuzzified = mamdani_engine.fuzzify(filtered_inputs, input_variables)
                                    
                                    # Step 2: Parse rules
                                    rule_objects = [Rule(r) for r in rules]
                                    rule_base = RuleBase(rule_objects)
                                    
                                    # Step 3: Evaluate rules and collect firing strengths
                                    firing_strengths = []
                                    clipped_consequents = {out_var: [] for out_var in output_variables.keys()}
                                    
                                    for idx, rule_obj in enumerate(rule_objects):
                                        # Evaluate antecedent
                                        strength = rule_obj.evaluate_antecedent(fuzzified)
                                        
                                        # Get consequent
                                        consequent_var, consequent_mf = rule_obj.get_consequent()
                                        
                                        firing_strengths.append({
                                            'Rule #': idx + 1,
                                            'Rule': rules[idx],
                                            'Firing Strength': f"{strength:.4f}",
                                            'Consequent': f"{consequent_var} IS {consequent_mf}"
                                        })
                                        
                                        # Apply implication (clip/scale the output MF)
                                        if consequent_var in output_variables:
                                            output_fs = output_variables[consequent_var][consequent_mf]
                                            
                                            if engine_config.get('implication_method', 'min') == 'min':
                                                clipped_mu = np.minimum(output_fs.mu, strength)
                                            else:  # prod
                                                clipped_mu = output_fs.mu * strength
                                            
                                            clipped_consequents[consequent_var].append({
                                                'rule_idx': idx + 1,
                                                'mf_name': consequent_mf,
                                                'strength': strength,
                                                'universe': output_fs.universe,
                                                'clipped_mu': clipped_mu
                                            })
                                    
                                    # Step 4: Aggregate output MFs
                                    aggregated_outputs = {}
                                    for out_var, clipped_list in clipped_consequents.items():
                                        if clipped_list:
                                            universe = clipped_list[0]['universe']
                                            
                                            if engine_config.get('aggregation_method', 'max') == 'max':
                                                # Max aggregation
                                                aggregated_mu = clipped_list[0]['clipped_mu'].copy()
                                                for item in clipped_list[1:]:
                                                    aggregated_mu = np.maximum(aggregated_mu, item['clipped_mu'])
                                            else:  # sum
                                                aggregated_mu = np.zeros_like(clipped_list[0]['clipped_mu'])
                                                for item in clipped_list:
                                                    aggregated_mu += item['clipped_mu']
                                                aggregated_mu = np.clip(aggregated_mu, 0, 1)
                                            
                                            aggregated_outputs[out_var] = {
                                                'universe': universe,
                                                'mu': aggregated_mu
                                            }
                                    
                                    # Step 5: Defuzzify
                                    defuzz_method = engine_config.get('defuzzification_method', 'centroid')
                                    crisp_outputs = {}
                                    
                                    for out_var, agg_data in aggregated_outputs.items():
                                        crisp_val = defuzz(
                                            agg_data['universe'],
                                            agg_data['mu'],
                                            method=defuzz_method
                                        )
                                        crisp_outputs[out_var] = crisp_val
                                    
                                    # Store detailed results
                                    st.session_state.inference_results = {
                                        'engine': 'mamdani',
                                        'inputs': filtered_inputs,
                                        'outputs': crisp_outputs,
                                        'input_vars': input_variables,
                                        'output_vars': output_variables,
                                        'fuzzified': fuzzified,
                                        'firing_strengths': firing_strengths,
                                        'clipped_consequents': clipped_consequents,
                                        'aggregated_outputs': aggregated_outputs,
                                        'defuzz_method': defuzz_method,
                                        'engine_config': engine_config
                                    }
                                    
                                    st.success("✅ Mamdani inference completed!")
                            
                            else:
                                # Sugeno inference
                                input_variables = {
                                    var: st.session_state.fuzzy_variables[var]
                                    for var in input_var_names
                                    if var in st.session_state.fuzzy_variables
                                }
                                
                                result = evaluate_case(
                                    inputs=filtered_inputs,
                                    rule_base=rules,
                                    input_variables=input_variables,
                                    output_variables={},
                                    engine='sugeno',
                                    and_operator=engine_config.get('and_operator', 'min'),
                                    or_operator=engine_config.get('or_operator', 'max')
                                )
                                
                                st.session_state.inference_results = {
                                    'engine': 'sugeno',
                                    'inputs': filtered_inputs,
                                    'outputs': result,
                                    'input_vars': input_variables
                                }
                                
                                st.success("✅ Sugeno inference completed!")
                    
                    except Exception as e:
                        st.error(f"❌ Inference failed: {e}")
                        import traceback
                        with st.expander("Error Details"):
                            st.code(traceback.format_exc())
            
            # ================================================================
            # DISPLAY DETAILED INFERENCE RESULTS
            # ================================================================
            
            if st.session_state.inference_results:
                st.markdown("---")
                st.markdown("## 📊 Inference Results")
                
                results = st.session_state.inference_results
                
                # === INPUT/OUTPUT SUMMARY ===
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 📥 Input Values")
                    input_df = pd.DataFrame([
                        {
                            'Variable': var.replace('_', ' ').title(),
                            'Crisp Value': f"{val:.4f}"
                        }
                        for var, val in results['inputs'].items()
                    ])
                    st.dataframe(input_df, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown("### 📤 Output Values")
                    output_df = pd.DataFrame([
                        {
                            'Variable': var.replace('_', ' ').title(),
                            'Crisp Value': f"{val:.4f}"
                        }
                        for var, val in results['outputs'].items()
                    ])
                    st.dataframe(output_df, use_container_width=True, hide_index=True)
                
                st.markdown("---")
                
                # === MAMDANI DETAILED STEPS ===
                if results['engine'] == 'mamdani':
                    
                    # Step 1: Fuzzification
                    st.markdown("### 🔢 Step 1: Fuzzification")
                    st.caption("Convert crisp inputs to fuzzy membership degrees")
                    
                    fuzz_data = []
                    for var_name, mf_degrees in results['fuzzified'].items():
                        for mf_name, degree in mf_degrees.items():
                            fuzz_data.append({
                                'Variable': var_name,
                                'MF': mf_name,
                                'Membership Degree (μ)': f"{degree:.4f}",
                                'Input Value': f"{results['inputs'][var_name]:.4f}"
                            })
                    
                    fuzz_df = pd.DataFrame(fuzz_data)
                    st.dataframe(fuzz_df, use_container_width=True, hide_index=True)
                    
                    # Visualize fuzzification
                    with st.expander("📊 View Fuzzification Plots", expanded=False):
                        for var_name, var_mfs in results['input_vars'].items():
                            input_val = results['inputs'][var_name]
                            
                            fig, ax = plt.subplots(figsize=(10, 4))
                            
                            for mf_name, fs in var_mfs.items():
                                ax.plot(fs.universe, fs.mu, label=mf_name, linewidth=2)
                                
                                # Mark the membership degree
                                mu_val = results['fuzzified'][var_name][mf_name]
                                if mu_val > 0.01:
                                    ax.plot(input_val, mu_val, 'o', markersize=10, 
                                           label=f'{mf_name}: μ={mu_val:.3f}')
                            
                            ax.axvline(x=input_val, color='red', linestyle='--', linewidth=2, 
                                      label=f'Input = {input_val:.2f}')
                            ax.set_xlabel(var_name.replace('_', ' ').title(), fontsize=12)
                            ax.set_ylabel("Membership Degree (μ)", fontsize=12)
                            ax.set_title(f"Fuzzification: {var_name}", fontsize=13, fontweight='bold')
                            ax.legend(loc='best', fontsize=9)
                            ax.grid(True, alpha=0.3)
                            ax.set_ylim([-0.05, 1.05])
                            
                            st.pyplot(fig)
                            plt.close(fig)
                    
                    st.markdown("---")
                    
                    # Step 2: Rule Evaluation
                    st.markdown("### ⚖️ Step 2: Rule Evaluation & Firing Strengths")
                    st.caption("Calculate activation strength for each rule")
                    
                    firing_df = pd.DataFrame(results['firing_strengths'])
                    st.dataframe(firing_df, use_container_width=True, hide_index=True)
                    
                    st.markdown("---")
                    
                    # Step 3: Implication (Clipping/Scaling)
                    st.markdown("### ✂️ Step 3: Implication (Clip Consequents)")
                    st.caption(f"Apply firing strengths to output MFs using {results['engine_config'].get('implication_method', 'min')} method")
                    
                    with st.expander("📊 View Clipped Consequents", expanded=True):
                        for out_var, clipped_list in results['clipped_consequents'].items():
                            if clipped_list:
                                st.markdown(f"**Output Variable: {out_var}**")
                                
                                fig, ax = plt.subplots(figsize=(12, 5))
                                
                                # Plot original and clipped MFs
                                for item in clipped_list:
                                    mf_name = item['mf_name']
                                    original_fs = results['output_vars'][out_var][mf_name]
                                    
                                    # Original MF (thin line)
                                    ax.plot(original_fs.universe, original_fs.mu, 
                                           linestyle='--', alpha=0.4, linewidth=1,
                                           label=f'{mf_name} (original)')
                                    
                                    # Clipped MF (thick line with fill)
                                    ax.plot(item['universe'], item['clipped_mu'], 
                                           linewidth=2.5,
                                           label=f"Rule {item['rule_idx']}: {mf_name} (α={item['strength']:.3f})")
                                    ax.fill_between(item['universe'], 0, item['clipped_mu'], 
                                                   alpha=0.3)
                                
                                ax.set_xlabel(out_var.replace('_', ' ').title(), fontsize=12)
                                ax.set_ylabel("Membership Degree (μ)", fontsize=12)
                                ax.set_title(f"Clipped Consequents: {out_var}", 
                                           fontsize=13, fontweight='bold')
                                ax.legend(loc='best', fontsize=9)
                                ax.grid(True, alpha=0.3)
                                ax.set_ylim([-0.05, 1.05])
                                
                                st.pyplot(fig)
                                plt.close(fig)
                    
                    st.markdown("---")
                    
                    # Step 4: Aggregation
                    st.markdown("### 🔗 Step 4: Aggregation")
                    st.caption(f"Combine clipped consequents using {results['engine_config'].get('aggregation_method', 'max')} method")
                    
                    with st.expander("📊 View Aggregated Outputs", expanded=True):
                        for out_var, agg_data in results['aggregated_outputs'].items():
                            st.markdown(f"**Output Variable: {out_var}**")
                            
                            fig, ax = plt.subplots(figsize=(12, 5))
                            
                            # Plot individual clipped MFs
                            if out_var in results['clipped_consequents']:
                                for item in results['clipped_consequents'][out_var]:
                                    ax.fill_between(item['universe'], 0, item['clipped_mu'],
                                                   alpha=0.2, linewidth=1,
                                                   label=f"Rule {item['rule_idx']} clipped")
                            
                            # Plot aggregated result
                            ax.plot(agg_data['universe'], agg_data['mu'],
                                   color='red', linewidth=3, label='Aggregated Output')
                            ax.fill_between(agg_data['universe'], 0, agg_data['mu'],
                                           color='red', alpha=0.3)
                            
                            ax.set_xlabel(out_var.replace('_', ' ').title(), fontsize=12)
                            ax.set_ylabel("Membership Degree (μ)", fontsize=12)
                            ax.set_title(f"Aggregated Output: {out_var}",
                                       fontsize=13, fontweight='bold')
                            ax.legend(loc='best', fontsize=9)
                            ax.grid(True, alpha=0.3)
                            ax.set_ylim([-0.05, 1.05])
                            
                            st.pyplot(fig)
                            plt.close(fig)
                    
                    st.markdown("---")
                    
                    # Step 5: Defuzzification
                    st.markdown("### 🎯 Step 5: Defuzzification")
                    st.caption(f"Convert fuzzy output to crisp value using {results['defuzz_method']} method")
                    
                    defuzz_data = []
                    for out_var, crisp_val in results['outputs'].items():
                        defuzz_data.append({
                            'Output Variable': out_var.replace('_', ' ').title(),
                            'Method': results['defuzz_method'].upper(),
                            'Crisp Value': f"{crisp_val:.6f}"
                        })
                    
                    defuzz_df = pd.DataFrame(defuzz_data)
                    st.dataframe(defuzz_df, use_container_width=True, hide_index=True)
                    
                    # Visualize defuzzification
                    with st.expander("📊 View Defuzzification", expanded=True):
                        for out_var, agg_data in results['aggregated_outputs'].items():
                            crisp_val = results['outputs'][out_var]
                            
                            fig, ax = plt.subplots(figsize=(12, 5))
                            
                            # Plot aggregated MF
                            ax.plot(agg_data['universe'], agg_data['mu'],
                                   color='blue', linewidth=2.5, label='Aggregated Output')
                            ax.fill_between(agg_data['universe'], 0, agg_data['mu'],
                                           color='blue', alpha=0.3)
                            
                            # Mark defuzzified value
                            ax.axvline(x=crisp_val, color='red', linestyle='--', 
                                      linewidth=3, label=f'{results["defuzz_method"]} = {crisp_val:.4f}')
                            
                            ax.set_xlabel(out_var.replace('_', ' ').title(), fontsize=12)
                            ax.set_ylabel("Membership Degree (μ)", fontsize=12)
                            ax.set_title(f"Defuzzification: {out_var} using {results['defuzz_method']}",
                                       fontsize=13, fontweight='bold')
                            ax.legend(loc='best', fontsize=10)
                            ax.grid(True, alpha=0.3)
                            ax.set_ylim([-0.05, 1.05])
                            
                            st.pyplot(fig)
                            plt.close(fig)
                
                # === SUGENO RESULTS ===
                else:
                    st.markdown("### 🔍 Sugeno Inference")
                    st.info("Sugeno inference uses weighted average of crisp consequents. Detailed step-by-step visualization coming soon!")
                    
                    for var_name, var_mfs in results['input_vars'].items():
                        input_val = results['inputs'][var_name]
                        
                        fig, ax = plt.subplots(figsize=(10, 4))
                        
                        for mf_name, fs in var_mfs.items():
                            ax.plot(fs.universe, fs.mu, label=mf_name, linewidth=2)
                        
                        ax.axvline(x=input_val, color='red', linestyle='--', 
                                  linewidth=2, label=f'Input = {input_val:.2f}')
                        ax.set_xlabel(var_name.replace('_', ' ').title(), fontsize=12)
                        ax.set_ylabel("Membership Degree", fontsize=12)
                        ax.set_title(f"Fuzzification: {var_name}", fontsize=13, fontweight='bold')
                        ax.legend(loc='best')
                        ax.grid(True, alpha=0.3)
                        ax.set_ylim([-0.05, 1.05])
                        
                        st.pyplot(fig)
                        plt.close(fig)
    
    # ========================================================================
    # TAB 4: DEFUZZIFICATION
    # ========================================================================
    
    with tab4:
        st.header("📊 Defuzzification Methods")
        st.markdown("""
        Compare different defuzzification methods and understand their behavior.
        Test how different methods affect the crisp output value.
        """)
        
        if not st.session_state.fuzzy_variables:
            st.warning("⚠️ No fuzzy variables defined. Design membership functions first!")
        else:
            # Select a fuzzy set to defuzzify
            st.subheader("Select Fuzzy Set")
            
            selection = fuzzy_set_selector(
                "Choose a fuzzy set to defuzzify",
                st.session_state.fuzzy_variables,
                key="defuzz_selector"
            )
            
            if selection:
                var_name, mf_name, fs = selection
                
                st.markdown("---")
                
                # Defuzzification method selector
                defuzz_config = defuzz_selector(key="defuzz_main", include_advanced=True)
                
                st.markdown("---")
                
                # Compute defuzzification
                try:
                    crisp_value = defuzz(fs.universe, fs.mu, method=defuzz_config['method'])
                    
                    st.subheader("📊 Result")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Method", defuzz_config['method'].upper())
                    with col2:
                        st.metric("Crisp Value", f"{crisp_value:.4f}")
                    with col3:
                        st.metric("MF Height", f"{fs.height():.4f}")
                    
                    # Visualization
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.plot(fs.universe, fs.mu, label=f"{var_name}.{mf_name}", linewidth=2, color='blue')
                    ax.fill_between(fs.universe, 0, fs.mu, alpha=0.3, color='blue')
                    ax.axvline(x=crisp_value, color='red', linestyle='--', linewidth=3, 
                              label=f'{defuzz_config["method"]} = {crisp_value:.2f}')
                    ax.set_xlabel(var_name.replace('_', ' ').title(), fontsize=12)
                    ax.set_ylabel("Membership Degree", fontsize=12)
                    ax.set_title(f"Defuzzification: {defuzz_config['method'].upper()}", 
                                fontsize=14, fontweight='bold')
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([-0.05, 1.05])
                    st.pyplot(fig)
                    plt.close(fig)
                    
                    # Compare all methods
                    st.markdown("---")
                    st.subheader("🔍 Compare All Methods")
                    
                    methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
                    comparison_results = {}
                    
                    for method in methods:
                        try:
                            comparison_results[method] = defuzz(fs.universe, fs.mu, method=method)
                        except:
                            comparison_results[method] = None
                    
                    # Plot comparison
                    fig, ax = plt.subplots(figsize=(12, 5))
                    ax.plot(fs.universe, fs.mu, label=f"{var_name}.{mf_name}", linewidth=2, color='blue')
                    ax.fill_between(fs.universe, 0, fs.mu, alpha=0.2, color='blue')
                    
                    colors = ['red', 'green', 'orange', 'purple', 'brown']
                    for (method, value), color in zip(comparison_results.items(), colors):
                        if value is not None:
                            ax.axvline(x=value, color=color, linestyle='--', linewidth=2, 
                                      label=f'{method} = {value:.2f}', alpha=0.7)
                    
                    ax.set_xlabel(var_name.replace('_', ' ').title(), fontsize=12)
                    ax.set_ylabel("Membership Degree", fontsize=12)
                    ax.set_title("Comparison of Defuzzification Methods", fontsize=14, fontweight='bold')
                    ax.legend(loc='best')
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([-0.05, 1.05])
                    st.pyplot(fig)
                    plt.close(fig)
                    
                    # Table of results
                    st.write("**Numerical Comparison:**")
                    comparison_df_data = {
                        "Method": [m.upper() for m in methods],
                        "Crisp Value": [f"{comparison_results[m]:.4f}" if comparison_results[m] is not None else "N/A" 
                                       for m in methods]
                    }
                    st.table(comparison_df_data)
                
                except Exception as e:
                    st.error(f"❌ Defuzzification failed: {e}")
    
    # ========================================================================
    # TAB 5: SIMULATION
    # ========================================================================
    
    with tab5:
        st.header("🎮 Interactive Simulation")
        st.markdown("""
        Simulate your fuzzy system with varying inputs and observe the output behavior.
        Perfect for testing and validating your fuzzy logic design.
        """)
        
        if not st.session_state.rules:
            st.warning("⚠️ No rules defined. Create rules in the 'Rules & Inference' tab first!")
        else:
            # Detect input and output variables
            output_var_names = set()
            for rule in st.session_state.rules:
                if "THEN" in rule:
                    then_part = rule.split("THEN")[1]
                    for var in st.session_state.fuzzy_variables.keys():
                        if var in then_part:
                            output_var_names.add(var)
            
            input_var_names = set(st.session_state.fuzzy_variables.keys()) - output_var_names
            
            if not input_var_names:
                st.error("⚠️ No input variables detected in rules!")
            elif not output_var_names:
                st.error("⚠️ No output variables detected in rules!")
            else:
                st.write(f"**Input Variables:** {', '.join(input_var_names)}")
                st.write(f"**Output Variables:** {', '.join(output_var_names)}")
                
                st.markdown("---")
                
                # Simulation mode
                sim_mode = st.radio(
                    "Simulation Mode",
                    options=["Single Point", "Sweep Analysis"],
                    horizontal=True
                )
                
                if sim_mode == "Single Point":
                    st.subheader("🎯 Single Point Simulation")
                    
                    # Input controls
                    sim_inputs = crisp_input_component(
                        list(input_var_names),
                        st.session_state.universes,
                        key_prefix="simulation"
                    )
                    
                    # Engine selection
                    sim_engine = st.selectbox(
                        "Inference Engine",
                        options=['mamdani', 'sugeno'],
                        format_func=lambda x: x.capitalize()
                    )
                    
                    if st.button("🚀 Run Simulation", type="primary"):
                        try:
                            input_variables = {
                                var: st.session_state.fuzzy_variables[var]
                                for var in input_var_names
                            }
                            
                            if sim_engine == 'mamdani':
                                output_variables = {
                                    var: st.session_state.fuzzy_variables[var]
                                    for var in output_var_names
                                }
                                
                                result = evaluate_case(
                                    inputs=sim_inputs,
                                    rule_base=st.session_state.rules,
                                    input_variables=input_variables,
                                    output_variables=output_variables,
                                    engine='mamdani',
                                    defuzz='centroid'
                                )
                            else:
                                result = evaluate_case(
                                    inputs=sim_inputs,
                                    rule_base=st.session_state.rules,
                                    input_variables=input_variables,
                                    output_variables={},
                                    engine='sugeno'
                                )
                            
                            # Display results
                            st.success("✅ Simulation completed!")
                            
                            st.write("**Results:**")
                            for out_var, out_val in result.items():
                                st.metric(out_var.replace('_', ' ').title(), f"{out_val:.4f}")
                        
                        except Exception as e:
                            st.error(f"❌ Simulation failed: {e}")
                
                else:  # Sweep Analysis
                    st.subheader("📈 Sweep Analysis")
                    st.markdown("Vary one input and observe output behavior")
                    
                    # Select sweep variable
                    sweep_var = st.selectbox(
                        "Variable to Sweep",
                        options=list(input_var_names)
                    )
                    
                    if sweep_var:
                        universe = st.session_state.universes[sweep_var]
                        
                        # Set other inputs
                        st.write("**Fixed Input Values:**")
                        fixed_inputs = {}
                        for var in input_var_names:
                            if var != sweep_var:
                                u = st.session_state.universes[var]
                                fixed_inputs[var] = st.slider(
                                    var.replace('_', ' ').title(),
                                    min_value=float(u.min()),
                                    max_value=float(u.max()),
                                    value=float((u.min() + u.max()) / 2),
                                    key=f"sweep_fixed_{var}"
                                )
                        
                        # Number of sweep points
                        num_points = st.slider("Number of Sweep Points", 10, 100, 50)
                        
                        # Engine
                        sweep_engine = st.selectbox(
                            "Inference Engine",
                            options=['mamdani', 'sugeno'],
                            format_func=lambda x: x.capitalize(),
                            key="sweep_engine"
                        )
                        
                        if st.button("🚀 Run Sweep", type="primary"):
                            try:
                                sweep_values = np.linspace(universe.min(), universe.max(), num_points)
                                results = {out_var: [] for out_var in output_var_names}
                                
                                progress_bar = st.progress(0)
                                
                                input_variables = {
                                    var: st.session_state.fuzzy_variables[var]
                                    for var in input_var_names
                                }
                                
                                for idx, sweep_val in enumerate(sweep_values):
                                    inputs = fixed_inputs.copy()
                                    inputs[sweep_var] = sweep_val
                                    
                                    if sweep_engine == 'mamdani':
                                        output_variables = {
                                            var: st.session_state.fuzzy_variables[var]
                                            for var in output_var_names
                                        }
                                        
                                        result = evaluate_case(
                                            inputs=inputs,
                                            rule_base=st.session_state.rules,
                                            input_variables=input_variables,
                                            output_variables=output_variables,
                                            engine='mamdani',
                                            defuzz='centroid'
                                        )
                                    else:
                                        result = evaluate_case(
                                            inputs=inputs,
                                            rule_base=st.session_state.rules,
                                            input_variables=input_variables,
                                            output_variables={},
                                            engine='sugeno'
                                        )
                                    
                                    for out_var in output_var_names:
                                        if out_var in result:
                                            results[out_var].append(result[out_var])
                                    
                                    progress_bar.progress((idx + 1) / num_points)
                                
                                st.success("✅ Sweep analysis completed!")
                                
                                # Plot results
                                for out_var, values in results.items():
                                    if values:
                                        fig, ax = plt.subplots(figsize=(12, 5))
                                        ax.plot(sweep_values, values, linewidth=2, marker='o', markersize=3)
                                        ax.set_xlabel(sweep_var.replace('_', ' ').title(), fontsize=12)
                                        ax.set_ylabel(out_var.replace('_', ' ').title(), fontsize=12)
                                        ax.set_title(f"Sweep Analysis: {out_var} vs {sweep_var}", 
                                                   fontsize=14, fontweight='bold')
                                        ax.grid(True, alpha=0.3)
                                        st.pyplot(fig)
                                        plt.close(fig)
                            
                            except Exception as e:
                                st.error(f"❌ Sweep failed: {e}")
    
    # ========================================================================
    # FOOTER
    # ========================================================================
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>Fuzzy Logic Toolbox v{} | Built with ❤️ using Streamlit</p>
        <p>
            <a href='https://github.com/yourusername/fuzzy-toolbox'>Documentation</a> • 
            <a href='https://github.com/yourusername/fuzzy-toolbox/tree/main/examples'>Examples</a> • 
            <a href='https://github.com/yourusername/fuzzy-toolbox/issues'>Report Issue</a>
        </p>
    </div>
    """.format(__version__), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
