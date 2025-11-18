"""
Enhanced Membership Function Editor Component for Streamlit

Provides a compact, self-contained MF editor with visualization.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from fuzzy_toolbox.membership import triangular, trapezoidal, gaussian, singleton
from fuzzy_toolbox import FuzzySet


def mf_editor_component(var_name: str, universe: np.ndarray) -> Dict[str, Tuple[str, List]]:
    """
    Interactive membership function editor with live visualization.
    
    Creates a compact UI for defining multiple membership functions
    with automatic validation and matplotlib plotting.
    
    Parameters
    ----------
    var_name : str
        Name of the variable (e.g., 'temperature', 'speed')
    universe : np.ndarray
        Universe of discourse for the variable
    
    Returns
    -------
    dict
        Dictionary mapping MF names to (type, parameters) tuples
        Example: {'cold': ('Triangular', [0, 0, 50]), 'hot': ('Trapezoidal', [50, 70, 90, 100])}
        Returns updated list when "Add MF" button is clicked, otherwise returns current state.
    
    Notes
    -----
    - Uses session state to persist MFs across reruns
    - Validates all parameters before adding
    - Plots all defined MFs using matplotlib
    - Provides helpful tooltips for each MF type
    
    Examples
    --------
    >>> import streamlit as st
    >>> import numpy as np
    >>> 
    >>> # In your Streamlit app
    >>> universe = np.linspace(0, 100, 101)
    >>> mfs = mf_editor_component('temperature', universe)
    >>> 
    >>> # User interacts with UI to create MFs
    >>> if mfs:
    >>>     st.write(f"Defined {len(mfs)} membership functions")
    """
    # Initialize session state for this variable
    state_key = f"mf_editor_{var_name}"
    if state_key not in st.session_state:
        st.session_state[state_key] = {}
    
    # Get universe bounds
    u_min, u_max = float(universe.min()), float(universe.max())
    u_range = u_max - u_min
    
    st.subheader(f"🎛️ MF Editor: {var_name}")
    st.caption(f"Universe: [{u_min:.2f}, {u_max:.2f}]")
    
    # === MF Definition Section ===
    with st.container():
        # Row 1: Name and Type
        col1, col2 = st.columns([3, 2])
        
        with col1:
            mf_name = st.text_input(
                "MF Name",
                value="",
                placeholder="e.g., cold, medium, hot",
                key=f"{state_key}_name",
                help="Unique identifier for this membership function"
            )
        
        with col2:
            mf_type = st.selectbox(
                "Type",
                options=['Triangular', 'Trapezoidal', 'Gaussian', 'Singleton', 'Custom'],
                key=f"{state_key}_type",
                help="Select the shape of the membership function"
            )
        
        # Row 2: Type-specific parameters
        st.markdown("**Parameters:**")
        params = None
        valid = True
        
        if mf_type == 'Triangular':
            st.caption("Triangle defined by: left foot (a), peak (b), right foot (c)")
            cols = st.columns(3)
            with cols[0]:
                a = st.number_input(
                    "a (left)",
                    value=u_min,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_tri_a",
                    help="Left foot of triangle"
                )
            with cols[1]:
                b = st.number_input(
                    "b (peak)",
                    value=u_min + u_range / 2,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_tri_b",
                    help="Peak of triangle (μ = 1)"
                )
            with cols[2]:
                c = st.number_input(
                    "c (right)",
                    value=u_max,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_tri_c",
                    help="Right foot of triangle"
                )
            
            # Validation
            if not (a <= b <= c):
                st.warning("⚠️ Must satisfy: a ≤ b ≤ c")
                valid = False
            else:
                params = [float(a), float(b), float(c)]
        
        elif mf_type == 'Trapezoidal':
            st.caption("Trapezoid: left foot (a), left peak (b), right peak (c), right foot (d)")
            cols = st.columns(4)
            with cols[0]:
                a = st.number_input(
                    "a",
                    value=u_min,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_trap_a",
                    help="Left foot"
                )
            with cols[1]:
                b = st.number_input(
                    "b",
                    value=u_min + u_range * 0.33,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_trap_b",
                    help="Left shoulder (μ = 1)"
                )
            with cols[2]:
                c = st.number_input(
                    "c",
                    value=u_min + u_range * 0.67,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_trap_c",
                    help="Right shoulder (μ = 1)"
                )
            with cols[3]:
                d = st.number_input(
                    "d",
                    value=u_max,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_trap_d",
                    help="Right foot"
                )
            
            # Validation
            if not (a <= b <= c <= d):
                st.warning("⚠️ Must satisfy: a ≤ b ≤ c ≤ d")
                valid = False
            else:
                params = [float(a), float(b), float(c), float(d)]
        
        elif mf_type == 'Gaussian':
            st.caption("Bell curve defined by center (mean μ) and spread (std dev σ)")
            cols = st.columns(2)
            with cols[0]:
                mean = st.number_input(
                    "μ (mean)",
                    value=u_min + u_range / 2,
                    min_value=u_min,
                    max_value=u_max,
                    step=u_range / 100,
                    key=f"{state_key}_gauss_mean",
                    help="Center of the bell curve"
                )
            with cols[1]:
                sigma = st.number_input(
                    "σ (std dev)",
                    value=u_range / 6,
                    min_value=0.01,
                    max_value=u_range,
                    step=u_range / 100,
                    key=f"{state_key}_gauss_sigma",
                    help="Width of the bell curve (larger = wider)"
                )
            
            if sigma <= 0:
                st.warning("⚠️ Standard deviation must be positive")
                valid = False
            else:
                params = [float(mean), float(sigma)]
        
        elif mf_type == 'Singleton':
            st.caption("Single spike at a specific value")
            value = st.number_input(
                "Value",
                value=u_min + u_range / 2,
                min_value=u_min,
                max_value=u_max,
                step=u_range / 100,
                key=f"{state_key}_singleton_val",
                help="Location of the singleton (μ = 1 at this point only)"
            )
            params = [float(value)]
        
        else:  # Custom
            st.caption("Define custom points (x, μ) for piecewise linear MF")
            cols = st.columns(2)
            with cols[0]:
                x_str = st.text_input(
                    "X values",
                    value=f"{u_min}, {u_min + u_range/2}, {u_max}",
                    key=f"{state_key}_custom_x",
                    help="Comma-separated x coordinates"
                )
            with cols[1]:
                mu_str = st.text_input(
                    "μ values",
                    value="0, 1, 0",
                    key=f"{state_key}_custom_mu",
                    help="Comma-separated membership values (0 to 1)"
                )
            
            try:
                x_vals = [float(x.strip()) for x in x_str.split(',')]
                mu_vals = [float(m.strip()) for m in mu_str.split(',')]
                
                # Validation
                if len(x_vals) != len(mu_vals):
                    st.warning("⚠️ X and μ must have same number of values")
                    valid = False
                elif any(m < 0 or m > 1 for m in mu_vals):
                    st.warning("⚠️ μ values must be in [0, 1]")
                    valid = False
                elif any(x < u_min or x > u_max for x in x_vals):
                    st.warning(f"⚠️ X values must be in [{u_min}, {u_max}]")
                    valid = False
                elif x_vals != sorted(x_vals):
                    st.warning("⚠️ X values must be in ascending order")
                    valid = False
                else:
                    params = [x_vals, mu_vals]
            except ValueError:
                st.error("❌ Invalid number format in custom points")
                valid = False
                params = None
        
        # Row 3: Add button
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 2])
        with col1:
            add_clicked = st.button(
                "➕ Add MF",
                key=f"{state_key}_add_btn",
                type="primary",
                use_container_width=True,
                disabled=not valid
            )
        with col2:
            if not valid and params is None:
                st.caption("⚠️ Fix validation errors")
            elif add_clicked and not mf_name.strip():
                st.error("Enter a name first")
        
        # Handle add button click
        if add_clicked and valid and params is not None:
            if mf_name.strip():
                clean_name = mf_name.strip()
                if clean_name in st.session_state[state_key]:
                    st.warning(f"⚠️ '{clean_name}' already exists. Delete it first to replace.")
                else:
                    st.session_state[state_key][clean_name] = (mf_type, params)
                    st.success(f"✅ Added '{clean_name}' ({mf_type})")
                    # Clear the name field for next entry
                    st.session_state[f"{state_key}_name"] = ""
                    st.rerun()
            else:
                st.error("❌ Please enter a name for the MF")
    
    st.markdown("---")
    
    # === Display Existing MFs ===
    current_mfs = st.session_state[state_key]
    
    if current_mfs:
        st.markdown(f"**Defined MFs ({len(current_mfs)}):**")
        
        # Show list with delete buttons
        for idx, (mf_n, (mf_t, mf_p)) in enumerate(current_mfs.items()):
            col1, col2, col3 = st.columns([2, 4, 1])
            with col1:
                st.markdown(f"**`{mf_n}`**")
            with col2:
                # Format params nicely
                if mf_t == 'Custom':
                    param_str = f"{len(mf_p[0])} points"
                else:
                    param_str = f"{mf_p}"
                st.caption(f"{mf_t}: {param_str}")
            with col3:
                if st.button("🗑️", key=f"{state_key}_del_{idx}_{mf_n}", help=f"Delete {mf_n}"):
                    del st.session_state[state_key][mf_n]
                    st.rerun()
        
        st.markdown("---")
        
        # === Plot All MFs ===
        st.markdown("**📊 Visualization:**")
        
        fig, ax = plt.subplots(figsize=(10, 4))
        
        for mf_n, (mf_t, mf_p) in current_mfs.items():
            try:
                # Compute membership values
                if mf_t == 'Triangular':
                    mu = triangular(universe, *mf_p)
                elif mf_t == 'Trapezoidal':
                    mu = trapezoidal(universe, *mf_p)
                elif mf_t == 'Gaussian':
                    mu = gaussian(universe, *mf_p)
                elif mf_t == 'Singleton':
                    mu = singleton(universe, mf_p[0])
                elif mf_t == 'Custom':
                    # Interpolate custom points
                    mu = np.interp(universe, mf_p[0], mf_p[1])
                else:
                    continue
                
                ax.plot(universe, mu, label=mf_n, linewidth=2)
            except Exception as e:
                st.warning(f"Could not plot '{mf_n}': {e}")
        
        ax.set_xlabel(var_name, fontsize=11)
        ax.set_ylabel('Membership (μ)', fontsize=11)
        ax.set_title(f'Membership Functions for {var_name}', fontsize=12, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(u_min, u_max)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=9)
        
        st.pyplot(fig)
        plt.close(fig)
        
    else:
        st.info("ℹ️ No membership functions defined yet. Use the form above to add one.")
    
    return current_mfs.copy()


if __name__ == "__main__":
    # Demo/test of the component
    st.set_page_config(page_title="MF Editor Demo", layout="wide")
    
    st.title("Membership Function Editor Demo")
    st.markdown("---")
    
    # Create a sample universe
    col1, col2, col3 = st.columns(3)
    with col1:
        var_name = st.text_input("Variable Name", "temperature")
    with col2:
        u_min = st.number_input("Universe Min", value=0.0)
    with col3:
        u_max = st.number_input("Universe Max", value=100.0)
    
    universe = np.linspace(u_min, u_max, 101)
    
    st.markdown("---")
    
    # Use the component
    mfs = mf_editor_component(var_name, universe)
    
    # Display the returned data
    st.markdown("---")
    st.subheader("Return Value")
    st.json(mfs)
