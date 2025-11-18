# 🎯 Fuzzy Logic Toolbox

A comprehensive Python-based toolkit for fuzzy logic operations, inference systems, and control applications. Built with Streamlit for an interactive web interface.

## 📋 Project Overview

The Fuzzy Logic Toolbox provides a complete framework for:
- Creating and manipulating fuzzy sets
- Defining various membership functions (triangular, trapezoidal, Gaussian, etc.)
- Building fuzzy inference systems (Mamdani and Sugeno)
- Designing fuzzy logic controllers
- Visualizing fuzzy operations and results

## 🗂️ Project Structure

```
fuzzy_tool new/
├── fuzzy_toolbox/          # Core fuzzy logic library
│   ├── __init__.py
│   └── inference/          # Fuzzy inference systems
│       └── __init__.py
├── gui/                    # Streamlit GUI components
│   ├── __init__.py
│   └── pages/              # Multi-page app sections
│       └── __init__.py
├── notebooks/              # Jupyter notebooks for demos
├── examples/               # Example scripts and use cases
├── tests/                  # Unit tests
│   └── __init__.py
├── assets/                 # Images, data files, etc.
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- Virtual environment (recommended)

### Installation

1. **Clone or navigate to the project directory:**
   ```powershell
   cd "d:\duk_virtual\sem-3\fuzzy_tool new"
   ```

2. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   
   *Note: If you encounter execution policy errors, run:*
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

3. **Install dependencies (already done if you followed setup):**
   ```powershell
   pip install -r requirements.txt
   ```

### Running the Application

**Start the Streamlit app:**
```powershell
streamlit run app.py
```

The application will automatically open in your default web browser at `http://localhost:8501`.

## 📦 Dependencies

- **streamlit** - Interactive web interface
- **numpy** - Numerical computations and array operations
- **matplotlib** - Plotting and visualization
- **pytest** - Testing framework

*Note: This toolbox implements fuzzy logic operations from scratch and does not require scikit-fuzzy.*

## 🔧 Development

### Running Tests

```powershell
pytest tests/
```

### Project Development Workflow

1. Implement core fuzzy logic operations in `fuzzy_toolbox/`
2. Create inference systems in `fuzzy_toolbox/inference/`
3. Build GUI components in `gui/` and `gui/pages/`
4. Add examples in `examples/` and `notebooks/`
5. Write tests in `tests/`

## 📚 Features

### Core Fuzzy Logic (✅ Complete)
- ✅ **Membership Functions**: Triangular, trapezoidal, Gaussian, sigmoid, singleton, and custom functions
- ✅ **Fuzzy Sets**: Complete FuzzySet class with operations and properties
- ✅ **Fuzzy Operations**: Complement, intersection, union, algebraic operations, bounded operations
- ✅ **Compositional Operations**: Cartesian products, max-min composition, max-product composition
- ✅ **Fuzzy Rules**: Rule parsing, evaluation (Mamdani & Sugeno), rule bases

### Inference Systems (✅ Complete)
- ✅ **Mamdani Inference**: Complete 4-step pipeline (fuzzify → evaluate → aggregate → defuzzify)
  - Implication methods: min (clipping), product (scaling)
  - Aggregation methods: max, probabilistic sum
- ✅ **Defuzzification**: 6 methods (centroid/COG, bisector, MOM, SOM, LOM)

### Testing & Documentation (✅ Complete)
- ✅ **Comprehensive Test Suite**: 286 tests covering all modules
  - 36 membership function tests
  - 50 fuzzy set tests
  - 52 operation tests
  - 32 composition tests
  - 58 rule tests
  - 29 defuzzification tests
  - 29 Mamdani inference tests
- ✅ **Documentation**: Detailed guides for Mamdani inference and defuzzification
- ✅ **Examples**: Temperature control, tipping system, method comparisons

### In Progress (🔄)
- 🔄 Interactive GUI pages
- 🔄 Additional example applications
- 🔄 Sugeno inference implementation

## 📖 Usage Examples

### Quick Start: Mamdani Inference

```python
import numpy as np
from fuzzy_toolbox import FuzzySet, MamdaniInference
from fuzzy_toolbox.membership import triangular
from fuzzy_toolbox.rules import Rule, RuleBase

# 1. Define universes and membership functions
temp_universe = np.linspace(0, 40, 100)
fan_universe = np.linspace(0, 100, 100)

temp_cold = FuzzySet.from_membership_function("cold", temp_universe, triangular, a=0, b=0, c=20)
temp_hot = FuzzySet.from_membership_function("hot", temp_universe, triangular, a=20, b=40, c=40)
fan_slow = FuzzySet.from_membership_function("slow", fan_universe, triangular, a=0, b=0, c=50)
fan_fast = FuzzySet.from_membership_function("fast", fan_universe, triangular, a=50, b=100, c=100)

# 2. Organize membership functions
input_mfs = {"temperature": {"cold": temp_cold, "hot": temp_hot}}
output_mfs = {"fan_speed": {"slow": fan_slow, "fast": fan_fast}}

# 3. Define fuzzy rules
rules = RuleBase([
    Rule("IF temperature is cold THEN fan_speed is slow"),
    Rule("IF temperature is hot THEN fan_speed is fast")
])

# 4. Create inference system and run
mamdani = MamdaniInference(implication_method='min', aggregation_method='max')
result = mamdani.inference(
    crisp_inputs={"temperature": 25},
    input_mfs=input_mfs,
    rules=rules,
    output_mfs=output_mfs,
    defuzz_method='centroid'
)

print(f"Fan speed: {result['fan_speed']:.1f}%")  # Output: Fan speed: 78.3%
```

### More Examples

- **Comprehensive Demo**: Run `python examples/mamdani_demo.py` for detailed examples
- **Documentation**: See `docs/mamdani_inference.md` for complete API reference
- **Defuzzification Guide**: See `docs/defuzzification.md` for all defuzzification methods
- **Notebooks**: Check `notebooks/` for interactive tutorials

## 🤝 Contributing

1. Add new features in appropriate modules
2. Write unit tests for new functionality
3. Update documentation as needed
4. Follow PEP 8 style guidelines

## 📄 License

This project is for educational purposes.

## 👥 Authors

Developed for Semester 3 coursework.

---

**Happy Fuzzing! 🎯**
