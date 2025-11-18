"""
Tests for fuzzy_toolbox/viz.py

Comprehensive test suite for visualization functions.
"""

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox.viz import (
    plot_mfs, plot_relation, plot_fuzzy_set, plot_inference_result
)
from fuzzy_toolbox import FuzzySet, triangular, trapezoidal, cartesian_product


class TestPlotMfs:
    """Test plot_mfs function."""
    
    def test_basic_plot_with_arrays(self):
        """Test plotting with numpy arrays."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.2, 0.5, 0.8, 1.0, 0.8, 0.5, 0.2, 0, 0, 0])
        mu2 = np.array([0, 0, 0, 0.2, 0.5, 0.8, 1.0, 0.8, 0.5, 0.2, 0])
        
        fig = plot_mfs(universe, [mu1, mu2], labels=['Low', 'High'])
        
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert len(ax.lines) == 2
        plt.close(fig)
    
    def test_plot_with_fuzzyset_objects(self):
        """Test plotting with FuzzySet objects."""
        universe = np.linspace(0, 100, 101)
        low = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=20, c=40)
        medium = FuzzySet.from_membership_function('medium', universe, triangular, a=30, b=50, c=70)
        high = FuzzySet.from_membership_function('high', universe, triangular, a=60, b=80, c=100)
        
        fig = plot_mfs(universe, [low, medium, high], 
                      labels=['Low', 'Medium', 'High'])
        
        assert isinstance(fig, Figure)
        assert len(fig.axes[0].lines) == 3
        plt.close(fig)
    
    def test_plot_with_custom_colors(self):
        """Test plotting with custom colors."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0, 0])
        mu2 = np.array([0, 0, 0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])
        
        fig = plot_mfs(universe, [mu1, mu2], 
                      labels=['A', 'B'],
                      colors=['red', 'blue'])
        
        assert fig.axes[0].lines[0].get_color() == 'red'
        assert fig.axes[0].lines[1].get_color() == 'blue'
        plt.close(fig)
    
    def test_plot_with_custom_linestyles(self):
        """Test plotting with custom line styles."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0, 0])
        mu2 = np.array([0, 0, 0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])
        
        fig = plot_mfs(universe, [mu1, mu2],
                      labels=['Solid', 'Dashed'],
                      linestyles=['-', '--'])
        
        assert fig.axes[0].lines[0].get_linestyle() == '-'
        assert fig.axes[0].lines[1].get_linestyle() == '--'
        plt.close(fig)
    
    def test_automatic_labels(self):
        """Test automatic label generation."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.zeros(11)
        mu2 = np.zeros(11)
        mu3 = np.zeros(11)
        
        fig = plot_mfs(universe, [mu1, mu2, mu3])
        
        legend = fig.axes[0].get_legend()
        labels = [text.get_text() for text in legend.get_texts()]
        assert labels == ['MF 1', 'MF 2', 'MF 3']
        plt.close(fig)
    
    def test_custom_title_and_labels(self):
        """Test custom title and axis labels."""
        universe = np.linspace(0, 100, 101)
        mu = np.zeros(101)
        
        fig = plot_mfs(universe, [mu],
                      title='Temperature Control',
                      xlabel='Temperature (°C)',
                      ylabel='Degree of Membership')
        
        ax = fig.axes[0]
        assert ax.get_title() == 'Temperature Control'
        assert ax.get_xlabel() == 'Temperature (°C)'
        assert ax.get_ylabel() == 'Degree of Membership'
        plt.close(fig)
    
    def test_no_legend(self):
        """Test plotting without legend."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        
        fig = plot_mfs(universe, [mu], legend=False)
        
        assert fig.axes[0].get_legend() is None
        plt.close(fig)
    
    def test_no_grid(self):
        """Test plotting without grid."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        
        fig = plot_mfs(universe, [mu], grid=False)
        
        # Grid is controlled by grid lines visibility
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_figsize(self):
        """Test custom figure size."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        
        fig = plot_mfs(universe, [mu], figsize=(12, 8))
        
        assert fig.get_figwidth() == pytest.approx(12, abs=0.1)
        assert fig.get_figheight() == pytest.approx(8, abs=0.1)
        plt.close(fig)
    
    def test_plot_on_existing_axes(self):
        """Test plotting on existing axes."""
        fig, ax = plt.subplots()
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        
        result_fig = plot_mfs(universe, [mu], ax=ax)
        
        assert result_fig is fig
        plt.close(fig)
    
    def test_empty_list_raises_error(self):
        """Test that empty list raises ValueError."""
        universe = np.linspace(0, 10, 11)
        
        with pytest.raises(ValueError, match="cannot be empty"):
            plot_mfs(universe, [])
    
    def test_mismatched_labels_raises_error(self):
        """Test that mismatched labels raise ValueError."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.zeros(11)
        mu2 = np.zeros(11)
        
        with pytest.raises(ValueError, match="Number of labels"):
            plot_mfs(universe, [mu1, mu2], labels=['Only One'])
    
    def test_mismatched_colors_raises_error(self):
        """Test that mismatched colors raise ValueError."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.zeros(11)
        mu2 = np.zeros(11)
        
        with pytest.raises(ValueError, match="Number of colors"):
            plot_mfs(universe, [mu1, mu2], colors=['red'])
    
    def test_mismatched_universe_length_raises_error(self):
        """Test that mismatched universe length raises ValueError."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(15)  # Wrong length
        
        with pytest.raises(ValueError, match="does not match universe length"):
            plot_mfs(universe, [mu])
    
    def test_incompatible_fuzzyset_universe_raises_error(self):
        """Test that incompatible FuzzySet universe raises ValueError."""
        universe1 = np.linspace(0, 10, 11)
        universe2 = np.linspace(0, 20, 21)
        fs = FuzzySet.from_membership_function('test', universe2, triangular, a=0, b=10, c=20)
        
        with pytest.raises(ValueError, match="incompatible universe"):
            plot_mfs(universe1, [fs])


class TestPlotRelation:
    """Test plot_relation function."""
    
    def test_basic_2d_plot(self):
        """Test basic 2D relation plot."""
        matrix = np.array([
            [0.8, 0.3],
            [0.5, 0.9]
        ])
        
        fig = plot_relation(matrix)
        
        assert isinstance(fig, Figure)
        assert len(fig.axes) >= 1  # At least one axes (may have colorbar)
        plt.close(fig)
    
    def test_plot_with_labels(self):
        """Test plot with custom labels."""
        matrix = np.array([
            [0.8, 0.3, 0.5],
            [0.5, 0.9, 0.2]
        ])
        xlabels = ['x1', 'x2', 'x3']
        ylabels = ['y1', 'y2']
        
        fig = plot_relation(matrix, xlabels=xlabels, ylabels=ylabels)
        
        ax = fig.axes[0]
        assert ax.get_xticklabels()[0].get_text() == 'x1'
        assert ax.get_yticklabels()[0].get_text() == 'y1'
        plt.close(fig)
    
    def test_plot_with_numeric_labels(self):
        """Test plot with numeric labels."""
        matrix = np.eye(3)
        xlabels = [1, 2, 3]
        ylabels = [10, 20, 30]
        
        fig = plot_relation(matrix, xlabels=xlabels, ylabels=ylabels)
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_colormap(self):
        """Test plot with custom colormap."""
        matrix = np.random.rand(3, 3)
        
        fig = plot_relation(matrix, cmap='hot')
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_no_colorbar(self):
        """Test plot without colorbar."""
        matrix = np.eye(2)
        
        fig = plot_relation(matrix, colorbar=False)
        
        # Should have only one axes (no colorbar axes)
        assert len(fig.axes) == 1
        plt.close(fig)
    
    def test_no_annotation(self):
        """Test plot without cell annotations."""
        matrix = np.eye(3)
        
        fig = plot_relation(matrix, annotate=False)
        
        ax = fig.axes[0]
        # Check that no text objects exist for annotations
        # (title and labels will still exist)
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_annotation_format(self):
        """Test custom annotation format."""
        matrix = np.array([[0.123456, 0.789012]])
        
        fig = plot_relation(matrix, annotation_format='.3f')
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_vmin_vmax(self):
        """Test custom value range."""
        matrix = np.array([[0.5, 0.7], [0.3, 0.9]])
        
        fig = plot_relation(matrix, vmin=0.0, vmax=1.0)
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_large_matrix(self):
        """Test with larger matrix."""
        matrix = np.random.rand(10, 15)
        
        fig = plot_relation(matrix)
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_cartesian_product_visualization(self):
        """Test visualizing Cartesian product."""
        from fuzzy_toolbox.composition import cartesian_product as cp
        A = np.array([0.2, 0.5, 0.8, 1.0])
        B = np.array([0.3, 0.6, 0.9])
        R = cp(A, B, operator='min')  # Shape: (4, 3) - rows from A, cols from B
        
        fig = plot_relation(R, 
                          xlabels=[f'b{i}' for i in range(len(B))],  # Columns
                          ylabels=[f'a{i}' for i in range(len(A))],  # Rows
                          title='Cartesian Product')
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_plot_on_existing_axes(self):
        """Test plotting on existing axes."""
        fig, ax = plt.subplots()
        matrix = np.eye(2)
        
        result_fig = plot_relation(matrix, ax=ax)
        
        assert result_fig is fig
        plt.close(fig)
    
    def test_non_2d_matrix_raises_error(self):
        """Test that non-2D matrix raises ValueError."""
        matrix = np.array([1, 2, 3])  # 1D
        
        with pytest.raises(ValueError, match="must be 2D"):
            plot_relation(matrix)
    
    def test_mismatched_xlabels_raises_error(self):
        """Test that mismatched xlabels raise ValueError."""
        matrix = np.eye(3)
        
        with pytest.raises(ValueError, match="xlabels.*must match"):
            plot_relation(matrix, xlabels=['a', 'b'])  # Only 2 labels for 3 columns
    
    def test_mismatched_ylabels_raises_error(self):
        """Test that mismatched ylabels raise ValueError."""
        matrix = np.eye(3)
        
        with pytest.raises(ValueError, match="ylabels.*must match"):
            plot_relation(matrix, ylabels=['a', 'b', 'c', 'd'])  # 4 labels for 3 rows


class TestPlotFuzzySet:
    """Test plot_fuzzy_set function."""
    
    def test_basic_plot(self):
        """Test basic fuzzy set plot."""
        universe = np.linspace(0, 100, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, 
                                               a=30, b=50, c=70)
        
        fig = plot_fuzzy_set(fs)
        
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        plt.close(fig)
    
    def test_plot_with_fill(self):
        """Test plot with filled area."""
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('test', universe, triangular,
                                               a=2, b=5, c=8)
        
        fig = plot_fuzzy_set(fs, fill=True)
        
        # Check that fill was added (PolyCollection in axes)
        ax = fig.axes[0]
        assert len(ax.collections) > 0  # Fill creates collections
        plt.close(fig)
    
    def test_plot_without_fill(self):
        """Test plot without fill."""
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('test', universe, triangular,
                                               a=2, b=5, c=8)
        
        fig = plot_fuzzy_set(fs, fill=False)
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_color(self):
        """Test plot with custom color."""
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('test', universe, triangular,
                                               a=2, b=5, c=8)
        
        fig = plot_fuzzy_set(fs, color='green')
        
        ax = fig.axes[0]
        assert ax.lines[0].get_color() == 'green'
        plt.close(fig)
    
    def test_custom_title(self):
        """Test plot with custom title."""
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('test', universe, triangular,
                                               a=2, b=5, c=8)
        
        fig = plot_fuzzy_set(fs, title='Custom Title')
        
        assert fig.axes[0].get_title() == 'Custom Title'
        plt.close(fig)
    
    def test_automatic_title_from_name(self):
        """Test automatic title generation from fuzzy set name."""
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('temperature', universe, triangular,
                                               a=2, b=5, c=8)
        
        fig = plot_fuzzy_set(fs)
        
        assert 'temperature' in fig.axes[0].get_title()
        plt.close(fig)
    
    def test_plot_on_existing_axes(self):
        """Test plotting on existing axes."""
        fig, ax = plt.subplots()
        universe = np.linspace(0, 10, 11)
        fs = FuzzySet.from_membership_function('test', universe, triangular,
                                               a=2, b=5, c=8)
        
        result_fig = plot_fuzzy_set(fs, ax=ax)
        
        assert result_fig is fig
        plt.close(fig)


class TestPlotInferenceResult:
    """Test plot_inference_result function."""
    
    def test_basic_inference_plot(self):
        """Test basic inference result plot."""
        universe = np.linspace(0, 100, 101)
        mu = np.concatenate([np.zeros(30), np.linspace(0, 1, 20), 
                            np.ones(21), np.linspace(1, 0, 20), np.zeros(10)])
        crisp_value = 50.0
        
        fig = plot_inference_result(universe, mu, crisp_value)
        
        assert isinstance(fig, Figure)
        ax = fig.axes[0]
        assert len(ax.lines) >= 2  # Aggregated + defuzzified line
        plt.close(fig)
    
    def test_custom_colors(self):
        """Test plot with custom colors."""
        universe = np.linspace(0, 100, 101)
        mu = np.zeros(101)
        mu[50] = 1.0
        crisp_value = 50.0
        
        fig = plot_inference_result(universe, mu, crisp_value,
                                    color='blue', defuzz_color='green')
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_custom_title_and_labels(self):
        """Test custom title and labels."""
        universe = np.linspace(0, 100, 101)
        mu = np.zeros(101)
        crisp_value = 50.0
        
        fig = plot_inference_result(universe, mu, crisp_value,
                                    title='Fan Speed Control',
                                    xlabel='Speed (%)',
                                    ylabel='Membership')
        
        ax = fig.axes[0]
        assert ax.get_title() == 'Fan Speed Control'
        assert ax.get_xlabel() == 'Speed (%)'
        assert ax.get_ylabel() == 'Membership'
        plt.close(fig)
    
    def test_crisp_value_marker(self):
        """Test that crisp value is marked on plot."""
        universe = np.linspace(0, 100, 101)
        mu = np.zeros(101)
        crisp_value = 75.0
        
        fig = plot_inference_result(universe, mu, crisp_value)
        
        ax = fig.axes[0]
        # Check for vertical line (axvline creates Line2D)
        assert len(ax.lines) >= 1
        plt.close(fig)
    
    def test_plot_on_existing_axes(self):
        """Test plotting on existing axes."""
        fig, ax = plt.subplots()
        universe = np.linspace(0, 100, 101)
        mu = np.zeros(101)
        crisp_value = 50.0
        
        result_fig = plot_inference_result(universe, mu, crisp_value, ax=ax)
        
        assert result_fig is fig
        plt.close(fig)


class TestIntegration:
    """Integration tests with real fuzzy logic scenarios."""
    
    def test_temperature_control_visualization(self):
        """Test complete temperature control system visualization."""
        universe = np.linspace(0, 100, 101)
        
        # Create membership functions
        cold = FuzzySet.from_membership_function('cold', universe, triangular,
                                                 a=0, b=0, c=40)
        warm = FuzzySet.from_membership_function('warm', universe, triangular,
                                                 a=20, b=50, c=80)
        hot = FuzzySet.from_membership_function('hot', universe, triangular,
                                                a=60, b=100, c=100)
        
        # Plot all membership functions
        fig = plot_mfs(universe, [cold, warm, hot],
                      labels=['Cold', 'Warm', 'Hot'],
                      title='Temperature Membership Functions',
                      xlabel='Temperature (°C)')
        
        assert isinstance(fig, Figure)
        plt.close(fig)
    
    def test_relation_composition_visualization(self):
        """Test visualization of relation composition."""
        # Create sample relations
        R = np.array([[0.8, 0.3], [0.5, 0.9]])
        S = np.array([[0.6, 0.4], [0.2, 0.8]])
        
        # Visualize first relation
        fig1 = plot_relation(R, xlabels=['x1', 'x2'], ylabels=['y1', 'y2'],
                           title='Relation R')
        assert isinstance(fig1, Figure)
        plt.close(fig1)
        
        # Visualize second relation
        fig2 = plot_relation(S, xlabels=['y1', 'y2'], ylabels=['z1', 'z2'],
                           title='Relation S')
        assert isinstance(fig2, Figure)
        plt.close(fig2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
