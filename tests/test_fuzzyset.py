"""
Unit tests for FuzzySet class.
"""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from fuzzy_toolbox.fuzzyset import FuzzySet
from fuzzy_toolbox.membership import triangular, trapezoidal, gaussian


class TestFuzzySetCreation:
    """Tests for FuzzySet creation and validation."""
    
    def test_basic_creation(self):
        """Test basic FuzzySet creation."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        
        fs = FuzzySet("test", universe, mu)
        
        assert fs.name == "test"
        assert len(fs.universe) == 11
        assert len(fs.mu) == 11
        np.testing.assert_array_equal(fs.universe, universe)
        np.testing.assert_array_equal(fs.mu, mu)
    
    def test_validation_different_lengths(self):
        """Test that different length arrays raise error."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.5, 1.0])
        
        with pytest.raises(ValueError, match="same length"):
            FuzzySet("test", universe, mu)
    
    def test_validation_mu_out_of_range(self):
        """Test that mu values outside [0, 1] raise error."""
        universe = np.linspace(0, 10, 5)
        mu = np.array([0, 0.5, 1.5, 0.5, 0])  # 1.5 is invalid
        
        with pytest.raises(ValueError, match="must be in"):
            FuzzySet("test", universe, mu)
    
    def test_validation_negative_mu(self):
        """Test that negative mu values raise error."""
        universe = np.linspace(0, 10, 5)
        mu = np.array([0, 0.5, -0.1, 0.5, 0])
        
        with pytest.raises(ValueError, match="must be in"):
            FuzzySet("test", universe, mu)
    
    def test_validation_empty_universe(self):
        """Test that empty universe raises error."""
        universe = np.array([])
        mu = np.array([])
        
        with pytest.raises(ValueError, match="cannot be empty"):
            FuzzySet("test", universe, mu)
    
    def test_validation_unsorted_universe(self):
        """Test that unsorted universe raises error."""
        universe = np.array([0, 2, 1, 3, 4])  # Not sorted
        mu = np.array([0, 0.5, 0.8, 0.5, 0])
        
        with pytest.raises(ValueError, match="sorted"):
            FuzzySet("test", universe, mu)
    
    def test_auto_conversion_to_numpy(self):
        """Test that lists are converted to numpy arrays."""
        universe = [0, 1, 2, 3, 4, 5]
        mu = [0, 0.2, 0.5, 0.8, 0.5, 0]
        
        fs = FuzzySet("test", universe, mu)
        
        assert isinstance(fs.universe, np.ndarray)
        assert isinstance(fs.mu, np.ndarray)


class TestFromMembershipFunction:
    """Tests for from_membership_function constructor."""
    
    def test_triangular_constructor(self):
        """Test creating FuzzySet from triangular function."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function(
            "medium", universe, triangular, a=2, b=5, c=8
        )
        
        assert fs.name == "medium"
        assert len(fs.universe) == 101
        assert fs.mu[50] == pytest.approx(1.0)  # Peak at x=5
    
    def test_gaussian_constructor(self):
        """Test creating FuzzySet from gaussian function."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function(
            "centered", universe, gaussian, mean=5.0, sigma=1.5
        )
        
        assert fs.name == "centered"
        assert fs.mu[50] == pytest.approx(1.0)  # Peak at mean
    
    def test_trapezoidal_constructor(self):
        """Test creating FuzzySet from trapezoidal function."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function(
            "plateau", universe, trapezoidal, a=2, b=4, c=6, d=8
        )
        
        assert fs.name == "plateau"
        # Check plateau region
        assert fs.mu[40] == pytest.approx(1.0)
        assert fs.mu[60] == pytest.approx(1.0)


class TestCrispPoint:
    """Tests for crisp_point constructor."""
    
    def test_crisp_point_creation(self):
        """Test creating a singleton fuzzy set."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.crisp_point("exact_5", universe, 5.0)
        
        assert fs.name == "exact_5"
        # Find the index closest to 5.0
        idx = np.argmin(np.abs(universe - 5.0))
        assert fs.mu[idx] == pytest.approx(1.0)
        
        # All other values should be 0
        mu_copy = fs.mu.copy()
        mu_copy[idx] = 0
        assert np.all(mu_copy == 0.0)
    
    def test_crisp_point_different_locations(self):
        """Test crisp points at different locations."""
        universe = np.linspace(0, 100, 1001)
        
        for value in [0, 25, 50, 75, 100]:
            fs = FuzzySet.crisp_point(f"exact_{value}", universe, float(value))
            assert fs.height() == pytest.approx(1.0)


class TestCopyAndClone:
    """Tests for copy and clone methods."""
    
    def test_copy(self):
        """Test that copy creates independent copy."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs1 = FuzzySet("original", universe, mu)
        
        fs2 = fs1.copy()
        
        # Should have same data
        assert fs2.name == "original"
        np.testing.assert_array_equal(fs2.universe, fs1.universe)
        np.testing.assert_array_equal(fs2.mu, fs1.mu)
        
        # But independent arrays
        assert fs2.universe is not fs1.universe
        assert fs2.mu is not fs1.mu
        
        # Modifying copy shouldn't affect original
        fs2.mu[5] = 0.5
        assert fs2.mu[5] != fs1.mu[5]
    
    def test_clone_with_new_name(self):
        """Test cloning with a new name."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs1 = FuzzySet("original", universe, mu)
        
        fs2 = fs1.clone("cloned")
        
        assert fs2.name == "cloned"
        assert fs1.name == "original"
        np.testing.assert_array_equal(fs2.mu, fs1.mu)
    
    def test_clone_without_new_name(self):
        """Test cloning without specifying new name."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs1 = FuzzySet("original", universe, mu)
        
        fs2 = fs1.clone()
        
        assert fs2.name == "original"


class TestOperators:
    """Tests for fuzzy set operators."""
    
    def test_and_operator(self):
        """Test fuzzy AND (minimum)."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        mu2 = np.array([0, 0.3, 0.5, 0.7, 0.9, 0.5, 0.3, 0.1, 0, 0, 0])
        
        fs1 = FuzzySet("A", universe, mu1)
        fs2 = FuzzySet("B", universe, mu2)
        
        fs_and = fs1 & fs2
        
        assert "(A AND B)" in fs_and.name
        np.testing.assert_array_equal(fs_and.mu, np.minimum(mu1, mu2))
    
    def test_or_operator(self):
        """Test fuzzy OR (maximum)."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        mu2 = np.array([0, 0.3, 0.5, 0.7, 0.9, 0.5, 0.3, 0.1, 0, 0, 0])
        
        fs1 = FuzzySet("A", universe, mu1)
        fs2 = FuzzySet("B", universe, mu2)
        
        fs_or = fs1 | fs2
        
        assert "(A OR B)" in fs_or.name
        np.testing.assert_array_equal(fs_or.mu, np.maximum(mu1, mu2))
    
    def test_not_operator(self):
        """Test fuzzy NOT (complement)."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        
        fs = FuzzySet("A", universe, mu)
        fs_not = ~fs
        
        assert "NOT(A)" in fs_not.name
        np.testing.assert_array_almost_equal(fs_not.mu, 1.0 - mu)
    
    def test_scalar_multiply(self):
        """Test scalar multiplication."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        
        fs = FuzzySet("A", universe, mu)
        fs_scaled = fs * 0.5
        
        assert "A*0.5" in fs_scaled.name
        np.testing.assert_array_almost_equal(fs_scaled.mu, mu * 0.5)
    
    def test_scalar_multiply_right(self):
        """Test right scalar multiplication (scalar * FuzzySet)."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        
        fs = FuzzySet("A", universe, mu)
        fs_scaled = 0.5 * fs
        
        np.testing.assert_array_almost_equal(fs_scaled.mu, mu * 0.5)
    
    def test_scalar_multiply_clipping(self):
        """Test that scalar multiplication clips to [0, 1]."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0])
        
        fs = FuzzySet("A", universe, mu)
        fs_scaled = fs * 2.0  # Would exceed 1.0
        
        assert np.all(fs_scaled.mu <= 1.0)
        assert fs_scaled.mu[5] == 1.0  # Clipped
    
    def test_incompatible_universes_and(self):
        """Test that AND with incompatible universe raises error."""
        universe1 = np.linspace(0, 10, 11)
        universe2 = np.linspace(0, 10, 21)
        mu = np.linspace(0, 1, len(universe1))
        
        fs1 = FuzzySet("A", universe1, mu)
        fs2 = FuzzySet("B", universe2, np.linspace(0, 1, len(universe2)))
        
        with pytest.raises(ValueError, match="Incompatible"):
            _ = fs1 & fs2
    
    def test_incompatible_universes_or(self):
        """Test that OR with incompatible universe raises error."""
        universe1 = np.linspace(0, 10, 11)
        universe2 = np.linspace(0, 20, 11)
        mu = np.linspace(0, 1, 11)
        
        fs1 = FuzzySet("A", universe1, mu)
        fs2 = FuzzySet("B", universe2, mu)
        
        with pytest.raises(ValueError, match="same values"):
            _ = fs1 | fs2
    
    def test_multiply_invalid_type(self):
        """Test that multiplying by non-scalar raises error."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("A", universe, mu)
        
        with pytest.raises(TypeError):
            _ = fs * "invalid"


class TestPowerOperations:
    """Tests for power, concentrate, and dilate operations."""
    
    def test_power(self):
        """Test power operation."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8])
        
        fs = FuzzySet("A", universe, mu)
        fs_pow = fs.power(2)
        
        np.testing.assert_array_almost_equal(fs_pow.mu, mu ** 2)
    
    def test_concentrate(self):
        """Test concentration (power of 2)."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8])
        
        fs = FuzzySet("A", universe, mu)
        fs_conc = fs.concentrate()
        
        # Concentration should reduce intermediate values
        assert fs_conc.mu[1] < fs.mu[1]  # 0.1^2 < 0.1
        assert fs_conc.mu[8] == pytest.approx(1.0)  # Peak unchanged
    
    def test_dilate(self):
        """Test dilation (square root)."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8])
        
        fs = FuzzySet("A", universe, mu)
        fs_dil = fs.dilate()
        
        # Dilation should increase intermediate values
        assert fs_dil.mu[1] > fs.mu[1]  # sqrt(0.1) > 0.1
        assert fs_dil.mu[8] == pytest.approx(1.0)  # Peak unchanged
    
    def test_power_negative_raises_error(self):
        """Test that negative power raises error."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("A", universe, mu)
        
        with pytest.raises(ValueError):
            fs.power(-1)


class TestSetProperties:
    """Tests for fuzzy set properties."""
    
    def test_support(self):
        """Test support calculation."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.2, 0.5, 0.8, 1.0, 0.8, 0.5, 0.2, 0, 0])
        
        fs = FuzzySet("A", universe, mu)
        support = fs.support()
        
        # Support should include elements where mu > 0
        expected = universe[2:9]
        np.testing.assert_array_equal(support, expected)
    
    def test_core(self):
        """Test core calculation."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        
        fs = FuzzySet("A", universe, mu)
        core = fs.core()
        
        # Core should include elements where mu == 1
        expected = universe[4:7]
        np.testing.assert_array_equal(core, expected)
    
    def test_alpha_cut(self):
        """Test alpha-cut."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.1, 0.3, 0.5, 0.7, 1.0, 0.7, 0.5, 0.3, 0.1, 0])
        
        fs = FuzzySet("A", universe, mu)
        
        # Alpha-cut at 0.5
        alpha_05 = fs.alpha_cut(0.5)
        expected = universe[3:8]
        np.testing.assert_array_equal(alpha_05, expected)
    
    def test_alpha_cut_invalid(self):
        """Test that invalid alpha raises error."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("A", universe, mu)
        
        with pytest.raises(ValueError):
            fs.alpha_cut(1.5)
        
        with pytest.raises(ValueError):
            fs.alpha_cut(-0.1)
    
    def test_height(self):
        """Test height calculation."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.7, 0.5, 0.3, 0.1, 0])
        
        fs = FuzzySet("A", universe, mu)
        
        assert fs.height() == pytest.approx(0.9)
    
    def test_is_normal_true(self):
        """Test is_normal for normal set."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.5, 0.8, 1.0, 1.0, 0.8, 0.5, 0.2, 0, 0])
        
        fs = FuzzySet("A", universe, mu)
        
        assert fs.is_normal() is True
    
    def test_is_normal_false(self):
        """Test is_normal for subnormal set."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.2, 0.5, 0.8, 0.9, 0.9, 0.8, 0.5, 0.2, 0, 0])
        
        fs = FuzzySet("A", universe, mu)
        
        assert fs.is_normal() is False
    
    def test_normalize(self):
        """Test normalization."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0])
        
        fs = FuzzySet("A", universe, mu)
        fs_norm = fs.normalize()
        
        assert fs_norm.is_normal() is True
        assert fs_norm.height() == pytest.approx(1.0)
        # Check that proportions are maintained
        assert fs_norm.mu[1] == pytest.approx(0.1 / 0.5)
    
    def test_centroid(self):
        """Test centroid calculation."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        
        fs = FuzzySet("A", universe, mu)
        centroid = fs.centroid()
        
        # For symmetric triangle, centroid should be at peak
        assert centroid == pytest.approx(5.0, abs=0.1)
    
    def test_centroid_empty_set_raises_error(self):
        """Test that centroid of empty set raises error."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        
        fs = FuzzySet("empty", universe, mu)
        
        with pytest.raises(ValueError, match="empty"):
            fs.centroid()


class TestPlotting:
    """Tests for plotting methods."""
    
    def test_plot_returns_figure_and_axes(self):
        """Test that plot returns figure and axes."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("test", universe, mu)
        
        fig, ax = fs.plot(show=False)
        
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)
    
    def test_plot_with_existing_axes(self):
        """Test plotting on existing axes."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("test", universe, mu)
        
        fig, ax = plt.subplots()
        fig2, ax2 = fs.plot(ax=ax, show=False)
        
        assert fig2 is fig
        assert ax2 is ax
        plt.close(fig)
    
    def test_get_plot_data(self):
        """Test getting plot data."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("test", universe, mu)
        
        x, y = fs.get_plot_data()
        
        np.testing.assert_array_equal(x, universe)
        np.testing.assert_array_equal(y, mu)
        
        # Should be copies
        assert x is not fs.universe
        assert y is not fs.mu


class TestStringRepresentations:
    """Tests for string representations."""
    
    def test_repr(self):
        """Test __repr__ method."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("medium", universe, mu)
        
        repr_str = repr(fs)
        
        assert "FuzzySet" in repr_str
        assert "medium" in repr_str
        assert "0.00" in repr_str  # universe start
        assert "10.00" in repr_str  # universe end
    
    def test_str(self):
        """Test __str__ method."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("medium", universe, mu)
        
        str_repr = str(fs)
        
        assert "medium" in str_repr
        # Check that it shows either "normal" or "height=" based on actual normality
        assert ("normal" in str_repr) or ("height=" in str_repr)
    
    def test_str_subnormal(self):
        """Test __str__ for subnormal set."""
        universe = np.linspace(0, 10, 100)
        mu = triangular(universe, 2, 5, 8) * 0.8
        fs = FuzzySet("test", universe, mu)
        
        str_repr = str(fs)
        
        assert "height=" in str_repr


class TestEquality:
    """Tests for equality comparison."""
    
    def test_equality_true(self):
        """Test that equal fuzzy sets are equal."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        
        fs1 = FuzzySet("A", universe, mu)
        fs2 = FuzzySet("A", universe.copy(), mu.copy())
        
        assert fs1 == fs2
    
    def test_equality_different_name(self):
        """Test that different names make sets unequal."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        
        fs1 = FuzzySet("A", universe, mu)
        fs2 = FuzzySet("B", universe, mu)
        
        assert fs1 != fs2
    
    def test_equality_different_mu(self):
        """Test that different mu makes sets unequal."""
        universe = np.linspace(0, 10, 11)
        mu1 = triangular(universe, 2, 5, 8)
        mu2 = trapezoidal(universe, 2, 4, 6, 8)
        
        fs1 = FuzzySet("A", universe, mu1)
        fs2 = FuzzySet("A", universe, mu2)
        
        assert fs1 != fs2
    
    def test_equality_different_type(self):
        """Test comparison with non-FuzzySet."""
        universe = np.linspace(0, 10, 11)
        mu = triangular(universe, 2, 5, 8)
        fs = FuzzySet("A", universe, mu)
        
        assert fs != "not a fuzzyset"
        assert fs != 42
        assert fs != None


class TestComplexOperations:
    """Tests for complex combinations of operations."""
    
    def test_combined_operators(self):
        """Test combining multiple operators."""
        universe = np.linspace(0, 10, 101)
        
        fs1 = FuzzySet.from_membership_function("A", universe, triangular, a=2, b=4, c=6)
        fs2 = FuzzySet.from_membership_function("B", universe, triangular, a=4, b=6, c=8)
        
        # (A OR B) AND ~A
        result = (fs1 | fs2) & ~fs1
        
        assert isinstance(result, FuzzySet)
        assert len(result.mu) == len(universe)
    
    def test_chained_power_operations(self):
        """Test chaining power operations."""
        universe = np.linspace(0, 10, 101)
        mu = gaussian(universe, 5.0, 2.0)
        fs = FuzzySet("test", universe, mu)
        
        # Concentrate then dilate
        result = fs.concentrate().dilate()
        
        # Should be close to original for values near 0 and 1
        # but different for intermediate values
        assert result.height() == pytest.approx(1.0)
