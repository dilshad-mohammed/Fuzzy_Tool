"""
Unit tests for fuzzy membership functions.
"""

import numpy as np
import pytest
from fuzzy_toolbox.membership import (
    triangular, trapezoidal, gaussian, singleton, custom_from_points,
    trimf, trapmf, gaussmf
)


class TestTriangular:
    """Tests for triangular membership function."""
    
    def test_basic_triangle(self):
        """Test basic triangular shape."""
        x = np.linspace(0, 10, 101)
        mu = triangular(x, 2, 5, 8)
        
        # Check peak
        assert mu[50] == pytest.approx(1.0)  # x=5
        
        # Check feet
        assert mu[20] == pytest.approx(0.0)  # x=2
        assert mu[80] == pytest.approx(0.0)  # x=8
        
        # Check outside range
        assert mu[0] == pytest.approx(0.0)   # x=0
        assert mu[100] == pytest.approx(0.0) # x=10
        
    def test_triangle_slopes(self):
        """Test that slopes are linear."""
        x = np.array([2, 3, 4, 5, 6, 7, 8])
        mu = triangular(x, 2, 5, 8)
        
        # Left slope: should increase linearly
        np.testing.assert_array_almost_equal(
            mu[:4], 
            [0.0, 1/3, 2/3, 1.0]
        )
        
        # Right slope: should decrease linearly
        np.testing.assert_array_almost_equal(
            mu[3:], 
            [1.0, 2/3, 1/3, 0.0]
        )
    
    def test_triangle_scalar_input(self):
        """Test with scalar input."""
        mu = triangular(5.0, 2, 5, 8)
        assert isinstance(mu, np.ndarray)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(1.0)
    
    def test_triangle_degenerate_cases(self):
        """Test edge cases."""
        x = np.linspace(0, 10, 11)
        
        # a == b (instant rise)
        mu = triangular(x, 3, 3, 7)
        assert mu[3] == pytest.approx(1.0)
        
        # b == c (instant fall)
        mu = triangular(x, 3, 7, 7)
        assert mu[7] == pytest.approx(1.0)
    
    def test_triangle_invalid_params(self):
        """Test that invalid parameters raise errors."""
        x = np.linspace(0, 10, 11)
        
        with pytest.raises(ValueError):
            triangular(x, 5, 3, 8)  # a > b
        
        with pytest.raises(ValueError):
            triangular(x, 2, 8, 5)  # b > c
    
    def test_triangle_clipping(self):
        """Test that output is clipped to [0, 1]."""
        x = np.linspace(0, 10, 101)
        mu = triangular(x, 2, 5, 8)
        
        assert np.all(mu >= 0.0)
        assert np.all(mu <= 1.0)


class TestTrapezoidal:
    """Tests for trapezoidal membership function."""
    
    def test_basic_trapezoid(self):
        """Test basic trapezoidal shape."""
        x = np.linspace(0, 10, 101)
        mu = trapezoidal(x, 2, 4, 6, 8)
        
        # Check plateau
        assert mu[40] == pytest.approx(1.0)  # x=4
        assert mu[50] == pytest.approx(1.0)  # x=5
        assert mu[60] == pytest.approx(1.0)  # x=6
        
        # Check feet
        assert mu[20] == pytest.approx(0.0)  # x=2
        assert mu[80] == pytest.approx(0.0)  # x=8
        
        # Check outside range
        assert mu[0] == pytest.approx(0.0)
        assert mu[100] == pytest.approx(0.0)
    
    def test_trapezoid_slopes(self):
        """Test that slopes are linear."""
        x = np.array([2, 3, 4, 5, 6, 7, 8])
        mu = trapezoidal(x, 2, 4, 6, 8)
        
        np.testing.assert_array_almost_equal(
            mu,
            [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0]
        )
    
    def test_trapezoid_to_triangle(self):
        """Test that trapezoid reduces to triangle when b == c."""
        x = np.linspace(0, 10, 101)
        trap = trapezoidal(x, 2, 5, 5, 8)
        tri = triangular(x, 2, 5, 8)
        
        np.testing.assert_array_almost_equal(trap, tri)
    
    def test_trapezoid_scalar_input(self):
        """Test with scalar input."""
        mu = trapezoidal(5.0, 2, 4, 6, 8)
        assert isinstance(mu, np.ndarray)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(1.0)
    
    def test_trapezoid_invalid_params(self):
        """Test that invalid parameters raise errors."""
        x = np.linspace(0, 10, 11)
        
        with pytest.raises(ValueError):
            trapezoidal(x, 4, 2, 6, 8)  # a > b
        
        with pytest.raises(ValueError):
            trapezoidal(x, 2, 6, 4, 8)  # b > c
        
        with pytest.raises(ValueError):
            trapezoidal(x, 2, 4, 8, 6)  # c > d
    
    def test_trapezoid_clipping(self):
        """Test that output is clipped to [0, 1]."""
        x = np.linspace(0, 10, 101)
        mu = trapezoidal(x, 2, 4, 6, 8)
        
        assert np.all(mu >= 0.0)
        assert np.all(mu <= 1.0)


class TestGaussian:
    """Tests for Gaussian membership function."""
    
    def test_basic_gaussian(self):
        """Test basic Gaussian shape."""
        x = np.linspace(0, 10, 101)
        mu = gaussian(x, 5.0, 1.0)
        
        # Check peak at mean
        assert mu[50] == pytest.approx(1.0)  # x=5
        
        # Check symmetry
        assert mu[40] == pytest.approx(mu[60])  # x=4 and x=6
        assert mu[30] == pytest.approx(mu[70])  # x=3 and x=7
    
    def test_gaussian_width(self):
        """Test that sigma controls width."""
        x = np.linspace(0, 10, 101)
        mu_narrow = gaussian(x, 5.0, 0.5)
        mu_wide = gaussian(x, 5.0, 2.0)
        
        # At x=6 (1 unit from mean), narrower should be smaller
        assert mu_narrow[60] < mu_wide[60]
        
        # At mean, both should be 1
        assert mu_narrow[50] == pytest.approx(1.0)
        assert mu_wide[50] == pytest.approx(1.0)
    
    def test_gaussian_scalar_input(self):
        """Test with scalar input."""
        mu = gaussian(5.0, 5.0, 1.0)
        assert isinstance(mu, np.ndarray)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(1.0)
    
    def test_gaussian_invalid_sigma(self):
        """Test that invalid sigma raises error."""
        x = np.linspace(0, 10, 11)
        
        with pytest.raises(ValueError):
            gaussian(x, 5.0, 0.0)
        
        with pytest.raises(ValueError):
            gaussian(x, 5.0, -1.0)
    
    def test_gaussian_standard_deviation(self):
        """Test that values at ±sigma are correct."""
        x = np.array([3.0, 5.0, 7.0])
        mu = gaussian(x, 5.0, 2.0)
        
        # At mean
        assert mu[1] == pytest.approx(1.0)
        
        # At ±1 sigma (should be exp(-0.5))
        expected_at_sigma = np.exp(-0.5)
        assert mu[0] == pytest.approx(expected_at_sigma)
        assert mu[2] == pytest.approx(expected_at_sigma)
    
    def test_gaussian_clipping(self):
        """Test that output is clipped to [0, 1]."""
        x = np.linspace(-10, 20, 301)
        mu = gaussian(x, 5.0, 1.5)
        
        assert np.all(mu >= 0.0)
        assert np.all(mu <= 1.0)


class TestSingleton:
    """Tests for singleton membership function."""
    
    def test_basic_singleton(self):
        """Test basic singleton behavior."""
        x = np.array([1, 2, 3, 4, 5])
        mu = singleton(x, 3.0)
        
        np.testing.assert_array_equal(
            mu,
            [0.0, 0.0, 1.0, 0.0, 0.0]
        )
    
    def test_singleton_scalar_input(self):
        """Test with scalar input."""
        mu = singleton(5.0, 5.0)
        assert isinstance(mu, np.ndarray)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(1.0)
        
        mu = singleton(3.0, 5.0)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(0.0)
    
    def test_singleton_floating_point(self):
        """Test with floating point location."""
        x = np.linspace(0, 10, 101)
        mu = singleton(x, 5.5)
        
        # Find where x is closest to 5.5
        idx = np.argmin(np.abs(x - 5.5))
        
        # Should be 1 at that location
        assert mu[idx] == pytest.approx(1.0)
        
        # Should be 0 everywhere else (with tolerance)
        mu_copy = mu.copy()
        mu_copy[idx] = 0
        assert np.all(mu_copy == 0.0)
    
    def test_singleton_no_match(self):
        """Test when location is not in x array."""
        x = np.array([1.0, 2.0, 4.0, 5.0])
        mu = singleton(x, 3.0)
        
        # No exact match, all should be 0
        np.testing.assert_array_equal(mu, [0.0, 0.0, 0.0, 0.0])


class TestCustomFromPoints:
    """Tests for custom membership function from points."""
    
    def test_basic_custom(self):
        """Test basic custom function."""
        x = np.linspace(0, 10, 11)
        points = [(0, 0), (5, 1), (10, 0)]
        mu = custom_from_points(x, points)
        
        assert mu[0] == pytest.approx(0.0)
        assert mu[5] == pytest.approx(1.0)
        assert mu[10] == pytest.approx(0.0)
    
    def test_custom_interpolation(self):
        """Test linear interpolation between points."""
        x = np.linspace(0, 10, 21)
        points = [(0, 0), (5, 1), (10, 0)]
        mu = custom_from_points(x, points)
        
        # Check midpoints
        assert mu[5] == pytest.approx(0.5)   # x=2.5, halfway from 0 to 1
        assert mu[15] == pytest.approx(0.5)  # x=7.5, halfway from 1 to 0
    
    def test_custom_complex_shape(self):
        """Test more complex shape."""
        x = np.linspace(0, 10, 101)
        points = [(0, 0), (2, 0.5), (4, 0.3), (6, 0.8), (8, 1.0), (10, 0)]
        mu = custom_from_points(x, points)
        
        assert mu[0] == pytest.approx(0.0)
        assert mu[20] == pytest.approx(0.5)
        assert mu[80] == pytest.approx(1.0)
        assert mu[100] == pytest.approx(0.0)
    
    def test_custom_outside_range(self):
        """Test that values outside point range are 0."""
        x = np.linspace(0, 20, 21)
        points = [(5, 0), (10, 1), (15, 0)]
        mu = custom_from_points(x, points)
        
        # Before first point
        assert mu[0] == pytest.approx(0.0)
        assert mu[4] == pytest.approx(0.0)
        
        # After last point
        assert mu[16] == pytest.approx(0.0)
        assert mu[20] == pytest.approx(0.0)
    
    def test_custom_unsorted_points(self):
        """Test that unsorted points are handled correctly."""
        x = np.linspace(0, 10, 11)
        points = [(10, 0), (0, 0), (5, 1)]  # Unsorted
        mu = custom_from_points(x, points)
        
        assert mu[0] == pytest.approx(0.0)
        assert mu[5] == pytest.approx(1.0)
        assert mu[10] == pytest.approx(0.0)
    
    def test_custom_membership_clipping(self):
        """Test that membership values are clipped to [0, 1]."""
        x = np.linspace(0, 10, 11)
        points = [(0, -0.5), (5, 1.5), (10, 0.5)]  # Out of range values
        mu = custom_from_points(x, points)
        
        assert np.all(mu >= 0.0)
        assert np.all(mu <= 1.0)
        assert mu[5] == pytest.approx(1.0)  # Should be clipped to 1.0
    
    def test_custom_invalid_points(self):
        """Test that invalid points raise errors."""
        x = np.linspace(0, 10, 11)
        
        with pytest.raises(ValueError):
            custom_from_points(x, [])  # Empty list
        
        with pytest.raises(ValueError):
            custom_from_points(x, [(5, 1)])  # Single point
    
    def test_custom_scalar_input(self):
        """Test with scalar input."""
        points = [(0, 0), (5, 1), (10, 0)]
        mu = custom_from_points(5.0, points)
        
        assert isinstance(mu, np.ndarray)
        assert len(mu) == 1
        assert mu[0] == pytest.approx(1.0)


class TestConvenienceFunctions:
    """Tests for convenience wrapper functions."""
    
    def test_trimf(self):
        """Test triangular wrapper."""
        x = np.linspace(0, 10, 11)
        mu1 = trimf(x, (2, 5, 8))
        mu2 = triangular(x, 2, 5, 8)
        
        np.testing.assert_array_equal(mu1, mu2)
    
    def test_trapmf(self):
        """Test trapezoidal wrapper."""
        x = np.linspace(0, 10, 11)
        mu1 = trapmf(x, (2, 4, 6, 8))
        mu2 = trapezoidal(x, 2, 4, 6, 8)
        
        np.testing.assert_array_equal(mu1, mu2)
    
    def test_gaussmf(self):
        """Test Gaussian wrapper."""
        x = np.linspace(0, 10, 11)
        mu1 = gaussmf(x, (5.0, 1.5))
        mu2 = gaussian(x, 5.0, 1.5)
        
        np.testing.assert_array_equal(mu1, mu2)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_empty_array(self):
        """Test with empty input arrays."""
        x = np.array([])
        
        mu = triangular(x, 2, 5, 8)
        assert len(mu) == 0
        
        mu = trapezoidal(x, 2, 4, 6, 8)
        assert len(mu) == 0
        
        mu = gaussian(x, 5.0, 1.0)
        assert len(mu) == 0
    
    def test_negative_values(self):
        """Test with negative input values."""
        x = np.linspace(-10, 10, 21)
        
        mu = triangular(x, -5, 0, 5)
        assert mu[5] == pytest.approx(0.0)   # x=-5
        assert mu[10] == pytest.approx(1.0)  # x=0
        assert mu[15] == pytest.approx(0.0)  # x=5
        
        mu = gaussian(x, 0.0, 2.0)
        assert mu[10] == pytest.approx(1.0)  # x=0
    
    def test_very_large_values(self):
        """Test with very large input values."""
        x = np.array([1e6, 1e7, 1e8])
        mu = triangular(x, 1e6, 1e7, 1e8)
        
        assert mu[0] == pytest.approx(0.0)
        assert mu[1] == pytest.approx(1.0)
        assert mu[2] == pytest.approx(0.0)
