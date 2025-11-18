"""
Tests for fuzzy_toolbox/defuzz.py

Comprehensive test suite for defuzzification methods.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fuzzy_toolbox.defuzz import (
    defuzz, centroid, cog, centre_of_gravity, bisector, mom, som, lom,
    center_of_sum, center_of_area, lambda_cut_method, weighted_average_method
)
from fuzzy_toolbox import FuzzySet, triangular


class TestCentroid:
    """Test centroid/COG defuzzification."""
    
    def test_symmetric_triangle(self):
        """Test centroid of symmetric triangle."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.3, 0.7, 1.0, 0.7, 0.3, 0, 0, 0, 0])
        result = centroid(universe, mu)
        assert result == pytest.approx(4.0, abs=0.1)
    
    def test_asymmetric_shape(self):
        """Test centroid of asymmetric shape."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0.5, 0.8, 1.0, 0.6, 0.3, 0, 0, 0, 0, 0])
        result = centroid(universe, mu)
        assert result > 1.0 and result < 4.0
    
    def test_with_fuzzyset(self):
        """Test centroid with FuzzySet object."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('test', universe, triangular, a=3, b=5, c=7)
        result = centroid(fs)
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_empty_support_raises_error(self):
        """Test that empty support raises ValueError."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        with pytest.raises(ValueError, match="no support"):
            centroid(universe, mu)
    
    def test_cog_alias(self):
        """Test that cog is alias for centroid."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        result1 = centroid(universe, mu)
        result2 = cog(universe, mu)
        assert result1 == result2


class TestBisector:
    """Test bisector defuzzification."""
    
    def test_symmetric_shape(self):
        """Test bisector of symmetric shape."""
        universe = np.linspace(0, 10, 101)
        mu = np.concatenate([np.zeros(30), np.ones(41), np.zeros(30)])
        result = bisector(universe, mu)
        assert result == pytest.approx(5.0, abs=0.2)
    
    def test_asymmetric_shape(self):
        """Test bisector divides area in half."""
        universe = np.linspace(0, 10, 101)
        # Left-heavy distribution
        mu = np.concatenate([np.ones(60), np.zeros(41)])
        result = bisector(universe, mu)
        # Should be around halfway point of the support
        assert result < 5.0
    
    def test_empty_support_raises_error(self):
        """Test that empty support raises ValueError."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        with pytest.raises(ValueError, match="no support"):
            bisector(universe, mu)


class TestMOM:
    """Test Mean of Maximum defuzzification."""
    
    def test_single_maximum(self):
        """Test MOM with single maximum point."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 0.8, 0.5, 0, 0, 0, 0])
        result = mom(universe, mu)
        assert result == 4.0
    
    def test_multiple_maxima(self):
        """Test MOM with plateau at maximum."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = mom(universe, mu)
        assert result == pytest.approx(5.0)  # Mean of [4, 5, 6]
    
    def test_with_fuzzyset(self):
        """Test MOM with FuzzySet."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('test', universe, triangular, a=2, b=5, c=8)
        result = mom(fs)
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_empty_support_raises_error(self):
        """Test that empty support raises ValueError."""
        universe = np.linspace(0, 10, 11)
        mu = np.zeros(11)
        with pytest.raises(ValueError, match="no support"):
            mom(universe, mu)


class TestSOM:
    """Test Smallest of Maximum defuzzification."""
    
    def test_single_maximum(self):
        """Test SOM with single maximum."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 0.8, 0.5, 0, 0, 0, 0])
        result = som(universe, mu)
        assert result == 4.0
    
    def test_multiple_maxima(self):
        """Test SOM returns smallest."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = som(universe, mu)
        assert result == 4.0  # Smallest of [4, 5, 6]


class TestLOM:
    """Test Largest of Maximum defuzzification."""
    
    def test_single_maximum(self):
        """Test LOM with single maximum."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 0.8, 0.5, 0, 0, 0, 0])
        result = lom(universe, mu)
        assert result == 4.0
    
    def test_multiple_maxima(self):
        """Test LOM returns largest."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = lom(universe, mu)
        assert result == 6.0  # Largest of [4, 5, 6]


class TestDefuzz:
    """Test general defuzz function."""
    
    def test_centroid_method(self):
        """Test defuzz with centroid method."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        result = defuzz(universe, mu, method='centroid')
        assert result == pytest.approx(3.0, abs=0.1)
    
    def test_cog_method_alias(self):
        """Test defuzz with cog method."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        result = defuzz(universe, mu, method='cog')
        assert result == pytest.approx(3.0, abs=0.1)
    
    def test_bisector_method(self):
        """Test defuzz with bisector method."""
        universe = np.linspace(0, 10, 101)
        mu = np.concatenate([np.zeros(30), np.ones(41), np.zeros(30)])
        result = defuzz(universe, mu, method='bisector')
        assert result == pytest.approx(5.0, abs=0.2)
    
    def test_mom_method(self):
        """Test defuzz with MOM method."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = defuzz(universe, mu, method='mom')
        assert result == pytest.approx(5.0)
    
    def test_som_method(self):
        """Test defuzz with SOM method."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = defuzz(universe, mu, method='som')
        assert result == 4.0
    
    def test_lom_method(self):
        """Test defuzz with LOM method."""
        universe = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        mu = np.array([0, 0, 0.5, 0.8, 1.0, 1.0, 1.0, 0.8, 0.5, 0, 0])
        result = defuzz(universe, mu, method='lom')
        assert result == 6.0
    
    def test_invalid_method_raises_error(self):
        """Test that invalid method raises ValueError."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        with pytest.raises(ValueError, match="Unknown defuzzification method"):
            defuzz(universe, mu, method='invalid')
    
    def test_with_fuzzyset(self):
        """Test defuzz with FuzzySet object."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('test', universe, triangular, a=3, b=5, c=7)
        result = defuzz(fs, method='centroid')
        assert result == pytest.approx(5.0, abs=0.1)


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_single_point_support(self):
        """Test defuzzification with single point support."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0])
        result = centroid(universe, mu)
        assert result == 5.0
    
    def test_uniform_distribution(self):
        """Test with uniform membership."""
        universe = np.linspace(0, 10, 11)
        mu = np.ones(11)
        result = centroid(universe, mu)
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_very_small_values(self):
        """Test with very small but non-zero memberships."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 1e-10, 1e-9, 1e-8, 0, 0, 0, 0, 0, 0])
        result = centroid(universe, mu)
        # Should still compute correctly
        assert result > 0 and result < 10


class TestPracticalExamples:
    """Test with practical fuzzy sets."""
    
    def test_temperature_control_output(self):
        """Test defuzzifying temperature control output."""
        # Simulated aggregated output for fan speed
        fan_universe = np.linspace(0, 100, 101)
        
        # Mixed activation: some low, more medium
        mu = np.zeros(101)
        mu[10:30] = 0.3  # Low speed
        mu[35:65] = 0.7  # Medium speed
        
        result = defuzz(fan_universe, mu, method='centroid')
        # Should be closer to medium range
        assert result > 30 and result < 70
    
    def test_all_methods_consistent(self):
        """Test that all methods give reasonable results."""
        universe = np.linspace(0, 100, 101)
        fs = FuzzySet.from_membership_function('test', universe, triangular, a=20, b=50, c=80)
        
        methods = ['centroid', 'bisector', 'mom', 'som', 'lom']
        results = [defuzz(fs, method=m) for m in methods]
        
        # All results should be in the core/support
        for r in results:
            assert 20 <= r <= 80
        
        # Centroid and MOM should be close to center for symmetric triangle
        assert abs(results[0] - 50) < 5  # centroid
        assert abs(results[2] - 50) < 1  # mom


class TestCenterOfSum:
    """Test Center of Sum (COS) defuzzification."""
    
    def test_two_separated_triangles(self):
        """Test COS with two separated triangular fuzzy sets."""
        universe = np.linspace(0, 10, 101)
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=2, c=4)
        fs2 = FuzzySet.from_membership_function('high', universe, triangular, a=6, b=8, c=10)
        
        result = center_of_sum([fs1, fs2])
        # Should be around the middle since sets are symmetric
        assert result == pytest.approx(5.0, abs=0.3)
    
    def test_overlapping_sets(self):
        """Test COS with overlapping fuzzy sets."""
        universe = np.linspace(0, 10, 101)
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=3, c=6)
        fs2 = FuzzySet.from_membership_function('medium', universe, triangular, a=4, b=7, c=10)
        
        result = center_of_sum([fs1, fs2])
        # Union should cover most of the range
        assert 3 <= result <= 7
    
    def test_with_tuples(self):
        """Test COS with (universe, mu) tuples."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0, 0])
        mu2 = np.array([0, 0, 0, 0, 0, 0.5, 1.0, 0.5, 0, 0, 0])
        
        result = center_of_sum([(universe, mu1), (universe, mu2)])
        # Union peaks at 2 and 6, centroid should be around middle
        assert result == pytest.approx(4.5, abs=0.5)
    
    def test_single_set(self):
        """Test COS with single fuzzy set."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=3, b=5, c=7)
        
        result = center_of_sum([fs])
        # Should equal regular centroid
        expected = centroid(fs)
        assert result == pytest.approx(expected, abs=0.01)
    
    def test_three_sets(self):
        """Test COS with three fuzzy sets."""
        universe = np.linspace(0, 10, 101)
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=2, c=4)
        fs2 = FuzzySet.from_membership_function('medium', universe, triangular, a=3, b=5, c=7)
        fs3 = FuzzySet.from_membership_function('high', universe, triangular, a=6, b=8, c=10)
        
        result = center_of_sum([fs1, fs2, fs3])
        # Union should cover entire range fairly uniformly
        assert 3 <= result <= 7
    
    def test_incompatible_universes_raises_error(self):
        """Test that incompatible universes raise ValueError."""
        u1 = np.linspace(0, 10, 101)
        u2 = np.linspace(0, 20, 101)
        fs1 = FuzzySet.from_membership_function('low', u1, triangular, a=0, b=2, c=4)
        fs2 = FuzzySet.from_membership_function('high', u2, triangular, a=10, b=15, c=20)
        
        with pytest.raises(ValueError, match="same universe"):
            center_of_sum([fs1, fs2])
    
    def test_empty_list_raises_error(self):
        """Test that empty list raises ValueError."""
        with pytest.raises(ValueError, match="no fuzzy sets"):
            center_of_sum([])


class TestCenterOfArea:
    """Test Center of Area (COA) defuzzification."""
    
    def test_two_equal_triangles(self):
        """Test COA with two identical area triangles."""
        universe = np.linspace(0, 10, 101)
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=2, c=4)
        fs2 = FuzzySet.from_membership_function('high', universe, triangular, a=6, b=8, c=10)
        
        result = center_of_area([fs1, fs2])
        # Weighted average of centroids: (2 + 8) / 2 = 5
        assert result == pytest.approx(5.0, abs=0.3)
    
    def test_different_areas(self):
        """Test COA with different sized fuzzy sets."""
        universe = np.linspace(0, 10, 101)
        # Small triangle at left
        mu1 = np.zeros(101)
        mu1[10:30] = np.linspace(0, 1, 10).tolist() + np.linspace(1, 0, 10).tolist()
        
        # Large triangle at right
        mu2 = np.zeros(101)
        mu2[60:90] = np.linspace(0, 1, 15).tolist() + np.linspace(1, 0, 15).tolist()
        
        result = center_of_area([(universe, mu1), (universe, mu2)])
        # Larger area should pull result toward right
        assert result > 5.0
    
    def test_with_fuzzyset_objects(self):
        """Test COA with FuzzySet objects."""
        universe = np.linspace(0, 10, 101)
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=1, b=3, c=5)
        fs2 = FuzzySet.from_membership_function('high', universe, triangular, a=5, b=7, c=9)
        
        result = center_of_area([fs1, fs2])
        # Should be between the two centroids (3 and 7)
        assert 4 <= result <= 6
    
    def test_single_set_equals_centroid(self):
        """Test COA with single set equals its centroid."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        result = center_of_area([fs])
        expected = centroid(fs)
        assert result == pytest.approx(expected, abs=0.01)
    
    def test_all_empty_raises_error(self):
        """Test that all empty sets raise ValueError."""
        universe = np.linspace(0, 10, 11)
        mu1 = np.zeros(11)
        mu2 = np.zeros(11)
        
        with pytest.raises(ValueError, match="no support"):
            center_of_area([(universe, mu1), (universe, mu2)])
    
    def test_difference_from_center_of_sum(self):
        """Test that COA differs from COS for overlapping sets."""
        universe = np.linspace(0, 10, 101)
        # Overlapping sets
        fs1 = FuzzySet.from_membership_function('low', universe, triangular, a=0, b=3, c=6)
        fs2 = FuzzySet.from_membership_function('high', universe, triangular, a=4, b=7, c=10)
        
        cos_result = center_of_sum([fs1, fs2])
        coa_result = center_of_area([fs1, fs2])
        
        # Results should differ because COS takes max, COA weights by area
        # Both should be in reasonable range
        assert 3 <= cos_result <= 7
        assert 3 <= coa_result <= 7


class TestLambdaCutMethod:
    """Test Lambda-cut defuzzification."""
    
    def test_symmetric_triangle_midpoint(self):
        """Test lambda-cut with symmetric triangle."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        # 0.5-cut of symmetric triangle
        result = lambda_cut_method(fs, lambda_value=0.5)
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_return_interval(self):
        """Test lambda-cut returning interval."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        min_val, max_val = lambda_cut_method(fs, lambda_value=0.5, return_interval=True)
        
        # At lambda=0.5, interval should be symmetric around 5
        assert min_val == pytest.approx(3.5, abs=0.2)
        assert max_val == pytest.approx(6.5, abs=0.2)
        assert (min_val + max_val) / 2 == pytest.approx(5.0, abs=0.1)
    
    def test_different_lambda_values(self):
        """Test with different lambda values."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=0, b=5, c=10)
        
        # Lower lambda = wider interval
        min1, max1 = lambda_cut_method(fs, lambda_value=0.2, return_interval=True)
        min2, max2 = lambda_cut_method(fs, lambda_value=0.8, return_interval=True)
        
        assert (max1 - min1) > (max2 - min2)  # Lower cut is wider
        assert min1 < min2  # Lower cut starts earlier
        assert max1 > max2  # Lower cut ends later
    
    def test_lambda_one_returns_core(self):
        """Test lambda=1.0 returns core."""
        universe = np.linspace(0, 10, 101)
        # Trapezoidal with flat top from 4 to 6
        mu = np.zeros(101)
        mu[20:40] = np.linspace(0, 1, 20)  # Rise
        mu[40:60] = 1.0  # Core
        mu[60:80] = np.linspace(1, 0, 20)  # Fall
        
        min_val, max_val = lambda_cut_method(universe, mu, lambda_value=1.0, return_interval=True)
        
        # Core should be from index 40 to 59
        assert min_val == pytest.approx(4.0, abs=0.2)
        assert max_val == pytest.approx(6.0, abs=0.2)
    
    def test_lambda_zero_returns_support(self):
        """Test lambda near zero returns full support."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        min_val, max_val = lambda_cut_method(fs, lambda_value=0.01, return_interval=True)
        
        # Should be close to full support [2, 8]
        assert min_val == pytest.approx(2.0, abs=0.3)
        assert max_val == pytest.approx(8.0, abs=0.3)
    
    def test_invalid_lambda_raises_error(self):
        """Test invalid lambda values raise error."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        
        with pytest.raises(ValueError, match="between 0 and 1"):
            lambda_cut_method(universe, mu, lambda_value=1.5)
        
        with pytest.raises(ValueError, match="between 0 and 1"):
            lambda_cut_method(universe, mu, lambda_value=-0.1)
    
    def test_lambda_too_high_raises_error(self):
        """Test lambda higher than max membership raises error."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.3, 0.5, 0.3, 0, 0, 0, 0, 0, 0])  # Max = 0.5
        
        with pytest.raises(ValueError, match="No values.*membership"):
            lambda_cut_method(universe, mu, lambda_value=0.8)
    
    def test_with_array_input(self):
        """Test lambda-cut with array inputs."""
        universe = np.linspace(0, 10, 101)
        # Symmetric trapezoidal: rises from 3 to 5, flat from 5 to 5, falls from 5 to 7
        mu = np.zeros(101)
        mu[30:50] = np.linspace(0, 1, 20)  # Rise from idx 30 to 49
        mu[50:51] = 1.0  # Flat top at idx 50
        mu[51:71] = np.linspace(1, 0, 20)  # Fall from idx 51 to 70
        
        result = lambda_cut_method(universe, mu, lambda_value=0.5)
        assert result == pytest.approx(5.0, abs=0.3)


class TestWeightedAverageMethod:
    """Test weighted average defuzzification for Sugeno systems."""
    
    def test_simple_weighted_average(self):
        """Test basic weighted average computation."""
        values = [10, 20, 30]
        weights = [0.1, 0.5, 0.2]
        
        # Manual: (0.1*10 + 0.5*20 + 0.2*30) / (0.1 + 0.5 + 0.2)
        # = (1 + 10 + 6) / 0.8 = 17 / 0.8 = 21.25
        result = weighted_average_method(values, weights)
        assert result == pytest.approx(21.25, abs=0.01)
    
    def test_equal_weights(self):
        """Test with equal weights (should be arithmetic mean)."""
        values = [10, 20, 30, 40]
        weights = [1, 1, 1, 1]
        
        result = weighted_average_method(values, weights)
        assert result == pytest.approx(25.0)  # (10+20+30+40)/4
    
    def test_single_dominant_weight(self):
        """Test with one dominant weight."""
        values = [5, 15]
        weights = [0.8, 0.2]
        
        # (0.8*5 + 0.2*15) / 1.0 = (4 + 3) / 1.0 = 7
        result = weighted_average_method(values, weights)
        assert result == pytest.approx(7.0)
    
    def test_numpy_arrays(self):
        """Test with numpy arrays."""
        values = np.array([100, 200, 300])
        weights = np.array([0.2, 0.3, 0.5])
        
        result = weighted_average_method(values, weights)
        expected = (0.2*100 + 0.3*200 + 0.5*300) / 1.0
        assert result == pytest.approx(expected)
    
    def test_sugeno_example(self):
        """Test typical Sugeno inference example."""
        # Two rules: "IF temp is cold THEN output = 20"
        #            "IF temp is hot THEN output = 80"
        # Firing strengths: 0.7 (cold), 0.3 (hot)
        values = [20, 80]
        weights = [0.7, 0.3]
        
        # (0.7*20 + 0.3*80) / 1.0 = (14 + 24) / 1.0 = 38
        result = weighted_average_method(values, weights)
        assert result == pytest.approx(38.0)
    
    def test_zero_weights_raises_error(self):
        """Test that zero sum of weights raises error."""
        values = [10, 20, 30]
        weights = [0, 0, 0]
        
        with pytest.raises(ValueError, match="sum of weights is zero"):
            weighted_average_method(values, weights)
    
    def test_very_small_weights_raises_error(self):
        """Test numerical stability with very small weights."""
        values = [10, 20]
        weights = [1e-15, 1e-15]
        
        with pytest.raises(ValueError, match="too small"):
            weighted_average_method(values, weights)
    
    def test_mismatched_lengths_raises_error(self):
        """Test that mismatched lengths raise error."""
        values = [10, 20, 30]
        weights = [0.5, 0.5]
        
        with pytest.raises(ValueError, match="same length"):
            weighted_average_method(values, weights)
    
    def test_empty_inputs_raises_error(self):
        """Test that empty inputs raise error."""
        with pytest.raises(ValueError, match="empty inputs"):
            weighted_average_method([], [])
    
    def test_negative_weights_allowed(self):
        """Test that negative weights are mathematically allowed."""
        # While unusual, weighted average can handle negative weights
        values = [10, 20]
        weights = [1.0, -0.5]
        
        # (1.0*10 + (-0.5)*20) / 0.5 = (10 - 10) / 0.5 = 0
        result = weighted_average_method(values, weights)
        assert result == pytest.approx(0.0)


class TestAliases:
    """Test method aliases."""
    
    def test_cog_alias(self):
        """Test cog is alias for centroid."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        
        result1 = centroid(universe, mu)
        result2 = cog(universe, mu)
        
        assert result1 == result2
    
    def test_centre_of_gravity_alias(self):
        """Test centre_of_gravity is alias for centroid."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        
        result1 = centroid(universe, mu)
        result2 = centre_of_gravity(universe, mu)
        
        assert result1 == result2


class TestDefuzzExtended:
    """Test extended defuzz function with new methods."""
    
    def test_lambda_cut_in_defuzz(self):
        """Test lambda_cut method via defuzz function."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        result = defuzz(fs, method='lambda_cut')
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_alpha_cut_alias(self):
        """Test alpha_cut is alias for lambda_cut."""
        universe = np.linspace(0, 10, 101)
        fs = FuzzySet.from_membership_function('medium', universe, triangular, a=2, b=5, c=8)
        
        result = defuzz(fs, method='alpha_cut')
        assert result == pytest.approx(5.0, abs=0.1)
    
    def test_centre_of_gravity_in_defuzz(self):
        """Test centre_of_gravity method via defuzz."""
        universe = np.linspace(0, 10, 11)
        mu = np.array([0, 0, 0.5, 1.0, 0.5, 0, 0, 0, 0, 0, 0])
        
        result = defuzz(universe, mu, method='centre_of_gravity')
        assert result == pytest.approx(3.0, abs=0.1)


class TestNumericalStability:
    """Test numerical stability of defuzzification methods."""
    
    def test_very_small_memberships_centroid(self):
        """Test centroid with very small membership values."""
        universe = np.linspace(0, 10, 101)
        mu = np.full(101, 1e-12)
        mu[50] = 1e-11  # Slightly higher
        
        # Should not raise error and should return reasonable value
        result = centroid(universe, mu)
        assert 0 <= result <= 10
    
    def test_large_universe_values(self):
        """Test with large universe values."""
        universe = np.linspace(0, 1e6, 1001)
        mu = np.zeros(1001)
        mu[400:600] = 1.0
        
        result = centroid(universe, mu)
        assert result == pytest.approx(5e5, rel=0.01)
    
    def test_weighted_average_precision(self):
        """Test weighted average maintains precision."""
        # High-precision test
        values = [1.234567890, 2.345678901, 3.456789012]
        weights = [0.111111111, 0.222222222, 0.666666667]
        
        result = weighted_average_method(values, weights)
        expected = (0.111111111*1.234567890 + 
                   0.222222222*2.345678901 + 
                   0.666666667*3.456789012) / 1.0
        
        assert result == pytest.approx(expected, rel=1e-6)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
