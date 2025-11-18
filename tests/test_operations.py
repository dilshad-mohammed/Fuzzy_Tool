"""
Unit tests for fuzzy_toolbox.operations module

Tests all fuzzy operations including:
- Set operations (complement, intersection, union)
- Algebraic operations (product, sum, difference)
- Bounded operations (sum, difference)
- Scalar and power operations
- Cartesian product
"""

import pytest
import numpy as np
from fuzzy_toolbox import FuzzySet, triangular
from fuzzy_toolbox.operations import (
    equality, complement, intersection_min, union_max,
    algebraic_product, algebraic_sum, algebraic_difference,
    bounded_sum, bounded_difference, scalar_multiply, power,
    cartesian_product, AND, OR, NOT
)


class TestEquality:
    """Tests for fuzzy set equality comparison."""
    
    def test_identical_fuzzysets(self):
        """Identical fuzzy sets should be equal."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=2, b=5, c=8)
        assert equality(A, B) is True
    
    def test_different_membership(self):
        """Different membership values should not be equal."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=3, b=5, c=7)
        assert equality(A, B) is False
    
    def test_different_universe(self):
        """Different universes should not be equal."""
        u1 = np.linspace(0, 10, 50)
        u2 = np.linspace(0, 20, 50)
        A = FuzzySet.from_membership_function('A', u1, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u2, triangular, a=2, b=5, c=8)
        assert equality(A, B) is False
    
    def test_with_tolerance(self):
        """Small differences within tolerance should be equal."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet('A', u, np.ones(50) * 0.5)
        B = FuzzySet('B', u, np.ones(50) * 0.5 + 1e-10)
        assert equality(A, B, tolerance=1e-9) is True
        assert equality(A, B, tolerance=1e-11) is False
    
    def test_with_tuples(self):
        """Equality should work with (universe, mu) tuples."""
        u = np.linspace(0, 10, 5)
        mu = np.array([0.2, 0.5, 0.8, 0.5, 0.2])
        A = (u, mu)
        B = (u, mu.copy())
        assert equality(A, B) is True


class TestComplement:
    """Tests for fuzzy complement (NOT) operation."""
    
    def test_complement_fuzzyset(self):
        """Complement should return 1 - mu."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
        not_A = complement(A)
        expected = np.array([1.0, 0.75, 0.5, 0.25, 0.0])
        np.testing.assert_array_almost_equal(not_A.mu, expected)
    
    def test_complement_tuple(self):
        """Complement should work with tuples."""
        u = np.linspace(0, 10, 5)
        mu = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        result = complement((u, mu))
        expected = np.array([0.8, 0.6, 0.4, 0.2, 0.0])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_double_complement(self):
        """Applying complement twice should return original."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        not_not_A = complement(complement(A))
        np.testing.assert_array_almost_equal(A.mu, not_not_A.mu)
    
    def test_complement_name(self):
        """Complement should generate appropriate name."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('Hot', u, np.array([0.0, 0.3, 0.6, 0.8, 1.0]))
        not_A = complement(A)
        assert 'NOT' in not_A.name or 'Hot' in not_A.name
    
    def test_complement_alias(self):
        """NOT alias should work identically to complement."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.2, 0.4, 0.6, 0.8, 1.0]))
        result1 = complement(A)
        result2 = NOT(A)
        np.testing.assert_array_almost_equal(result1.mu, result2.mu)


class TestIntersectionMin:
    """Tests for minimum-based fuzzy intersection (AND)."""
    
    def test_intersection_fuzzyset(self):
        """Intersection should return element-wise minimum."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.2, 0.6, 0.8, 0.4, 0.1]))
        B = FuzzySet('B', u, np.array([0.3, 0.5, 0.7, 0.6, 0.2]))
        C = intersection_min(A, B)
        expected = np.array([0.2, 0.5, 0.7, 0.4, 0.1])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_intersection_tuple(self):
        """Intersection should work with tuples."""
        u = np.linspace(0, 10, 5)
        mu_a = np.array([0.8, 0.6, 0.4, 0.2, 0.1])
        mu_b = np.array([0.5, 0.7, 0.3, 0.4, 0.0])
        result = intersection_min((u, mu_a), (u, mu_b))
        expected = np.array([0.5, 0.6, 0.3, 0.2, 0.0])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_intersection_mismatched_universe(self):
        """Should raise error for different universes."""
        u1 = np.linspace(0, 10, 5)
        u2 = np.linspace(0, 20, 5)
        A = FuzzySet('A', u1, np.ones(5) * 0.5)
        B = FuzzySet('B', u2, np.ones(5) * 0.5)
        with pytest.raises(ValueError, match="same universe"):
            intersection_min(A, B)
    
    def test_intersection_with_self(self):
        """A AND A should equal A (idempotent)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        result = intersection_min(A, A)
        np.testing.assert_array_almost_equal(result.mu, A.mu)
    
    def test_intersection_alias(self):
        """AND alias should work identically."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.3, 0.5, 0.7, 0.9, 1.0]))
        B = FuzzySet('B', u, np.array([0.4, 0.6, 0.5, 0.8, 0.9]))
        result1 = intersection_min(A, B)
        result2 = AND(A, B)
        np.testing.assert_array_almost_equal(result1.mu, result2.mu)


class TestUnionMax:
    """Tests for maximum-based fuzzy union (OR)."""
    
    def test_union_fuzzyset(self):
        """Union should return element-wise maximum."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.2, 0.6, 0.8, 0.4, 0.1]))
        B = FuzzySet('B', u, np.array([0.3, 0.5, 0.7, 0.6, 0.2]))
        C = union_max(A, B)
        expected = np.array([0.3, 0.6, 0.8, 0.6, 0.2])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_union_tuple(self):
        """Union should work with tuples."""
        u = np.linspace(0, 10, 5)
        mu_a = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        mu_b = np.array([0.2, 0.4, 0.3, 0.8, 0.6])
        result = union_max((u, mu_a), (u, mu_b))
        expected = np.array([0.2, 0.4, 0.5, 0.8, 0.9])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_union_with_self(self):
        """A OR A should equal A (idempotent)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        result = union_max(A, A)
        np.testing.assert_array_almost_equal(result.mu, A.mu)
    
    def test_union_alias(self):
        """OR alias should work identically."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
        B = FuzzySet('B', u, np.array([0.2, 0.2, 0.6, 0.4, 0.8]))
        result1 = union_max(A, B)
        result2 = OR(A, B)
        np.testing.assert_array_almost_equal(result1.mu, result2.mu)


class TestAlgebraicProduct:
    """Tests for algebraic product (multiplicative AND)."""
    
    def test_algebraic_product_basic(self):
        """Algebraic product should multiply membership values."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.5, 0.8, 1.0, 0.6, 0.3]))
        B = FuzzySet('B', u, np.array([0.4, 0.7, 0.9, 0.8, 0.5]))
        C = algebraic_product(A, B)
        expected = np.array([0.20, 0.56, 0.90, 0.48, 0.15])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_product_smaller_than_min(self):
        """Product should be ≤ minimum for values in [0,1]."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        product = algebraic_product(A, B)
        minimum = intersection_min(A, B)
        assert np.all(product.mu <= minimum.mu + 1e-10)
    
    def test_product_with_zero(self):
        """Product with zero should give zero."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.3, 0.5, 0.8, 0.9, 1.0]))
        B = FuzzySet('B', u, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
        C = algebraic_product(A, B)
        np.testing.assert_array_almost_equal(C.mu, np.zeros(5))


class TestAlgebraicSum:
    """Tests for algebraic sum (probabilistic OR)."""
    
    def test_algebraic_sum_basic(self):
        """Algebraic sum should compute a + b - a*b."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.3, 0.5, 0.7, 0.4, 0.2]))
        B = FuzzySet('B', u, np.array([0.4, 0.6, 0.5, 0.3, 0.1]))
        C = algebraic_sum(A, B)
        expected = np.array([0.58, 0.80, 0.85, 0.58, 0.28])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_sum_larger_than_max(self):
        """Algebraic sum should be ≥ maximum for values in [0,1]."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        alg_sum = algebraic_sum(A, B)
        maximum = union_max(A, B)
        assert np.all(alg_sum.mu >= maximum.mu - 1e-10)
    
    def test_sum_bounded_by_one(self):
        """Algebraic sum should never exceed 1."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.8, 0.9, 1.0, 0.7, 0.6]))
        B = FuzzySet('B', u, np.array([0.7, 0.8, 0.9, 0.8, 0.9]))
        C = algebraic_sum(A, B)
        assert np.all(C.mu <= 1.0)


class TestAlgebraicDifference:
    """Tests for algebraic difference with compensation."""
    
    def test_algebraic_difference_basic(self):
        """Algebraic difference should compute min(1, a - b + a*b)."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.8, 0.9, 0.7, 0.6, 0.5]))
        B = FuzzySet('B', u, np.array([0.3, 0.4, 0.5, 0.2, 0.1]))
        C = algebraic_difference(A, B)
        # Manually calculate: min(1, 0.8-0.3+0.24) = 0.74, etc.
        expected = np.minimum(1.0, np.array([0.8, 0.9, 0.7, 0.6, 0.5]) - 
                                     np.array([0.3, 0.4, 0.5, 0.2, 0.1]) +
                                     np.array([0.8, 0.9, 0.7, 0.6, 0.5]) * 
                                     np.array([0.3, 0.4, 0.5, 0.2, 0.1]))
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_difference_compensation(self):
        """Compensation term should soften the difference."""
        u = np.linspace(0, 10, 5)
        mu_a = np.array([0.8, 0.8, 0.8, 0.8, 0.8])
        mu_b = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        A = FuzzySet('A', u, mu_a)
        B = FuzzySet('B', u, mu_b)
        
        # Algebraic difference: 0.8 - 0.5 + 0.4 = 0.7
        alg_diff = algebraic_difference(A, B)
        np.testing.assert_array_almost_equal(alg_diff.mu, np.ones(5) * 0.7)
        
        # Compare to simple bounded difference: 0.8 - 0.5 = 0.3
        bounded_diff = bounded_difference(A, B)
        assert np.all(alg_diff.mu > bounded_diff.mu)


class TestBoundedSum:
    """Tests for bounded sum (Łukasiewicz t-conorm)."""
    
    def test_bounded_sum_basic(self):
        """Bounded sum should compute min(1, a + b)."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.3, 0.6, 0.8, 0.5, 0.2]))
        B = FuzzySet('B', u, np.array([0.4, 0.5, 0.7, 0.6, 0.3]))
        C = bounded_sum(A, B)
        expected = np.array([0.7, 1.0, 1.0, 1.0, 0.5])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_bounded_sum_saturation(self):
        """Bounded sum should saturate at 1.0."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.8, 0.9, 0.7, 0.6, 0.5]))
        B = FuzzySet('B', u, np.array([0.6, 0.7, 0.8, 0.9, 1.0]))
        C = bounded_sum(A, B)
        assert np.all(C.mu <= 1.0)
        assert np.all(C.mu == np.minimum(1.0, A.mu + B.mu))


class TestBoundedDifference:
    """Tests for bounded difference (Łukasiewicz t-norm dual)."""
    
    def test_bounded_difference_basic(self):
        """Bounded difference should compute max(0, a - b)."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.8, 0.7, 0.6, 0.5, 0.4]))
        B = FuzzySet('B', u, np.array([0.3, 0.5, 0.8, 0.2, 0.1]))
        C = bounded_difference(A, B)
        expected = np.array([0.5, 0.2, 0.0, 0.3, 0.3])
        np.testing.assert_array_almost_equal(C.mu, expected)
    
    def test_bounded_difference_clamping(self):
        """Bounded difference should clamp negative values to 0."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.2, 0.3, 0.1, 0.4, 0.5]))
        B = FuzzySet('B', u, np.array([0.5, 0.6, 0.7, 0.3, 0.2]))
        C = bounded_difference(A, B)
        assert np.all(C.mu >= 0.0)
        expected = np.array([0.0, 0.0, 0.0, 0.1, 0.3])
        np.testing.assert_array_almost_equal(C.mu, expected)


class TestScalarMultiply:
    """Tests for scalar multiplication with clipping."""
    
    def test_scalar_multiply_basic(self):
        """Scalar multiply should scale membership values."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.2, 0.4, 0.6, 0.8, 1.0]))
        B = scalar_multiply(A, 0.5)
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        np.testing.assert_array_almost_equal(B.mu, expected)
    
    def test_scalar_multiply_clipping_upper(self):
        """Should clip values exceeding 1.0."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.5, 0.7, 0.9, 1.0, 0.8]))
        B = scalar_multiply(A, 1.5)
        expected = np.array([0.75, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_almost_equal(B.mu, expected)
    
    def test_scalar_multiply_clipping_lower(self):
        """Should clip negative values to 0.0."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.1, 0.3, 0.5, 0.7, 0.9]))
        B = scalar_multiply(A, -0.5)
        assert np.all(B.mu >= 0.0)
        assert np.all(B.mu == 0.0)
    
    def test_scalar_multiply_tuple(self):
        """Should work with tuples."""
        u = np.linspace(0, 10, 5)
        mu = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        result = scalar_multiply((u, mu), 2.0)
        expected = np.array([0.4, 0.8, 1.0, 1.0, 1.0])
        np.testing.assert_array_almost_equal(result, expected)


class TestPower:
    """Tests for power operation (concentration/dilation)."""
    
    def test_power_concentration(self):
        """Power > 1 should concentrate (reduce membership)."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.0, 0.4, 0.7, 0.9, 1.0]))
        B = power(A, 2.0)
        expected = np.array([0.0, 0.16, 0.49, 0.81, 1.0])
        np.testing.assert_array_almost_equal(B.mu, expected)
    
    def test_power_dilation(self):
        """Power < 1 should dilate (increase membership)."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.0, 0.4, 0.7, 0.9, 1.0]))
        B = power(A, 0.5)
        expected = np.array([0.0, 0.632456, 0.836660, 0.948683, 1.0])
        np.testing.assert_array_almost_equal(B.mu, expected, decimal=5)
    
    def test_power_identity(self):
        """Power = 1 should return unchanged."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = power(A, 1.0)
        np.testing.assert_array_almost_equal(A.mu, B.mu)
    
    def test_power_invalid(self):
        """Should raise error for non-positive power."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.ones(5) * 0.5)
        with pytest.raises(ValueError, match="positive"):
            power(A, 0.0)
        with pytest.raises(ValueError, match="positive"):
            power(A, -1.0)
    
    def test_power_preserves_extremes(self):
        """Power should preserve 0 and 1 values."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.array([0.0, 0.3, 0.5, 0.7, 1.0]))
        B = power(A, 3.0)
        assert B.mu[0] == 0.0
        assert B.mu[4] == 1.0


class TestCartesianProduct:
    """Tests for fuzzy Cartesian product (2D relations)."""
    
    def test_cartesian_product_shape(self):
        """Output matrix should have correct shape."""
        u_a = np.linspace(0, 10, 5)
        u_b = np.linspace(0, 5, 4)
        A = FuzzySet('A', u_a, np.array([0.2, 0.5, 0.8, 0.6, 0.3]))
        B = FuzzySet('B', u_b, np.array([0.3, 0.7, 0.9, 0.5]))
        
        u_res_a, u_res_b, mu_matrix = cartesian_product(A, B)
        
        assert mu_matrix.shape == (5, 4)
        assert len(u_res_a) == 5
        assert len(u_res_b) == 4
    
    def test_cartesian_product_product_tnorm(self):
        """Default product t-norm should multiply memberships."""
        u_a = np.array([1.0, 2.0, 3.0])
        u_b = np.array([10.0, 20.0])
        A = FuzzySet('A', u_a, np.array([0.5, 0.8, 1.0]))
        B = FuzzySet('B', u_b, np.array([0.6, 0.9]))
        
        _, _, mu_matrix = cartesian_product(A, B, t_norm='product')
        
        # Check specific values
        assert mu_matrix[0, 0] == pytest.approx(0.5 * 0.6)  # 0.30
        assert mu_matrix[1, 1] == pytest.approx(0.8 * 0.9)  # 0.72
        assert mu_matrix[2, 0] == pytest.approx(1.0 * 0.6)  # 0.60
    
    def test_cartesian_product_minimum_tnorm(self):
        """Minimum t-norm should use min of memberships."""
        u_a = np.array([1.0, 2.0, 3.0])
        u_b = np.array([10.0, 20.0])
        A = FuzzySet('A', u_a, np.array([0.5, 0.8, 1.0]))
        B = FuzzySet('B', u_b, np.array([0.6, 0.9]))
        
        _, _, mu_matrix = cartesian_product(A, B, t_norm='minimum')
        
        # Check specific values
        assert mu_matrix[0, 0] == pytest.approx(min(0.5, 0.6))  # 0.5
        assert mu_matrix[1, 1] == pytest.approx(min(0.8, 0.9))  # 0.8
        assert mu_matrix[2, 0] == pytest.approx(min(1.0, 0.6))  # 0.6
    
    def test_cartesian_product_with_tuples(self):
        """Should work with tuple inputs."""
        u_a = np.array([0.0, 5.0, 10.0])
        u_b = np.array([0.0, 1.0])
        mu_a = np.array([0.3, 0.7, 1.0])
        mu_b = np.array([0.5, 0.8])
        
        _, _, mu_matrix = cartesian_product((u_a, mu_a), (u_b, mu_b))
        
        assert mu_matrix.shape == (3, 2)
    
    def test_cartesian_product_invalid_tnorm(self):
        """Should raise error for invalid t-norm."""
        u = np.linspace(0, 10, 5)
        A = FuzzySet('A', u, np.ones(5) * 0.5)
        B = FuzzySet('B', u, np.ones(5) * 0.5)
        
        with pytest.raises(ValueError, match="Unknown t-norm"):
            cartesian_product(A, B, t_norm='invalid')
    
    def test_cartesian_product_symmetry(self):
        """Product should be symmetric (commutative for product t-norm)."""
        u_a = np.array([1.0, 2.0])
        u_b = np.array([10.0, 20.0, 30.0])
        A = FuzzySet('A', u_a, np.array([0.6, 0.9]))
        B = FuzzySet('B', u_b, np.array([0.3, 0.7, 1.0]))
        
        _, _, ab_matrix = cartesian_product(A, B, t_norm='product')
        _, _, ba_matrix = cartesian_product(B, A, t_norm='product')
        
        # Transpose one matrix for comparison
        np.testing.assert_array_almost_equal(ab_matrix, ba_matrix.T)


class TestDeMorganLaws:
    """Tests verifying De Morgan's laws for fuzzy sets."""
    
    def test_demorgan_intersection(self):
        """NOT(A AND B) should equal NOT(A) OR NOT(B)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        
        # NOT(A AND B)
        left = complement(intersection_min(A, B))
        
        # NOT(A) OR NOT(B)
        right = union_max(complement(A), complement(B))
        
        np.testing.assert_array_almost_equal(left.mu, right.mu)
    
    def test_demorgan_union(self):
        """NOT(A OR B) should equal NOT(A) AND NOT(B)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        
        # NOT(A OR B)
        left = complement(union_max(A, B))
        
        # NOT(A) AND NOT(B)
        right = intersection_min(complement(A), complement(B))
        
        np.testing.assert_array_almost_equal(left.mu, right.mu)


class TestOperationProperties:
    """Tests for fundamental properties of fuzzy operations."""
    
    def test_commutativity_intersection(self):
        """A AND B should equal B AND A."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        
        ab = intersection_min(A, B)
        ba = intersection_min(B, A)
        np.testing.assert_array_almost_equal(ab.mu, ba.mu)
    
    def test_commutativity_union(self):
        """A OR B should equal B OR A."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=2, b=5, c=8)
        B = FuzzySet.from_membership_function('B', u, triangular, a=4, b=6, c=9)
        
        ab = union_max(A, B)
        ba = union_max(B, A)
        np.testing.assert_array_almost_equal(ab.mu, ba.mu)
    
    def test_associativity_intersection(self):
        """(A AND B) AND C should equal A AND (B AND C)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=1, b=4, c=7)
        B = FuzzySet.from_membership_function('B', u, triangular, a=3, b=5, c=8)
        C = FuzzySet.from_membership_function('C', u, triangular, a=5, b=7, c=10)
        
        left = intersection_min(intersection_min(A, B), C)
        right = intersection_min(A, intersection_min(B, C))
        np.testing.assert_array_almost_equal(left.mu, right.mu)
    
    def test_distributivity(self):
        """A AND (B OR C) should equal (A AND B) OR (A AND C)."""
        u = np.linspace(0, 10, 50)
        A = FuzzySet.from_membership_function('A', u, triangular, a=1, b=5, c=9)
        B = FuzzySet.from_membership_function('B', u, triangular, a=2, b=4, c=6)
        C = FuzzySet.from_membership_function('C', u, triangular, a=6, b=8, c=10)
        
        # A AND (B OR C)
        left = intersection_min(A, union_max(B, C))
        
        # (A AND B) OR (A AND C)
        right = union_max(intersection_min(A, B), intersection_min(A, C))
        
        np.testing.assert_array_almost_equal(left.mu, right.mu)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
