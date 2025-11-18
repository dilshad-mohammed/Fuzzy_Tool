"""
Unit tests for fuzzy_toolbox.composition module

Tests fuzzy relation operations:
- Cartesian product with different operators
- Relation composition (max-min and max-product)
- Vectorized composition
- Edge cases and error handling
"""

import pytest
import numpy as np
from fuzzy_toolbox.composition import (
    cartesian_product,
    compose_relations,
    compose_relations_vectorized,
    compose
)


class TestCartesianProduct:
    """Tests for fuzzy Cartesian product."""
    
    def test_basic_product(self):
        """Test basic Cartesian product with product operator."""
        mu_a = np.array([0.5, 0.8, 1.0])
        mu_b = np.array([0.6, 0.9])
        
        R = cartesian_product(mu_a, mu_b, operator='product')
        
        assert R.shape == (3, 2)
        assert R[0, 0] == pytest.approx(0.5 * 0.6)  # 0.30
        assert R[1, 1] == pytest.approx(0.8 * 0.9)  # 0.72
        assert R[2, 0] == pytest.approx(1.0 * 0.6)  # 0.60
    
    def test_basic_min(self):
        """Test basic Cartesian product with min operator."""
        mu_a = np.array([0.5, 0.8, 1.0])
        mu_b = np.array([0.6, 0.9])
        
        R = cartesian_product(mu_a, mu_b, operator='min')
        
        assert R.shape == (3, 2)
        assert R[0, 0] == pytest.approx(min(0.5, 0.6))  # 0.5
        assert R[1, 1] == pytest.approx(min(0.8, 0.9))  # 0.8
        assert R[2, 0] == pytest.approx(min(1.0, 0.6))  # 0.6
    
    def test_with_tuples(self):
        """Test Cartesian product with (universe, mu) tuples."""
        u_a = np.linspace(0, 10, 3)
        mu_a = np.array([0.3, 0.7, 1.0])
        u_b = np.linspace(0, 5, 2)
        mu_b = np.array([0.5, 0.8])
        
        R = cartesian_product((u_a, mu_a), (u_b, mu_b), operator='product')
        
        # Should return only the relation matrix
        assert R.shape == (3, 2)
        assert R[2, 1] == pytest.approx(1.0 * 0.8)
    
    def test_product_vs_min(self):
        """Product should be <= min for values in [0,1]."""
        mu_a = np.array([0.4, 0.7, 0.9])
        mu_b = np.array([0.5, 0.8, 0.6])
        
        R_prod = cartesian_product(mu_a, mu_b, operator='product')
        R_min = cartesian_product(mu_a, mu_b, operator='min')
        
        assert np.all(R_prod <= R_min + 1e-10)
    
    def test_single_element(self):
        """Test with single-element fuzzy sets."""
        mu_a = np.array([0.7])
        mu_b = np.array([0.9])
        
        R = cartesian_product(mu_a, mu_b, operator='product')
        
        assert R.shape == (1, 1)
        assert R[0, 0] == pytest.approx(0.63)
    
    def test_large_sets(self):
        """Test with larger fuzzy sets."""
        mu_a = np.linspace(0, 1, 10)
        mu_b = np.linspace(0, 1, 15)
        
        R = cartesian_product(mu_a, mu_b, operator='product')
        
        assert R.shape == (10, 15)
    
    def test_all_zeros(self):
        """Test with all-zero fuzzy sets."""
        mu_a = np.zeros(3)
        mu_b = np.zeros(4)
        
        R = cartesian_product(mu_a, mu_b, operator='product')
        
        assert R.shape == (3, 4)
        assert np.all(R == 0.0)
    
    def test_all_ones(self):
        """Test with all-one fuzzy sets."""
        mu_a = np.ones(3)
        mu_b = np.ones(4)
        
        R_prod = cartesian_product(mu_a, mu_b, operator='product')
        R_min = cartesian_product(mu_a, mu_b, operator='min')
        
        assert np.all(R_prod == 1.0)
        assert np.all(R_min == 1.0)
    
    def test_invalid_operator(self):
        """Test with invalid operator."""
        mu_a = np.array([0.5, 0.8])
        mu_b = np.array([0.6, 0.9])
        
        with pytest.raises(ValueError, match="Unknown operator"):
            cartesian_product(mu_a, mu_b, operator='invalid')
    
    def test_empty_input(self):
        """Test with empty arrays."""
        mu_a = np.array([])
        mu_b = np.array([0.5])
        
        with pytest.raises(ValueError, match="cannot be empty"):
            cartesian_product(mu_a, mu_b)
    
    def test_multidimensional_input(self):
        """Test with multidimensional arrays (should fail)."""
        mu_a = np.array([[0.5, 0.8], [0.3, 0.6]])
        mu_b = np.array([0.7])
        
        with pytest.raises(ValueError, match="1-dimensional"):
            cartesian_product(mu_a, mu_b)


class TestComposeRelations:
    """Tests for fuzzy relation composition."""
    
    def test_basic_max_min(self):
        """Test basic max-min composition."""
        R = np.array([[0.8, 0.3, 0.1],
                      [0.5, 0.9, 0.4],
                      [0.2, 0.6, 0.7]])
        S = np.array([[0.7, 0.4],
                      [0.6, 0.9],
                      [0.3, 0.5]])
        
        T = compose_relations(R, S, composition='max-min')
        
        assert T.shape == (3, 2)
        # T[0,0] = max(min(0.8,0.7), min(0.3,0.6), min(0.1,0.3))
        #        = max(0.7, 0.3, 0.1) = 0.7
        assert T[0, 0] == pytest.approx(0.7)
        # T[0,1] = max(min(0.8,0.4), min(0.3,0.9), min(0.1,0.5))
        #        = max(0.4, 0.3, 0.1) = 0.4
        assert T[0, 1] == pytest.approx(0.4)
    
    def test_basic_max_product(self):
        """Test basic max-product composition."""
        R = np.array([[0.8, 0.3, 0.1],
                      [0.5, 0.9, 0.4]])
        S = np.array([[0.7, 0.4],
                      [0.6, 0.9],
                      [0.3, 0.5]])
        
        T = compose_relations(R, S, composition='max-product')
        
        assert T.shape == (2, 2)
        # T[0,0] = max(0.8*0.7, 0.3*0.6, 0.1*0.3)
        #        = max(0.56, 0.18, 0.03) = 0.56
        assert T[0, 0] == pytest.approx(0.56)
    
    def test_single_element_relations(self):
        """Test composition with 1x1 relations."""
        R = np.array([[0.7]])
        S = np.array([[0.8]])
        
        T_min = compose_relations(R, S, composition='max-min')
        T_prod = compose_relations(R, S, composition='max-product')
        
        assert T_min.shape == (1, 1)
        assert T_min[0, 0] == pytest.approx(min(0.7, 0.8))
        assert T_prod[0, 0] == pytest.approx(0.7 * 0.8)
    
    def test_associativity(self):
        """Test that composition is associative: (R∘S)∘T = R∘(S∘T)."""
        R = np.random.rand(3, 4)
        S = np.random.rand(4, 5)
        T = np.random.rand(5, 2)
        
        # Left associativity: (R∘S)∘T
        RS = compose_relations(R, S, composition='max-min')
        left = compose_relations(RS, T, composition='max-min')
        
        # Right associativity: R∘(S∘T)
        ST = compose_relations(S, T, composition='max-min')
        right = compose_relations(R, ST, composition='max-min')
        
        np.testing.assert_array_almost_equal(left, right)
    
    def test_identity_relation(self):
        """Test composition with identity relation."""
        n = 4
        R = np.random.rand(3, n)
        I = np.eye(n)  # Identity relation
        
        # R ∘ I should equal R
        T = compose_relations(R, I, composition='max-min')
        
        # Due to discretization, might not be exactly equal
        # but should be very close for identity
        np.testing.assert_array_almost_equal(T, R, decimal=10)
    
    def test_max_product_smaller_than_max_min(self):
        """Max-product should generally be <= max-min."""
        R = np.random.rand(5, 6)
        S = np.random.rand(6, 4)
        
        T_min = compose_relations(R, S, composition='max-min')
        T_prod = compose_relations(R, S, composition='max-product')
        
        # Product should be <= min for values in [0,1]
        assert np.all(T_prod <= T_min + 1e-10)
    
    def test_incompatible_dimensions(self):
        """Test error handling for incompatible dimensions."""
        R = np.array([[0.5, 0.8]])  # 1x2
        S = np.array([[0.6], [0.9], [0.3]])  # 3x1
        
        with pytest.raises(ValueError, match="Incompatible dimensions"):
            compose_relations(R, S)
    
    def test_non_2d_input(self):
        """Test error handling for non-2D inputs."""
        R = np.array([0.5, 0.8, 0.3])  # 1D
        S = np.array([[0.6, 0.9]])
        
        with pytest.raises(ValueError, match="must be 2D"):
            compose_relations(R, S)
    
    def test_invalid_composition_type(self):
        """Test error handling for invalid composition type."""
        R = np.array([[0.5, 0.8]])
        S = np.array([[0.6], [0.9]])
        
        with pytest.raises(ValueError, match="Unknown composition"):
            compose_relations(R, S, composition='invalid')
    
    def test_all_zeros(self):
        """Test composition with all-zero relations."""
        R = np.zeros((3, 4))
        S = np.zeros((4, 2))
        
        T = compose_relations(R, S, composition='max-min')
        
        assert T.shape == (3, 2)
        assert np.all(T == 0.0)
    
    def test_all_ones(self):
        """Test composition with all-one relations."""
        R = np.ones((3, 4))
        S = np.ones((4, 2))
        
        T_min = compose_relations(R, S, composition='max-min')
        T_prod = compose_relations(R, S, composition='max-product')
        
        assert np.all(T_min == 1.0)
        assert np.all(T_prod == 1.0)


class TestComposeRelationsVectorized:
    """Tests for vectorized composition function."""
    
    def test_vectorized_matches_loop(self):
        """Vectorized version should match loop-based version."""
        R = np.random.rand(5, 7)
        S = np.random.rand(7, 4)
        
        T_loop = compose_relations(R, S, composition='max-min')
        T_vec = compose_relations_vectorized(R, S, composition='max-min')
        
        np.testing.assert_array_almost_equal(T_loop, T_vec)
    
    def test_vectorized_max_product(self):
        """Test vectorized max-product composition."""
        R = np.random.rand(4, 6)
        S = np.random.rand(6, 3)
        
        T_loop = compose_relations(R, S, composition='max-product')
        T_vec = compose_relations_vectorized(R, S, composition='max-product')
        
        np.testing.assert_array_almost_equal(T_loop, T_vec)
    
    def test_vectorized_large_relations(self):
        """Test vectorized composition with larger relations."""
        R = np.random.rand(50, 80)
        S = np.random.rand(80, 60)
        
        T = compose_relations_vectorized(R, S, composition='max-min')
        
        assert T.shape == (50, 60)
        assert np.all((T >= 0) & (T <= 1))
    
    def test_vectorized_error_handling(self):
        """Test error handling in vectorized version."""
        R = np.random.rand(3, 4)
        S = np.random.rand(5, 6)
        
        with pytest.raises(ValueError, match="Incompatible dimensions"):
            compose_relations_vectorized(R, S)
    
    def test_compose_alias(self):
        """Test that 'compose' is an alias for vectorized version."""
        R = np.random.rand(3, 4)
        S = np.random.rand(4, 2)
        
        T_vec = compose_relations_vectorized(R, S)
        T_alias = compose(R, S)
        
        np.testing.assert_array_equal(T_vec, T_alias)


class TestCompositionExamples:
    """Tests demonstrating practical composition examples."""
    
    def test_fuzzy_rule_chaining(self):
        """Test chaining fuzzy rules through composition."""
        # Rule 1: IF Temperature is High THEN Fan is On
        # Rows: [Cold, Warm, Hot]
        # Cols: [Fan_Off, Fan_Low, Fan_High]
        R_temp_fan = np.array([
            [0.9, 0.1, 0.0],  # Cold → mostly off
            [0.1, 0.7, 0.2],  # Warm → mostly low
            [0.0, 0.2, 0.8]   # Hot → mostly high
        ])
        
        # Rule 2: IF Fan is On THEN Noise is Present
        # Rows: [Fan_Off, Fan_Low, Fan_High]
        # Cols: [Quiet, Loud]
        R_fan_noise = np.array([
            [0.9, 0.1],  # Off → quiet
            [0.5, 0.5],  # Low → moderate
            [0.1, 0.9]   # High → loud
        ])
        
        # Compose: Temperature → Noise (through Fan)
        R_temp_noise = compose_relations(R_temp_fan, R_fan_noise, composition='max-min')
        
        assert R_temp_noise.shape == (3, 2)
        # Hot temperature should lead to loud noise
        assert R_temp_noise[2, 1] > R_temp_noise[2, 0]
        # Cold temperature should lead to quiet
        assert R_temp_noise[0, 0] > R_temp_noise[0, 1]
    
    def test_transitive_closure(self):
        """Test computing transitive closure of a relation."""
        # R: "directly connected to"
        R = np.array([
            [0.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.9, 0.0],
            [0.0, 0.0, 0.0, 0.7],
            [0.0, 0.0, 0.0, 0.0]
        ])
        
        # R² = R ∘ R: paths of length 2
        R2 = compose_relations(R, R, composition='max-min')
        
        # Should find indirect connection from 0→2 through 1
        assert R2[0, 2] == pytest.approx(min(0.8, 0.9))  # 0.8
        
        # Should find indirect connection from 1→3 through 2
        assert R2[1, 3] == pytest.approx(min(0.9, 0.7))  # 0.7
    
    def test_similarity_composition(self):
        """Test composition of similarity relations."""
        # R: similarity between items {A, B, C}
        R = np.array([
            [1.0, 0.7, 0.3],
            [0.7, 1.0, 0.5],
            [0.3, 0.5, 1.0]
        ])
        
        # Compose with itself to find indirect similarities
        S = compose_relations(R, R, composition='max-min')
        
        # Should maintain reflexivity
        assert np.all(np.diag(S) == 1.0)
        # Should maintain symmetry (approximately)
        np.testing.assert_array_almost_equal(S, S.T)


class TestCartesianAndComposition:
    """Tests combining Cartesian product and composition."""
    
    def test_cartesian_then_compose(self):
        """Test creating relation via Cartesian product then composing."""
        # Create two fuzzy sets
        mu_temp = np.array([0.8, 0.5, 0.2])  # [Cold, Warm, Hot]
        mu_fan = np.array([0.9, 0.6, 0.3])   # [Off, Low, High]
        
        # Create relation: Temperature × Fan
        R = cartesian_product(mu_temp, mu_fan, operator='min')
        
        # Create another relation: Fan × Noise
        mu_noise = np.array([0.7, 0.9])  # [Quiet, Loud]
        S = cartesian_product(mu_fan, mu_noise, operator='min')
        
        # Compose: Temperature → Noise
        T = compose_relations(R, S, composition='max-min')
        
        assert T.shape == (3, 2)
    
    def test_multiple_compositions(self):
        """Test chaining multiple compositions."""
        # Create relations: A→B, B→C, C→D
        R_AB = np.random.rand(3, 4)
        R_BC = np.random.rand(4, 5)
        R_CD = np.random.rand(5, 2)
        
        # Compose step by step: A→D
        R_ABC = compose(R_AB, R_BC)
        R_ABCD = compose(R_ABC, R_CD)
        
        assert R_ABCD.shape == (3, 2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
