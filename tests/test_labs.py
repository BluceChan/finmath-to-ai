"""Numerical invariants for the three teaching labs."""

from __future__ import annotations

import importlib
import unittest

import numpy as np

mixing = importlib.import_module("labs.01_markov_mixing")
bellman = importlib.import_module("labs.02_bellman_operators")
kl_bandit = importlib.import_module("labs.03_kl_bandit")


class TestErgodicityLab(unittest.TestCase):
    def test_stationary_weights_of_running_chain(self):
        pi = mixing.stationary_row(mixing.P_RUNNING)
        np.testing.assert_allclose(pi, np.array([4 / 7, 3 / 7]), atol=1e-12)
        np.testing.assert_allclose(pi @ mixing.P_RUNNING, pi, atol=1e-12)

    def test_distribution_converges_for_primitive_chain(self):
        pi = mixing.stationary_row(mixing.P_RUNNING)
        initial = np.array([1.0, 0.0])
        for k in (8, 16):
            error = np.abs(mixing.state_distribution(mixing.P_RUNNING, initial, k) - pi).sum()
            self.assertLess(error, 1e-3)

    def test_periodic_chain_does_not_forget(self):
        initial = np.array([1.0, 0.0])
        a = mixing.state_distribution(mixing.P_PERIODIC, initial, 100)
        b = mixing.state_distribution(mixing.P_PERIODIC, initial, 101)
        np.testing.assert_allclose(a, [1.0, 0.0])
        np.testing.assert_allclose(b, [0.0, 1.0])
        visits = mixing.empirical_visits([i % 2 for i in range(2000)], 2)
        np.testing.assert_allclose(visits, [0.5, 0.5])


class TestBellmanLab(unittest.TestCase):
    def test_fixed_point_has_zero_bellman_residual(self):
        V_star, iterations, gaps = bellman.value_iteration()
        self.assertLess(iterations, 500)
        self.assertTrue(all(g >= 0 for g in gaps))
        residual = np.max(np.abs(bellman.bellman_operator(V_star) - V_star))
        self.assertLess(residual, 1e-10)

    def test_backup_is_a_gamma_contraction(self):
        a = np.array([0.0, 1.0])
        b = np.array([0.5, -0.3])
        lhs = np.max(np.abs(bellman.bellman_operator(a) - bellman.bellman_operator(b)))
        rhs = bellman.GAMMA * np.max(np.abs(a - b))
        self.assertLessEqual(lhs, rhs + 1e-15)

    def test_finite_horizon_values_and_iterates_share_recursion(self):
        V_star, _, _ = bellman.value_iteration()
        self.assertEqual(bellman.finite_horizon_values(0).tolist(), [0.0, 0.0])
        self.assertTrue(np.allclose(bellman.finite_horizon_values(25), bellman.bellman_operator(bellman.finite_horizon_values(24))))
        self.assertLess(np.max(np.abs(bellman.finite_horizon_values(25) - V_star)), 0.2)
        with self.assertRaises(ValueError):
            bellman.finite_horizon_values(-1)


class TestKLBanditLab(unittest.TestCase):
    def test_closed_form_satisfies_optimality_identity(self):
        r, q = kl_bandit.REWARDS, kl_bandit.REFERENCE
        for beta in (0.2, 0.5, 1.0, 3.0):
            pi, value, log_z = kl_bandit.regularised_optimum(r, q, beta)
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=12)
            self.assertTrue(np.all(pi > 0))
            residual = beta * np.log(pi / q) - r + log_z
            self.assertLess(float(np.max(np.abs(residual))), 1e-12)
            self.assertAlmostEqual(value, float(pi @ r - beta * kl_bandit.kl(pi, q)), places=12)

    def test_mirror_ascent_approaches_closed_form(self):
        r, q, beta = kl_bandit.REWARDS, kl_bandit.REFERENCE, 0.5
        pi_star, _, _ = kl_bandit.regularised_optimum(r, q, beta)
        pi_num = kl_bandit.mirror_ascent(r, q, beta, steps=60_000)
        self.assertLess(float(np.max(np.abs(pi_num - pi_star))), 1e-10)

    def test_implicit_scores_differ_from_rewards_only_by_a_constant(self):
        r, q, beta = kl_bandit.REWARDS, kl_bandit.REFERENCE, 0.5
        pi, _, log_z = kl_bandit.regularised_optimum(r, q, beta)
        recovered = beta * np.log(pi / q) + log_z
        np.testing.assert_allclose(recovered, r, atol=1e-12)

    def test_invalid_parameters_are_rejected(self):
        r, q = kl_bandit.REWARDS, kl_bandit.REFERENCE
        for beta in (0.0, -1.0):
            with self.assertRaises(ValueError):
                kl_bandit.regularised_optimum(r, q, beta)
        bad_q = q.copy()
        bad_q[0] = 0.0
        with self.assertRaises(ValueError):
            kl_bandit.regularised_optimum(r, bad_q, 1.0)
        with self.assertRaises(ValueError):
            kl_bandit.regularised_optimum(r[:2], q, 1.0)


if __name__ == "__main__":
    unittest.main()
