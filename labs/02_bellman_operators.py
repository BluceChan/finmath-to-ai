"""Two related but different objects: a finite-horizon value and a fixed point.

Run from the book repository root:

    python labs/02_bellman_operators.py

States are market regimes, actions are 0=cash, 1=hold, 2=leveraged. The
transition law depends on the action. Rewards are deterministic toy inputs,
not calibrated returns.
"""

from __future__ import annotations

import numpy as np

GAMMA = 0.9
R = np.array([[0.00, 0.05, 0.09], [0.02, 0.12, 0.20]], dtype=float)
P = np.array(
    [
        [[0.70, 0.30], [0.55, 0.45], [0.40, 0.60]],
        [[0.60, 0.40], [0.40, 0.60], [0.25, 0.75]],
    ],
    dtype=float,
)
ACTIONS = ("cash", "hold", "leveraged")


def q_values(V: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Q[s, a] = R[s, a] + gamma * sum_s' P[s, a, s'] V[s']."""
    return R + gamma * (P @ np.asarray(V, dtype=float))


def bellman_operator(V: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """One Bellman backup: T(V)(s) = max_a Q(s, a)."""
    return q_values(V, gamma).max(axis=1)


def value_iteration(tol: float = 1e-13, max_iter: int = 10_000):
    """Approximate the discounted infinite-horizon fixed point V = T(V)."""
    V = np.zeros(R.shape[0])
    gaps = []
    for k in range(1, max_iter + 1):
        V_new = bellman_operator(V)
        gaps.append(float(np.max(np.abs(V_new - V))))
        V = V_new
        if gaps[-1] < tol:
            break
    else:
        raise RuntimeError("value iteration did not converge")
    return V, k, gaps


def finite_horizon_values(horizon: int) -> np.ndarray:
    """Exact h-step value when h decisions remain and V_0 = 0."""
    if horizon < 0:
        raise ValueError("horizon must be nonnegative")
    V = np.zeros(R.shape[0])
    for _ in range(horizon):
        V = bellman_operator(V)
    return V


def main() -> None:
    V_star, iterations, gaps = value_iteration()
    Q_star = q_values(V_star)
    policy = np.argmax(Q_star, axis=1)
    residual = float(np.max(np.abs(bellman_operator(V_star) - V_star)))

    print("Discounted infinite-horizon fixed point")
    print(f"V* = {np.round(V_star, 6)}; Bellman residual = {residual:.2e}")
    print(f"Q* =\n{np.round(Q_star, 6)}")
    print("greedy policy = " + ", ".join(f"state {s}: {ACTIONS[policy[s]]}" for s in range(2)))
    print(f"value iteration used {iterations} backups")
    print("||T V_a - T V_b||_inf <= gamma * ||V_a - V_b||_inf (gamma = %.2f)" % GAMMA)

    print("\nExact finite-horizon values from V_0 = 0 (same backup, different meaning)")
    print(" h     V_h(state 0)     V_h(state 1)     ||V_h - V*||_inf")
    for h in (0, 1, 2, 5, 10, 25):
        Vh = finite_horizon_values(h)
        print(f"{h:2d}     {Vh[0]:12.6f}     {Vh[1]:12.6f}     {np.max(np.abs(Vh - V_star)):.6e}")

    print("\nA single backup is NOT a full policy-evaluation step for a new policy.")
    print("Here it is a Bellman optimality backup; finite-horizon recursion and")
    print("infinite-horizon iteration happen to share T, but answer different questions.")


if __name__ == "__main__":
    main()
