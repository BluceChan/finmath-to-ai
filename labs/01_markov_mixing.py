"""Ergodicity lab: distribution convergence is not the ergodic theorem.

Run from the book repository root:

    python labs/01_markov_mixing.py

Convention: P[i, j] = Pr(X[t+1] = j | X[t] = i). The running example is the
transpose of the column-stochastic matrix in the author's note on ergodicity;
the chain and the stationary weights are the same.
"""

from __future__ import annotations

import numpy as np

P_RUNNING = np.array([[0.7, 0.3], [0.4, 0.6]], dtype=float)
P_PERIODIC = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)


def stationary_row(P: np.ndarray) -> np.ndarray:
    """Solve pi P = pi, sum(pi) = 1 by replacing one equation."""
    n = P.shape[0]
    A = P.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    if np.any(pi < -1e-12) or not np.allclose(pi @ P, pi, atol=1e-12):
        raise ValueError("the numerical solution is not a stationary distribution")
    return np.maximum(pi, 0.0)


def state_distribution(P: np.ndarray, initial: np.ndarray, steps: int) -> np.ndarray:
    """Return initial @ P**steps for an initial row distribution."""
    return np.asarray(initial, dtype=float) @ np.linalg.matrix_power(P, steps)


def empirical_visits(states: list[int], n_states: int) -> np.ndarray:
    """Time-average occupation measure of a single realised path."""
    counts = np.bincount(states, minlength=n_states)
    return counts / len(states)


def main() -> None:
    print("1. Primitive chain: distribution forgets the initial state")
    pi = stationary_row(P_RUNNING)
    eig = np.linalg.eigvals(P_RUNNING)
    modulus = np.sort(np.abs(eig))[::-1]
    lam2 = float(modulus[1])
    gap = 1.0 - lam2
    initial = np.array([1.0, 0.0])
    print(f"pi = {np.round(pi, 6)}; eigenvalues = {np.round(eig, 6)}")
    print(f"|lambda_2| = {lam2:.1f}; 1 - |lambda_2| = {gap:.1f}")
    for k in (0, 1, 2, 4, 8, 12):
        dist = state_distribution(P_RUNNING, initial, k)
        err = float(np.abs(dist - pi).sum())
        print(f"k={k:2d}  P(X_k=0)={dist[0]:.6f}  L1 error={err:.6e}")
    print("For this chain the L1 error is exactly (6/7) * 0.3**k.")

    print("\n2. Periodic chain: distribution oscillates, time average converges")
    print(f"P_PERIODIC @ P_PERIODIC =\n{P_PERIODIC @ P_PERIODIC}")
    for k in (0, 1, 2, 9, 10):
        dist = state_distribution(P_PERIODIC, initial, k)
        print(f"k={k:2d}  distribution={dist}")
    states = [k % 2 for k in range(2000)]
    print(f"empirical visits on x_0=0,x_1=1,... after 2000 terms = {empirical_visits(states, 2)}")
    print("The distribution does not converge here; its Cesaro average does.")

    print("\n3. Sampling check for the aperiodic chain (fixed seed)")
    P5 = np.linalg.matrix_power(P_RUNNING, 5)
    rng = np.random.default_rng(20261226)
    state = 0
    states = []
    for _ in range(100_000):
        state = int(rng.choice(2, p=P5[state]))
        states.append(state)
    print(f"empirical visits over 100000 samples = {np.round(empirical_visits(states, 2), 4)}")
    print(f"stationary weights                   = {np.round(pi, 4)}")


if __name__ == "__main__":
    main()
