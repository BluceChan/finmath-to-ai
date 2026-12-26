"""KL-regularised bandit: a closed form, its conditions, and its limits.

Run from the book repository root:

    python labs/03_kl_bandit.py

This is the finite, single-state problem
    max_pi  sum_a pi(a) r(a) - beta * KL(pi || q).
The recovered score r_hat = beta * log(pi / q) is defined up to an additive
constant. It is an illustration of the identity, NOT a derivation of DPO for
sequences, a language model, or preference data.
"""

from __future__ import annotations

import numpy as np

REWARDS = np.array([0.2, 0.5, 0.9, 1.1, 1.5, 1.6], dtype=float)
REFERENCE = np.array([0.30, 0.25, 0.20, 0.15, 0.07, 0.03], dtype=float)


def logsumexp(logits: np.ndarray) -> float:
    m = float(np.max(logits))
    return m + float(np.log(np.exp(logits - m).sum()))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    weights = np.exp(shifted)
    return weights / weights.sum()


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q), with 0 log(0/q) interpreted as 0."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def regularised_optimum(r: np.ndarray, q: np.ndarray, beta: float):
    """Return pi*, objective value, and finite-optimum log-partition."""
    if beta <= 0:
        raise ValueError("beta must be strictly positive")
    if np.any(q <= 0) or r.size != q.size:
        raise ValueError("q must be positive and have the same shape as r")
    logits = np.log(q) + np.asarray(r, dtype=float) / beta
    log_z = logsumexp(logits)
    pi = np.exp(logits - log_z)
    value = float(pi @ r - beta * kl(pi, q))
    return pi, value, beta * log_z


def mirror_ascent(r: np.ndarray, q: np.ndarray, beta: float, steps: int = 20_000):
    """Gradient ascent in unconstrained logit coordinates, with tiny damping."""
    if beta <= 0:
        raise ValueError("beta must be strictly positive")
    log_q = np.log(q)
    z = np.zeros_like(r, dtype=float)
    # A small fixed step keeps the iteration stable for every beta used below.
    step = min(0.5, float(beta) / 2.0)
    for _ in range(steps):
        log_pi = log_q + z - logsumexp(log_q + z)
        pi = np.exp(log_pi)
        h = r - beta * (log_pi - log_q)
        z += step * pi * (h - float(pi @ h))
    pi = softmax(log_q + z)
    return pi


def main() -> None:
    print("1. Closed-form regularised optimum vs mirror ascent")
    print(" beta     max|numeric - closed|     objective      KL(pi* || q)")
    for beta in (0.2, 0.5, 1.0, 3.0, 10.0):
        pi_star, value, _ = regularised_optimum(REWARDS, REFERENCE, beta)
        pi_num = mirror_ascent(REWARDS, REFERENCE, beta, steps=60_000)
        gap = float(np.max(np.abs(pi_num - pi_star)))
        print(f"{beta:5.2f}     {gap:24.3e}     {value:10.6f}     {kl(pi_star, REFERENCE):10.6f}")

    beta = 0.5
    pi_star, _, beta_log_z = regularised_optimum(REWARDS, REFERENCE, beta)
    r_hat = beta * np.log(pi_star / REFERENCE)
    residual = np.max(np.abs(r_hat + beta_log_z - REWARDS))
    print("\n2. The implicit score is identified only up to a constant")
    print("a              " + "".join(f"{i:9d}" for i in range(REWARDS.size)))
    print("r              " + "".join(f"{v:9.3f}" for v in REWARDS))
    print("r_hat          " + "".join(f"{v:9.3f}" for v in r_hat))
    print(f"max |r_hat + beta log Z - r| = {residual:.3e}")
    print("\nBoundary check: as beta grows, pi* approaches the reference q.")
    print("beta -> 0 would put mass only on maximal-reward actions unless q has")
    print("zeros; optima need not be unique. We keep beta strictly positive here.")


if __name__ == "__main__":
    main()
