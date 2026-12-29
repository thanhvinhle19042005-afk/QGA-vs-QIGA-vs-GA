"""0-1 Knapsack benchmark with strongly-correlated generator, exact DP, and unified greedy repair."""

from __future__ import annotations

import numpy as np

from .base import BaseProblem


class KnapsackProblem(BaseProblem):
    """Deterministic strongly-correlated 0-1 Knapsack problem.

    Internal optimization is formulated as minimization of `-total_value`,
    so `known_optimum = -exact_max_value` and `optimality_error(fitness) >= 0`.
    Every evaluated candidate is deterministically passed through the unified
    greedy repair operator (`repair`), guaranteeing 100% feasible solutions
    across all algorithms.
    """

    def __init__(
        self,
        dim: int,
        instance_seed: int = 42,
        max_nfe: int | None = None,
        target_gap_ratio: float | None = None,
        name: str | None = None,
        weights: np.ndarray | None = None,
        values: np.ndarray | None = None,
        capacity: int | None = None,
    ) -> None:
        self.instance_seed = int(instance_seed)
        if weights is not None and values is not None:
            self.weights = np.asarray(weights, dtype=np.int64)
            self.values = np.asarray(values, dtype=np.int64)
            if self.weights.shape != (dim,) or self.values.shape != (dim,):
                raise ValueError("weights and values must match shape (dim,).")
            self.capacity = (
                int(capacity)
                if capacity is not None
                else int(np.floor(0.5 * int(np.sum(self.weights))))
            )
        else:
            rng = np.random.default_rng(self.instance_seed)
            # Strongly-correlated Martello-Toth instance: w_j in [10, 100], v_j = w_j + 10
            self.weights = rng.integers(10, 101, size=dim, dtype=np.int64)
            self.values = self.weights + 10
            self.capacity = int(np.floor(0.5 * int(np.sum(self.weights))))

        self.ratios = self.values.astype(np.float64) / self.weights.astype(np.float64)
        self._asc_ratio_order = np.argsort(self.ratios, kind="mergesort")
        self._desc_ratio_order = self._asc_ratio_order[::-1].copy()

        exact_value = self.solve_exact_dp()
        known_opt = -float(exact_value)
        target_fitness: float | None = None
        if target_gap_ratio is not None:
            # Reach within (1 - target_gap_ratio) of optimal raw value
            target_fitness = -float(exact_value) * (1.0 - float(target_gap_ratio))

        super().__init__(
            name=name or f"knapsack_{dim}",
            dim=dim,
            encoding_type="binary",
            max_nfe=max_nfe,
            known_optimum=known_opt,
            known_raw_optimum=float(exact_value),
            target_fitness=target_fitness,
            metadata={
                "instance_seed": self.instance_seed,
                "capacity": int(self.capacity),
                "total_weight": int(np.sum(self.weights)),
                "exact_max_value": float(exact_value),
            },
        )

    def solve_exact_dp(self) -> int:
        """Compute exact 0-1 Knapsack optimum via O(n * C) vectorized dynamic programming."""
        cap = int(self.capacity)
        dp = np.zeros(cap + 1, dtype=np.int64)
        for w, v in zip(self.weights, self.values):
            wi = int(w)
            vi = int(v)
            if wi <= cap:
                dp[wi:] = np.maximum(dp[wi:], dp[: cap + 1 - wi] + vi)
        return int(dp[cap])

    def repair(self, x: np.ndarray) -> np.ndarray:
        """Unified greedy-drop repair operator: drop lowest v/w until sum(w_j * x_j) <= capacity."""
        repaired = (np.asarray(x) > 0.5).astype(np.int8)
        total_w = int(np.dot(repaired, self.weights))

        if total_w > self.capacity:
            for idx in self._asc_ratio_order:
                if repaired[idx] == 1:
                    repaired[idx] = 0
                    total_w -= int(self.weights[idx])
                    if total_w <= self.capacity:
                        break

        return repaired

    def repair_batch(self, X: np.ndarray) -> np.ndarray:
        """Apply unified greedy repair to each row of a binary/float batch."""
        out = np.empty((X.shape[0], self.dim), dtype=np.int8)
        for i in range(X.shape[0]):
            out[i] = self.repair(X[i])
        return out

    def decode_unit(self, u: np.ndarray) -> np.ndarray:
        """Convert unit values or bitstrings into binary {0, 1} vectors."""
        arr = np.asarray(u, dtype=np.float64)
        return (arr >= 0.5).astype(np.int8)

    def to_raw_objective(self, fitness: float) -> float:
        """Convert internal minimization loss back to positive Knapsack total value."""
        return -float(fitness)

    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        repaired = self.repair(candidate)
        total_value = float(np.dot(repaired, self.values))
        return -total_value, repaired.astype(np.float64)

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        repaired = self.repair_batch(candidates)
        total_values = repaired.astype(np.float64) @ self.values.astype(np.float64)
        return -total_values, repaired.astype(np.float64)

    def is_feasible(self, candidate: np.ndarray) -> bool:
        arr = np.asarray(candidate)
        if arr.shape != (self.dim,):
            return False
        if not np.all((arr == 0) | (arr == 1)):
            return False
        return int(np.dot(arr.astype(np.int64), self.weights)) <= self.capacity
