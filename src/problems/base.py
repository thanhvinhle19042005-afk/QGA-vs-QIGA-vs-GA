"""Base problem abstraction with strict NFE accounting and optimal tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np


class NFEBudgetExceededError(RuntimeError):
    """Raised when an optimizer attempts to exceed the strict max_nfe budget."""


EncodingType = Literal["continuous", "binary", "random_key"]


class BaseProblem(ABC):
    """Abstract base class for all benchmark optimization problems.

    All problems are formulated internally as **minimization** problems.
    For maximization tasks (e.g., 0-1 Knapsack), `evaluate` returns the negated
    objective value so lower is always better, while `to_raw_objective` exposes
    the natural maximization score.
    """

    def __init__(
        self,
        name: str,
        dim: int,
        encoding_type: EncodingType,
        max_nfe: int | None = None,
        known_optimum: float | None = None,
        known_raw_optimum: float | None = None,
        target_fitness: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"Problem dimension must be positive, got {dim}.")
        if max_nfe is not None and max_nfe <= 0:
            raise ValueError(f"max_nfe must be positive when set, got {max_nfe}.")

        self.name: str = name
        self.dim: int = int(dim)
        self.encoding_type: EncodingType = encoding_type
        self.max_nfe: int | None = int(max_nfe) if max_nfe is not None else None
        self.known_optimum: float | None = known_optimum
        self.known_raw_optimum: float | None = (
            known_raw_optimum if known_raw_optimum is not None else known_optimum
        )
        self.target_fitness: float | None = target_fitness
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

        self.nfe: int = 0
        self.best_fitness: float = float("inf")
        self.best_solution: np.ndarray | None = None

    def reset(self, max_nfe: int | None = None) -> None:
        """Reset NFE counter and optimal tracking state."""
        if max_nfe is not None:
            if max_nfe <= 0:
                raise ValueError(f"max_nfe must be positive, got {max_nfe}.")
            self.max_nfe = int(max_nfe)
        self.nfe = 0
        self.best_fitness = float("inf")
        self.best_solution = None

    @property
    def remaining_nfe(self) -> int | None:
        """Return remaining NFE budget, or None if unbounded."""
        if self.max_nfe is None:
            return None
        return max(0, self.max_nfe - self.nfe)

    def _check_and_increment_nfe(self, count: int) -> None:
        if count <= 0:
            return
        if self.max_nfe is not None and (self.nfe + count) > self.max_nfe:
            raise NFEBudgetExceededError(
                f"Problem '{self.name}' NFE budget exceeded: "
                f"requested {self.nfe} + {count} > max_nfe={self.max_nfe}."
            )
        self.nfe += count

    def _update_best(self, fitness: float, solution: np.ndarray) -> None:
        if fitness < self.best_fitness:
            self.best_fitness = float(fitness)
            self.best_solution = np.array(solution, copy=True)

    def evaluate(self, candidate: np.ndarray) -> float:
        """Evaluate a single candidate solution and increment NFE by 1."""
        arr = np.asarray(candidate, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(
                f"Expected candidate shape ({self.dim},), got {arr.shape}."
            )
        self._check_and_increment_nfe(1)
        fitness, canonical = self._evaluate_single(arr)
        fitness_f = float(fitness)
        self._update_best(fitness_f, canonical)
        return fitness_f

    def evaluate_batch(self, candidates: np.ndarray) -> np.ndarray:
        """Evaluate a batch of B candidates and increment NFE by B."""
        arr = np.asarray(candidates, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(
                f"Expected batch shape (B, {self.dim}), got {arr.shape}."
            )
        batch_size = int(arr.shape[0])
        if batch_size == 0:
            return np.empty((0,), dtype=np.float64)
        self._check_and_increment_nfe(batch_size)
        fitnesses, canonicals = self._evaluate_batch(arr)
        fitnesses = np.asarray(fitnesses, dtype=np.float64)
        best_idx = int(np.argmin(fitnesses))
        self._update_best(float(fitnesses[best_idx]), canonicals[best_idx])
        return fitnesses

    def decode_unit(self, u: np.ndarray) -> np.ndarray:
        """Map unit-interval representation u in [0, 1]^dim (or (B, dim)) to native domain."""
        arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        return arr

    def evaluate_unit(self, u: np.ndarray) -> float:
        """Decode a unit-interval vector and evaluate it (1 NFE)."""
        return self.evaluate(self.decode_unit(u))

    def evaluate_unit_batch(self, U: np.ndarray) -> np.ndarray:
        """Decode a batch of unit-interval vectors and evaluate them (B NFE)."""
        return self.evaluate_batch(self.decode_unit(U))

    def optimality_error(self, fitness: float) -> float:
        """Non-negative error relative to known_optimum when available."""
        if self.known_optimum is not None:
            return max(0.0, float(fitness) - float(self.known_optimum))
        return float(fitness)

    def to_raw_objective(self, fitness: float) -> float:
        """Convert internal minimization fitness to natural problem objective."""
        return float(fitness)

    def reached_target(self, fitness: float) -> bool:
        """Return True if fitness meets or beats the target threshold."""
        if self.target_fitness is None:
            return False
        return float(fitness) <= float(self.target_fitness)

    @abstractmethod
    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute (minimization_fitness, canonical_feasible_solution) for one candidate."""

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized batch evaluation; subclasses may override for performance."""
        fitnesses = np.empty(candidates.shape[0], dtype=np.float64)
        canonicals = np.empty_like(candidates)
        for idx in range(candidates.shape[0]):
            fit, canon = self._evaluate_single(candidates[idx])
            fitnesses[idx] = fit
            canonicals[idx] = canon
        return fitnesses, canonicals

    @abstractmethod
    def is_feasible(self, candidate: np.ndarray) -> bool:
        """Verify whether candidate satisfies all domain and problem constraints."""
