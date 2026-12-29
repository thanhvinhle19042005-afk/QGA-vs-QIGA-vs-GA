"""Base optimizer abstraction, shared quantum observation, and OptimizationResult dataclass."""

from __future__ import annotations

import time
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import psutil

from src.problems.base import BaseProblem
from src.problems.tsp import TSPProblem


@dataclass
class OptimizationResult:
    """Standardized output container returned by every benchmark optimizer."""

    algorithm: str
    problem_name: str
    dim: int
    seed: int
    best_solution: np.ndarray
    best_fitness: float
    best_raw_objective: float
    optimality_error: float
    convergence_history: list[float]
    nfe_history: list[int]
    diversity_history: list[float]
    wall_time_sec: float
    peak_memory_mb: float
    nfe_to_target: int | None
    total_nfe: int
    is_feasible: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_observation_sigma(
    gen: int,
    max_generations: int,
    sigma_start: float = 0.08,
    sigma_end: float = 0.002,
) -> float:
    """Exponentially decay continuous observation noise sigma_t from sigma_start to sigma_end."""
    if max_generations <= 1:
        return float(sigma_start)
    progress = float(np.clip(gen / float(max_generations - 1), 0.0, 1.0))
    ratio = max(float(sigma_end), 1e-12) / max(float(sigma_start), 1e-12)
    return float(sigma_start * (ratio**progress))


def observe_qubits(
    theta: np.ndarray,
    encoding_type: str,
    rng: np.random.Generator,
    obs_sigma: float = 0.02,
) -> np.ndarray:
    """Unified quantum measurement/observation operator shared by StandardQIGA and APIQIGA.

    - Binary mode: Bernoulli(sin^2(theta)) projective measurement.
    - Continuous / Random-Key mode: continuous noisy observation
      p = clip(sin^2(theta) + N(0, obs_sigma^2), 0, 1), eliminating discrete
      shot-binning quantization floors while preserving exploration variance.
    """
    probs = np.clip(np.sin(theta) ** 2, 0.0, 1.0)
    if encoding_type == "binary":
        return (rng.random(probs.shape) < probs).astype(np.float64)
    if obs_sigma <= 0.0:
        return probs
    return np.clip(probs + rng.normal(0.0, float(obs_sigma), size=probs.shape), 0.0, 1.0)


def compute_population_diversity(population: np.ndarray) -> float:
    """Normalized population diversity (mean per-dimension std in unit/binary [0, 1]^L space)."""
    arr = np.asarray(population, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 1:
        return 0.0
    return float(np.mean(np.std(arr, axis=0)))


def compute_quantum_entropy(theta: np.ndarray, eps: float = 1e-12) -> float:
    """Normalized binary Shannon entropy H(p_bar) in [0, 1] of mean marginal qubit probabilities."""
    probs = np.clip(np.sin(theta) ** 2, 0.0, 1.0)
    p_bar = np.mean(probs, axis=0)
    h = -(p_bar * np.log2(p_bar + eps) + (1.0 - p_bar) * np.log2(1.0 - p_bar + eps))
    return float(np.clip(np.mean(h), 0.0, 1.0))


def compute_universe_diversity(
    theta_u: np.ndarray,
    encoding_type: str,
    eps: float = 1e-12,
) -> float:
    """Compute normalized universe diversity H_u in [0, 1] for API-QIGA adaptive control.

    - Binary mode: normalized binary Shannon entropy H(p_bar).
    - Continuous / Random-Key mode: normalized phase-dispersion diversity
      mean(std(theta_u, axis=0)) / ((pi / 2) / sqrt(12)).
    """
    if encoding_type == "binary":
        return compute_quantum_entropy(theta_u, eps=eps)
    arr = np.asarray(theta_u, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 1:
        return 0.0
    uniform_std = (0.5 * np.pi) / np.sqrt(12.0)
    return float(np.clip(np.mean(np.std(arr, axis=0)) / uniform_std, 0.0, 1.0))


class BaseOptimizer(ABC):
    """Abstract base class enforcing Equal-NFE budgeting, seeding, and profiling."""

    def __init__(
        self,
        pop_size: int,
        max_generations: int,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        if pop_size <= 0 or max_generations <= 0:
            raise ValueError("pop_size and max_generations must be positive integers.")
        self.pop_size: int = int(pop_size)
        self.max_generations: int = int(max_generations)
        self.max_nfe: int = self.pop_size * self.max_generations
        self.seed: int = int(seed)
        self.name: str = name or self.__class__.__name__
        self.rng: np.random.Generator = np.random.default_rng(self.seed)
        self._rss_peak_mb: float = 0.0
        self._proc: psutil.Process | None = None

    def _check_nfe_to_target(
        self,
        problem: BaseProblem,
        batch_fitnesses: np.ndarray,
        nfe_before: int,
        current_nfe_to_target: int | None,
    ) -> int | None:
        """Compute exact 1-indexed NFE at which problem.target_fitness was first reached."""
        if current_nfe_to_target is not None or problem.target_fitness is None:
            return current_nfe_to_target
        hits = np.flatnonzero(batch_fitnesses <= problem.target_fitness)
        if hits.size > 0:
            return int(nfe_before + int(hits[0]) + 1)
        return None

    def _maybe_apply_tsp_2opt(
        self,
        problem: BaseProblem,
        best_unit: np.ndarray,
        best_fitness: float,
    ) -> tuple[np.ndarray, float]:
        """Apply optional uniform 2-opt refinement on TSP when configured."""
        if isinstance(problem, TSPProblem) and problem.use_2opt_budget > 0:
            new_keys, new_len = problem.apply_2opt(best_unit, max_passes=problem.use_2opt_budget)
            if new_len < best_fitness:
                problem._update_best(new_len, new_keys)
                return new_keys, float(new_len)
        return best_unit, float(best_fitness)

    def run(self, problem: BaseProblem) -> OptimizationResult:
        """Execute optimization with strict NFE budgeting, time & memory profiling."""
        self.rng = np.random.default_rng(self.seed)
        problem.reset(max_nfe=self.max_nfe)

        proc = psutil.Process()
        rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        self._rss_peak_mb = rss_before_mb
        self._proc = proc

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()

        t_start = time.perf_counter()
        try:
            conv_hist, nfe_hist, div_hist, nfe_to_target, extra_meta = self._optimize(problem)
        finally:
            wall_time = time.perf_counter() - t_start
            _, py_peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            self._rss_peak_mb = max(self._rss_peak_mb, rss_after_mb)

        py_peak_mb = py_peak_bytes / (1024.0 * 1024.0)
        rss_delta_mb = max(0.0, self._rss_peak_mb - rss_before_mb)
        peak_memory_mb = max(py_peak_mb, rss_delta_mb)

        best_sol = (
            np.array(problem.best_solution, copy=True)
            if problem.best_solution is not None
            else np.zeros(problem.dim, dtype=np.float64)
        )
        best_fit = float(problem.best_fitness)
        meta = dict(extra_meta)
        meta["tracemalloc_peak_mb"] = float(py_peak_mb)
        meta["rss_peak_mb"] = float(self._rss_peak_mb)
        meta["rss_delta_mb"] = float(rss_delta_mb)

        return OptimizationResult(
            algorithm=self.name,
            problem_name=problem.name,
            dim=problem.dim,
            seed=self.seed,
            best_solution=best_sol,
            best_fitness=best_fit,
            best_raw_objective=problem.to_raw_objective(best_fit),
            optimality_error=problem.optimality_error(best_fit),
            convergence_history=[float(v) for v in conv_hist],
            nfe_history=[int(v) for v in nfe_hist],
            diversity_history=[float(v) for v in div_hist],
            wall_time_sec=float(wall_time),
            peak_memory_mb=float(peak_memory_mb),
            nfe_to_target=nfe_to_target,
            total_nfe=int(problem.nfe),
            is_feasible=bool(problem.is_feasible(best_sol)),
            metadata=meta,
        )

    def _sample_rss(self) -> None:
        """Record current process RSS to capture native C++ allocations (e.g. Qiskit Aer)."""
        if self._proc is None:
            return
        rss_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
        if rss_mb > self._rss_peak_mb:
            self._rss_peak_mb = rss_mb

    @abstractmethod
    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        """Run optimization loop and return histories, nfe_to_target, and metadata."""
