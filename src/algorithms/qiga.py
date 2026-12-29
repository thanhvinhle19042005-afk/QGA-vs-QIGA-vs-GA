"""Standard Han & Kim Quantum-Inspired Genetic Algorithm (single population)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.problems.base import BaseProblem
from src.problems.knapsack import KnapsackProblem

from .base import (
    BaseOptimizer,
    compute_observation_sigma,
    compute_population_diversity,
    observe_qubits,
)


class StandardQIGA(BaseOptimizer):
    """Classic Han & Kim single-population QIGA with fixed rotation step."""

    def __init__(
        self,
        pop_size: int = 20,
        max_generations: int = 100,
        seed: int = 0,
        delta_theta: float = 0.01 * np.pi,
        eps_theta: float = 0.02,
        obs_sigma_start: float = 0.08,
        obs_sigma_end: float = 0.002,
        virtual_shots: int | None = None,
        name: str = "StandardQIGA",
    ) -> None:
        super().__init__(pop_size=pop_size, max_generations=max_generations, seed=seed, name=name)
        self.delta_theta = float(delta_theta)
        self.eps_theta = float(eps_theta)
        self.obs_sigma_start = float(obs_sigma_start)
        self.obs_sigma_end = float(obs_sigma_end)
        self.virtual_shots = virtual_shots

    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        theta_min = self.eps_theta
        theta_max = 0.5 * np.pi - self.eps_theta
        dim = problem.dim

        # Binary problems initialize at uniform superposition pi/4;
        # continuous / Random-Key problems initialize uniformly across [theta_min, theta_max]
        # to eliminate artificial center-bias and match CGA/HQGA initial spread.
        if problem.encoding_type == "binary":
            theta = np.full((self.pop_size, dim), 0.25 * np.pi, dtype=np.float64)
        else:
            theta = self.rng.uniform(theta_min, theta_max, size=(self.pop_size, dim))

        best_fit = float("inf")
        best_unit = np.full(dim, 0.5, dtype=np.float64)

        conv_hist: list[float] = []
        nfe_hist: list[int] = []
        div_hist: list[float] = []
        nfe_to_target: int | None = None

        for gen in range(self.max_generations):
            sigma_t = compute_observation_sigma(
                gen=gen,
                max_generations=self.max_generations,
                sigma_start=self.obs_sigma_start,
                sigma_end=self.obs_sigma_end,
            )
            obs = observe_qubits(
                theta=theta,
                encoding_type=problem.encoding_type,
                rng=self.rng,
                obs_sigma=sigma_t,
            )
            nfe_before = problem.nfe
            fitnesses = problem.evaluate_unit_batch(obs)
            nfe_to_target = self._check_nfe_to_target(problem, fitnesses, nfe_before, nfe_to_target)

            idx = int(np.argmin(fitnesses))
            cand_fit = float(fitnesses[idx])
            if cand_fit < best_fit:
                best_fit = cand_fit
                if isinstance(problem, KnapsackProblem):
                    best_unit = problem.repair(obs[idx]).astype(np.float64)
                else:
                    best_unit = obs[idx].copy()

            best_unit, best_fit = self._maybe_apply_tsp_2opt(problem, best_unit, best_fit)

            conv_hist.append(float(problem.best_fitness))
            nfe_hist.append(int(problem.nfe))
            div_hist.append(compute_population_diversity(obs))
            self._sample_rss()

            if gen < self.max_generations - 1:
                if problem.encoding_type == "binary":
                    theta_target = np.where(best_unit >= 0.5, theta_max, theta_min)
                else:
                    theta_target = np.clip(
                        np.arcsin(np.sqrt(np.clip(best_unit, 0.0, 1.0))),
                        theta_min,
                        theta_max,
                    )
                direction = np.sign(theta_target[None, :] - theta)
                theta = np.clip(theta + direction * self.delta_theta, theta_min, theta_max)

        return (
            conv_hist,
            nfe_hist,
            div_hist,
            nfe_to_target,
            {
                "delta_theta": self.delta_theta,
                "eps_theta": self.eps_theta,
                "obs_sigma_start": self.obs_sigma_start,
                "obs_sigma_end": self.obs_sigma_end,
            },
        )
