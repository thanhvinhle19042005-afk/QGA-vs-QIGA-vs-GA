"""Proposed API-QIGA: Adaptive Phase-Interference Quantum-Inspired Genetic Algorithm."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.problems.base import BaseProblem
from src.problems.knapsack import KnapsackProblem

from .base import (
    BaseOptimizer,
    compute_observation_sigma,
    compute_population_diversity,
    compute_universe_diversity,
    observe_qubits,
)


class APIQIGA(BaseOptimizer):
    """Adaptive Phase-Interference Quantum-Inspired Genetic Algorithm.

    Supports full ablation toggles:
      - `use_dynamic_rotation`: polynomial step decay vs. constant step
      - `use_adaptive_interference`: entropy-driven p_int & eta vs. fixed values
      - `interference_enabled`: completely enable/disable cross-universe interference
      - `use_phase_partner_selection`: fitness+phase-distance rank partner vs. random partner
      - `use_anti_stagnation_reset`: controlled decoherence reset on stagnant low-entropy universes
    """

    def __init__(
        self,
        pop_size: int = 20,
        max_generations: int = 100,
        seed: int = 0,
        num_universes: int = 4,
        eps_theta: float = 0.02,
        obs_sigma_start: float = 0.08,
        obs_sigma_end: float = 0.002,
        virtual_shots: int | None = None,
        delta_theta_max: float = 0.05 * np.pi,
        delta_theta_min: float = 0.005 * np.pi,
        gamma: float = 1.5,
        fixed_delta_theta: float = 0.015 * np.pi,
        p_min: float = 0.1,
        p_max: float = 0.8,
        eta_min: float = 0.15,
        eta_max: float = 0.45,
        tau_max: int = 15,
        eps_H: float = 0.25,
        use_dynamic_rotation: bool = True,
        use_adaptive_interference: bool = True,
        interference_enabled: bool = True,
        use_phase_partner_selection: bool = True,
        use_anti_stagnation_reset: bool = True,
        name: str = "APIQIGA",
    ) -> None:
        super().__init__(pop_size=pop_size, max_generations=max_generations, seed=seed, name=name)
        if pop_size % num_universes != 0:
            raise ValueError(
                f"pop_size ({pop_size}) must be divisible by num_universes ({num_universes})."
            )
        self.num_universes = int(num_universes)
        self.universe_size = int(pop_size // num_universes)
        self.eps_theta = float(eps_theta)
        self.obs_sigma_start = float(obs_sigma_start)
        self.obs_sigma_end = float(obs_sigma_end)
        self.virtual_shots = virtual_shots
        self.delta_theta_max = float(delta_theta_max)
        self.delta_theta_min = float(delta_theta_min)
        self.gamma = float(gamma)
        self.fixed_delta_theta = float(fixed_delta_theta)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)
        self.tau_max = int(tau_max)
        self.eps_H = float(eps_H)

        # Ablation toggles
        self.use_dynamic_rotation = bool(use_dynamic_rotation)
        self.use_adaptive_interference = bool(use_adaptive_interference)
        self.interference_enabled = bool(interference_enabled)
        self.use_phase_partner_selection = bool(use_phase_partner_selection)
        self.use_anti_stagnation_reset = bool(use_anti_stagnation_reset)

    def _target_angles(self, best_unit: np.ndarray, encoding_type: str, theta_min: float, theta_max: float) -> np.ndarray:
        if encoding_type == "binary":
            return np.where(best_unit >= 0.5, theta_max, theta_min)
        return np.clip(np.arcsin(np.sqrt(np.clip(best_unit, 0.0, 1.0))), theta_min, theta_max)

    def _select_partner(
        self,
        u: int,
        u_best_fit: np.ndarray,
        u_target_theta: np.ndarray,
    ) -> int:
        U = self.num_universes
        others = [v for v in range(U) if v != u]
        if not self.use_phase_partner_selection:
            return int(others[int(self.rng.integers(0, len(others)))])

        # Fitness rank r_fit(v): 1 = smallest (best) universe fitness
        other_fits = np.array([u_best_fit[v] for v in others], dtype=np.float64)
        fit_order = np.argsort(other_fits, kind="mergesort")
        r_fit = np.empty(len(others), dtype=np.int64)
        r_fit[fit_order] = np.arange(1, len(others) + 1)

        # Phase distance rank r_dist(v): 1 = largest mean phase distance D_theta(u, v)
        dists = np.array(
            [float(np.mean(np.abs(u_target_theta[u] - u_target_theta[v]))) for v in others],
            dtype=np.float64,
        )
        dist_order = np.argsort(-dists, kind="mergesort")
        r_dist = np.empty(len(others), dtype=np.int64)
        r_dist[dist_order] = np.arange(1, len(others) + 1)

        combined = r_fit + r_dist
        min_score = int(np.min(combined))
        tied = np.flatnonzero(combined == min_score)
        chosen_pos = int(tied[int(self.rng.integers(0, len(tied)))])
        return int(others[chosen_pos])

    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        U = self.num_universes
        M = self.universe_size
        dim = problem.dim
        theta_min = self.eps_theta
        theta_max = 0.5 * np.pi - self.eps_theta

        # 1. Multi-Universe Initialization:
        # Binary problems initialize around uniform superposition pi/4 (+/- 0.01 jitter);
        # continuous / Random-Key problems initialize uniformly across [theta_min, theta_max]
        # to eliminate center-bias and match CGA/HQGA initial spread.
        if problem.encoding_type == "binary":
            theta = np.clip(
                0.25 * np.pi + self.rng.uniform(-0.01, 0.01, size=(U, M, dim)),
                theta_min,
                theta_max,
            )
        else:
            theta = self.rng.uniform(theta_min, theta_max, size=(U, M, dim))

        u_best_fit = np.full(U, float("inf"), dtype=np.float64)
        u_best_unit = np.full((U, dim), 0.5, dtype=np.float64)
        u_best_theta = np.full((U, dim), 0.25 * np.pi, dtype=np.float64)
        stagnation_counter = np.zeros(U, dtype=np.int64)

        g_best_fit = float("inf")
        g_best_unit = np.full(dim, 0.5, dtype=np.float64)

        conv_hist: list[float] = []
        nfe_hist: list[int] = []
        div_hist: list[float] = []
        nfe_to_target: int | None = None
        total_resets = 0
        total_interferences = 0

        for gen in range(self.max_generations):
            # Observe all U * M = N individuals using shared observation operator
            sigma_t = compute_observation_sigma(
                gen=gen,
                max_generations=self.max_generations,
                sigma_start=self.obs_sigma_start,
                sigma_end=self.obs_sigma_end,
            )
            obs_flat = observe_qubits(
                theta=theta.reshape(self.pop_size, dim),
                encoding_type=problem.encoding_type,
                rng=self.rng,
                obs_sigma=sigma_t,
            )
            nfe_before = problem.nfe
            fit_flat = problem.evaluate_unit_batch(obs_flat)
            nfe_to_target = self._check_nfe_to_target(problem, fit_flat, nfe_before, nfe_to_target)

            obs = obs_flat.reshape(U, M, dim)
            fits = fit_flat.reshape(U, M)

            # Update per-universe and global bests
            for u in range(U):
                i_best = int(np.argmin(fits[u]))
                cand_fit = float(fits[u, i_best])
                if cand_fit < u_best_fit[u] - 1e-9:
                    u_best_fit[u] = cand_fit
                    if isinstance(problem, KnapsackProblem):
                        u_best_unit[u] = problem.repair(obs[u, i_best]).astype(np.float64)
                    else:
                        u_best_unit[u] = obs[u, i_best].copy()
                    u_best_theta[u] = theta[u, i_best].copy()
                    stagnation_counter[u] = 0
                else:
                    if cand_fit < u_best_fit[u]:
                        u_best_fit[u] = cand_fit
                        if isinstance(problem, KnapsackProblem):
                            u_best_unit[u] = problem.repair(obs[u, i_best]).astype(np.float64)
                        else:
                            u_best_unit[u] = obs[u, i_best].copy()
                        u_best_theta[u] = theta[u, i_best].copy()
                    stagnation_counter[u] += 1

                if u_best_fit[u] < g_best_fit:
                    g_best_fit = float(u_best_fit[u])
                    g_best_unit = u_best_unit[u].copy()

            # Optional uniform 2-opt on global best (TSP Tier 2 only when configured)
            new_g_unit, new_g_fit = self._maybe_apply_tsp_2opt(problem, g_best_unit, g_best_fit)
            if new_g_fit < g_best_fit:
                g_best_unit = new_g_unit
                g_best_fit = new_g_fit
                best_u = int(np.argmin(u_best_fit))
                u_best_unit[best_u] = new_g_unit
                u_best_fit[best_u] = new_g_fit

            conv_hist.append(float(problem.best_fitness))
            nfe_hist.append(int(problem.nfe))
            # Standardized phenotype-space dispersion across all 5 algorithms
            div_hist.append(compute_population_diversity(obs_flat))
            self._sample_rss()

            if gen == self.max_generations - 1:
                break

            # 2. Intra-Universe Dynamic Rotation Gate Update
            if self.use_dynamic_rotation:
                progress = float(gen) / float(max(1, self.max_generations))
                delta_theta = self.delta_theta_min + (self.delta_theta_max - self.delta_theta_min) * (
                    (1.0 - progress) ** self.gamma
                )
            else:
                delta_theta = self.fixed_delta_theta

            u_target_theta = np.empty((U, dim), dtype=np.float64)
            for u in range(U):
                t_star = self._target_angles(u_best_unit[u], problem.encoding_type, theta_min, theta_max)
                u_target_theta[u] = t_star
                direction = np.sign(t_star[None, :] - theta[u])
                theta[u] = np.clip(theta[u] + direction * delta_theta, theta_min, theta_max)
                # Elitist angle anchoring in slot 0 of each universe
                theta[u, 0] = u_best_theta[u]

            # 3. Universe Diversity H_u & Adaptive Phase-Interference Crossover
            if self.interference_enabled and U > 1 and M > 1:
                theta_snapshot = theta.copy()
                # Compute universe diversity H_u^(t) after intra-universe rotation
                # (binary Shannon entropy for binary tasks; normalized phase std for continuous/TSP)
                diversities_post = np.array(
                    [compute_universe_diversity(theta_snapshot[u], problem.encoding_type) for u in range(U)],
                    dtype=np.float64,
                )
                for u in range(U):
                    if self.use_adaptive_interference:
                        h_u = float(diversities_post[u])
                        p_int = self.p_min + (self.p_max - self.p_min) * (1.0 - h_u)
                        eta = self.eta_min + (self.eta_max - self.eta_min) * (1.0 - h_u)
                    else:
                        p_int = 0.5
                        eta = 0.5 * (self.eta_min + self.eta_max)

                    v_star = self._select_partner(u, u_best_fit, u_target_theta)
                    # Interfere non-elite individuals (indices 1..M-1) with partner v_star
                    mask = self.rng.random(M - 1) < p_int
                    if np.any(mask):
                        idxs = np.flatnonzero(mask) + 1
                        delta_phase = theta_snapshot[v_star, idxs] - theta_snapshot[u, idxs]
                        theta[u, idxs] = np.clip(
                            theta_snapshot[u, idxs] + eta * np.sin(delta_phase),
                            theta_min,
                            theta_max,
                        )
                        total_interferences += int(idxs.size)

            # 4. Controlled Anti-Stagnation Decoherence Reset
            if self.use_anti_stagnation_reset and M > 1:
                num_reset = max(1, int(np.ceil(0.2 * M)))
                num_reset = min(num_reset, M - 1)  # Never reset elite slot 0
                for u in range(U):
                    h_u = compute_universe_diversity(theta[u], problem.encoding_type)
                    if stagnation_counter[u] >= self.tau_max and h_u < self.eps_H:
                        # Rank non-elite slots 1..M-1 by latest observed fitness (worst first)
                        non_elite_order = np.argsort(fits[u, 1:])[::-1] + 1
                        reset_slots = non_elite_order[:num_reset]
                        if problem.encoding_type == "binary":
                            theta[u, reset_slots] = 0.25 * np.pi
                        else:
                            theta[u, reset_slots] = self.rng.uniform(
                                theta_min, theta_max, size=(len(reset_slots), dim)
                            )
                        stagnation_counter[u] = 0
                        total_resets += 1

        return (
            conv_hist,
            nfe_hist,
            div_hist,
            nfe_to_target,
            {
                "num_universes": U,
                "universe_size": M,
                "obs_sigma_start": self.obs_sigma_start,
                "obs_sigma_end": self.obs_sigma_end,
                "total_interferences": total_interferences,
                "total_resets": total_resets,
                "ablation_flags": {
                    "use_dynamic_rotation": self.use_dynamic_rotation,
                    "use_adaptive_interference": self.use_adaptive_interference,
                    "interference_enabled": self.interference_enabled,
                    "use_phase_partner_selection": self.use_phase_partner_selection,
                    "use_anti_stagnation_reset": self.use_anti_stagnation_reset,
                },
            },
        )
