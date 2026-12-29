"""Classical Genetic Algorithm (CGA) and Island-Model CGA baselines."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.problems.base import BaseProblem

from .base import BaseOptimizer, compute_population_diversity


def _tournament_select_indices(
    fitnesses: np.ndarray,
    num_select: int,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(fitnesses)
    k_eff = min(max(1, k), n)
    competitors = rng.integers(0, n, size=(num_select, k_eff))
    comp_fits = fitnesses[competitors]
    winners_local = np.argmin(comp_fits, axis=1)
    return competitors[np.arange(num_select), winners_local]


def _evolve_subpopulation(
    pop: np.ndarray,
    fitnesses: np.ndarray,
    encoding_type: str,
    tournament_k: int,
    crossover_prob: float,
    mutation_sigma: float,
    blx_alpha: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Produce `len(pop)` offspring using problem-appropriate GA operators."""
    n, dim = pop.shape
    parent_idx = _tournament_select_indices(fitnesses, num_select=n + (n % 2), k=tournament_k, rng=rng)
    parents = pop[parent_idx]
    offspring = np.empty((n, dim), dtype=np.float64)

    p_m = 1.0 / float(dim)

    for i in range(0, n, 2):
        p1 = parents[i]
        p2 = parents[i + 1]
        if rng.random() < crossover_prob:
            if encoding_type == "binary":
                mask = rng.random(dim) < 0.5
                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)
            else:
                # BLX-alpha crossover in [0, 1]^dim
                lo = np.minimum(p1, p2)
                hi = np.maximum(p1, p2)
                span = hi - lo
                low_b = lo - blx_alpha * span
                high_b = hi + blx_alpha * span
                c1 = np.clip(rng.uniform(low_b, high_b), 0.0, 1.0)
                c2 = np.clip(rng.uniform(low_b, high_b), 0.0, 1.0)
        else:
            c1 = p1.copy()
            c2 = p2.copy()

        offspring[i] = c1
        if i + 1 < n:
            offspring[i + 1] = c2

    # Mutation
    mut_mask = rng.random((n, dim)) < p_m
    if encoding_type == "binary":
        offspring = np.where(mut_mask, 1.0 - offspring, offspring)
    else:
        noise = rng.normal(0.0, mutation_sigma, size=(n, dim))
        offspring = np.clip(offspring + mut_mask * noise, 0.0, 1.0)

    return offspring


def _apply_elitism(
    pop: np.ndarray,
    fitnesses: np.ndarray,
    offspring: np.ndarray,
    offspring_fitnesses: np.ndarray,
    elitism: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve top `elitism` parents if better than the worst offspring (0 extra NFEs)."""
    e = min(max(0, elitism), len(pop))
    if e == 0:
        return offspring, offspring_fitnesses

    elite_idx = np.argsort(fitnesses)[:e]
    next_pop = offspring.copy()
    next_fit = offspring_fitnesses.copy()

    worst_idx = np.argsort(next_fit)[::-1][:e]
    for ei, wi in zip(elite_idx, worst_idx):
        if fitnesses[ei] < next_fit[wi]:
            next_pop[wi] = pop[ei]
            next_fit[wi] = fitnesses[ei]
    return next_pop, next_fit


class ClassicalGA(BaseOptimizer):
    """Single-population Classical Genetic Algorithm (continuous/random-key & binary)."""

    def __init__(
        self,
        pop_size: int = 20,
        max_generations: int = 100,
        seed: int = 0,
        tournament_k: int = 3,
        crossover_prob: float = 0.8,
        mutation_sigma: float = 0.1,
        blx_alpha: float = 0.5,
        elitism: int = 2,
        name: str = "CGA",
    ) -> None:
        super().__init__(pop_size=pop_size, max_generations=max_generations, seed=seed, name=name)
        self.tournament_k = int(tournament_k)
        self.crossover_prob = float(crossover_prob)
        self.mutation_sigma = float(mutation_sigma)
        self.blx_alpha = float(blx_alpha)
        self.elitism = int(elitism)

    def _init_population(self, n: int, dim: int, encoding_type: str) -> np.ndarray:
        if encoding_type == "binary":
            return self.rng.integers(0, 2, size=(n, dim)).astype(np.float64)
        return self.rng.uniform(0.0, 1.0, size=(n, dim))

    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        pop = self._init_population(self.pop_size, problem.dim, problem.encoding_type)

        nfe_before = problem.nfe
        fitnesses = problem.evaluate_unit_batch(pop)
        nfe_to_target = self._check_nfe_to_target(problem, fitnesses, nfe_before, None)

        best_idx = int(np.argmin(fitnesses))
        best_unit, best_fit = self._maybe_apply_tsp_2opt(problem, pop[best_idx], float(fitnesses[best_idx]))
        pop[best_idx] = best_unit
        fitnesses[best_idx] = best_fit

        conv_hist: list[float] = [float(problem.best_fitness)]
        nfe_hist: list[int] = [int(problem.nfe)]
        div_hist: list[float] = [compute_population_diversity(pop)]
        self._sample_rss()

        for _ in range(1, self.max_generations):
            offspring = _evolve_subpopulation(
                pop=pop,
                fitnesses=fitnesses,
                encoding_type=problem.encoding_type,
                tournament_k=self.tournament_k,
                crossover_prob=self.crossover_prob,
                mutation_sigma=self.mutation_sigma,
                blx_alpha=self.blx_alpha,
                rng=self.rng,
            )
            nfe_before = problem.nfe
            off_fit = problem.evaluate_unit_batch(offspring)
            nfe_to_target = self._check_nfe_to_target(problem, off_fit, nfe_before, nfe_to_target)

            pop, fitnesses = _apply_elitism(pop, fitnesses, offspring, off_fit, self.elitism)
            best_idx = int(np.argmin(fitnesses))
            best_unit, best_fit = self._maybe_apply_tsp_2opt(
                problem, pop[best_idx], float(fitnesses[best_idx])
            )
            pop[best_idx] = best_unit
            fitnesses[best_idx] = best_fit

            conv_hist.append(float(problem.best_fitness))
            nfe_hist.append(int(problem.nfe))
            div_hist.append(compute_population_diversity(pop))
            self._sample_rss()

        return conv_hist, nfe_hist, div_hist, nfe_to_target, {"elitism": self.elitism}


class IslandCGA(BaseOptimizer):
    """Island-Model Classical GA baseline with ring migration and strict Equal-NFE."""

    def __init__(
        self,
        pop_size: int = 20,
        max_generations: int = 100,
        seed: int = 0,
        num_islands: int = 4,
        migration_interval: int = 5,
        tournament_k: int = 3,
        crossover_prob: float = 0.8,
        mutation_sigma: float = 0.1,
        blx_alpha: float = 0.5,
        elitism: int = 1,
        name: str = "IslandCGA",
    ) -> None:
        super().__init__(pop_size=pop_size, max_generations=max_generations, seed=seed, name=name)
        if pop_size % num_islands != 0:
            raise ValueError(
                f"pop_size ({pop_size}) must be divisible by num_islands ({num_islands})."
            )
        self.num_islands = int(num_islands)
        self.island_size = int(pop_size // num_islands)
        self.migration_interval = max(1, int(migration_interval))
        self.tournament_k = int(tournament_k)
        self.crossover_prob = float(crossover_prob)
        self.mutation_sigma = float(mutation_sigma)
        self.blx_alpha = float(blx_alpha)
        self.elitism = int(elitism)

    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        U = self.num_islands
        M = self.island_size
        dim = problem.dim

        if problem.encoding_type == "binary":
            islands = self.rng.integers(0, 2, size=(U, M, dim)).astype(np.float64)
        else:
            islands = self.rng.uniform(0.0, 1.0, size=(U, M, dim))

        nfe_before = problem.nfe
        flat_fit = problem.evaluate_unit_batch(islands.reshape(self.pop_size, dim))
        nfe_to_target = self._check_nfe_to_target(problem, flat_fit, nfe_before, None)
        island_fits = flat_fit.reshape(U, M)

        # Optional uniform 2-opt on global best
        g_u, g_i = np.unravel_index(int(np.argmin(island_fits)), (U, M))
        best_unit, best_fit = self._maybe_apply_tsp_2opt(
            problem, islands[g_u, g_i], float(island_fits[g_u, g_i])
        )
        islands[g_u, g_i] = best_unit
        island_fits[g_u, g_i] = best_fit

        conv_hist: list[float] = [float(problem.best_fitness)]
        nfe_hist: list[int] = [int(problem.nfe)]
        div_hist: list[float] = [compute_population_diversity(islands.reshape(self.pop_size, dim))]
        self._sample_rss()

        migrations_done = 0

        for gen in range(1, self.max_generations):
            offspring_all = np.empty_like(islands)
            for u in range(U):
                offspring_all[u] = _evolve_subpopulation(
                    pop=islands[u],
                    fitnesses=island_fits[u],
                    encoding_type=problem.encoding_type,
                    tournament_k=self.tournament_k,
                    crossover_prob=self.crossover_prob,
                    mutation_sigma=self.mutation_sigma,
                    blx_alpha=self.blx_alpha,
                    rng=self.rng,
                )

            nfe_before = problem.nfe
            off_flat_fit = problem.evaluate_unit_batch(offspring_all.reshape(self.pop_size, dim))
            nfe_to_target = self._check_nfe_to_target(problem, off_flat_fit, nfe_before, nfe_to_target)
            off_fits = off_flat_fit.reshape(U, M)

            for u in range(U):
                islands[u], island_fits[u] = _apply_elitism(
                    islands[u], island_fits[u], offspring_all[u], off_fits[u], self.elitism
                )

            # Ring migration every migration_interval generations
            if U > 1 and (gen % self.migration_interval == 0):
                migrants_x = [islands[u, int(np.argmin(island_fits[u]))].copy() for u in range(U)]
                migrants_f = [float(np.min(island_fits[u])) for u in range(U)]
                for u in range(U):
                    dst = (u + 1) % U
                    worst_dst = int(np.argmax(island_fits[dst]))
                    if migrants_f[u] < island_fits[dst, worst_dst]:
                        islands[dst, worst_dst] = migrants_x[u]
                        island_fits[dst, worst_dst] = migrants_f[u]
                migrations_done += 1

            g_u, g_i = np.unravel_index(int(np.argmin(island_fits)), (U, M))
            best_unit, best_fit = self._maybe_apply_tsp_2opt(
                problem, islands[g_u, g_i], float(island_fits[g_u, g_i])
            )
            islands[g_u, g_i] = best_unit
            island_fits[g_u, g_i] = best_fit

            conv_hist.append(float(problem.best_fitness))
            nfe_hist.append(int(problem.nfe))
            div_hist.append(compute_population_diversity(islands.reshape(self.pop_size, dim)))
            self._sample_rss()

        return (
            conv_hist,
            nfe_hist,
            div_hist,
            nfe_to_target,
            {
                "num_islands": U,
                "island_size": M,
                "migration_interval": self.migration_interval,
                "migrations_done": migrations_done,
            },
        )
