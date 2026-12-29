"""Strict fairness tests asserting Equal-NFE and 100% solution feasibility across all 5 algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from src.algorithms import (
    APIQIGA,
    ClassicalGA,
    GeneralHQGA,
    IslandCGA,
    StandardQIGA,
    compute_universe_diversity,
    observe_qubits,
)
from src.problems import KnapsackProblem, RastriginProblem, SalomonProblem, SphereProblem, TSPProblem


POP_SIZE = 12
MAX_GENS = 6
EXPECTED_NFE = POP_SIZE * MAX_GENS
EXPECTED_NFE_HISTORY = [POP_SIZE * (g + 1) for g in range(MAX_GENS)]


def _all_optimizers(seed: int = 11) -> list:
    return [
        ClassicalGA(pop_size=POP_SIZE, max_generations=MAX_GENS, seed=seed),
        IslandCGA(
            pop_size=POP_SIZE,
            max_generations=MAX_GENS,
            num_islands=3,
            migration_interval=2,
            seed=seed,
        ),
        StandardQIGA(pop_size=POP_SIZE, max_generations=MAX_GENS, seed=seed),
        GeneralHQGA(pop_size=POP_SIZE, max_generations=MAX_GENS, mode="ideal", seed=seed),
        GeneralHQGA(
            pop_size=POP_SIZE,
            max_generations=MAX_GENS,
            mode="noisy",
            shots=128,
            seed=seed,
        ),
        APIQIGA(pop_size=POP_SIZE, max_generations=MAX_GENS, num_universes=3, seed=seed),
    ]


@pytest.mark.parametrize(
    "problem_factory",
    [
        lambda: SphereProblem(dim=6, target_error=5.0),
        lambda: RastriginProblem(dim=6, target_error=60.0),
        lambda: SalomonProblem(dim=6, target_error=3.0),
        lambda: KnapsackProblem(dim=8, instance_seed=1001, target_gap_ratio=0.15),
        lambda: TSPProblem.from_random_euclidean(dim=6, instance_seed=2001, target_gap_ratio=0.25),
    ],
    ids=["sphere", "rastrigin", "salomon", "knapsack", "tsp"],
)
def test_strict_equal_nfe_and_feasibility_across_all_algorithms(problem_factory) -> None:
    for opt in _all_optimizers(seed=5):
        prob = problem_factory()
        res = opt.run(prob)

        # 1. Exact Equal-NFE budget
        assert prob.nfe == EXPECTED_NFE, f"{opt.name} on {prob.name}: nfe={prob.nfe} != {EXPECTED_NFE}"
        assert res.total_nfe == EXPECTED_NFE
        assert res.nfe_history == EXPECTED_NFE_HISTORY

        # 2. Convergence monotonicity & alignment + standardized phenotype diversity bounds
        assert len(res.convergence_history) == MAX_GENS
        assert len(res.diversity_history) == MAX_GENS
        assert all(0.0 <= d <= 0.55 for d in res.diversity_history), (
            f"{opt.name} diversity out of phenotype [0, 0.55] range: {res.diversity_history}"
        )
        diffs = np.diff(res.convergence_history)
        assert np.all(diffs <= 1e-12), f"{opt.name} convergence not monotonic: {res.convergence_history}"
        assert np.isclose(res.convergence_history[-1], res.best_fitness, atol=1e-12)

        # 3. 100% solution feasibility
        assert res.is_feasible, f"{opt.name} produced infeasible solution on {prob.name}"
        assert prob.is_feasible(res.best_solution)

        # 4. Non-negative optimality error when exact optimum is known
        if prob.known_optimum is not None:
            assert res.optimality_error >= -1e-9

        # 5. Exact nfe_to_target consistency
        if res.nfe_to_target is not None:
            assert 1 <= res.nfe_to_target <= EXPECTED_NFE
            assert prob.target_fitness is not None
            assert res.best_fitness <= prob.target_fitness + 1e-12


def test_shared_observation_mechanism_between_qiga_and_api_qiga() -> None:
    theta = np.full((10, 8), np.pi / 4.0)
    for enc in ("binary", "continuous", "random_key"):
        o1 = observe_qubits(theta, enc, np.random.default_rng(99), obs_sigma=0.02)
        o2 = observe_qubits(theta, enc, np.random.default_rng(99), obs_sigma=0.02)
        assert np.array_equal(o1, o2)
        assert np.all((o1 >= 0.0) & (o1 <= 1.0))
        if enc == "binary":
            assert np.all((o1 == 0.0) | (o1 == 1.0))
        else:
            # Verify continuous observation has no 1/64 discrete quantization floor
            frac = np.abs(o1 * 64.0 - np.round(o1 * 64.0))
            assert np.any(frac > 1e-3)


def test_universe_diversity_continuous_vs_binary() -> None:
    # A universe collapsed near pi/4 (p = 0.5) has ~0 phase diversity in continuous/TSP modes,
    # whereas binary Shannon entropy is ~1.0.
    collapsed = np.full((8, 6), 0.25 * np.pi, dtype=np.float64)
    assert compute_universe_diversity(collapsed, "continuous") == pytest.approx(0.0, abs=1e-12)
    assert compute_universe_diversity(collapsed, "random_key") == pytest.approx(0.0, abs=1e-12)
    assert compute_universe_diversity(collapsed, "binary") == pytest.approx(1.0, abs=1e-6)

    # Spread uniformly across [0, pi/2] should give diversity near 1.0
    rng = np.random.default_rng(42)
    spread = rng.uniform(0.02, 0.5 * np.pi - 0.02, size=(500, 10))
    div_spread = compute_universe_diversity(spread, "continuous")
    assert 0.9 <= div_spread <= 1.0
