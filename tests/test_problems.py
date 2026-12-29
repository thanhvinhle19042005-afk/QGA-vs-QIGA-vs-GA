"""Unit tests for benchmark problems, strict NFE accounting, DP optima, and decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.problems import (
    KnapsackProblem,
    NFEBudgetExceededError,
    RastriginProblem,
    SalomonProblem,
    SphereProblem,
    TSPProblem,
    build_problem,
    parse_tsplib_file,
)
from src.problems.tsp import write_tsplib_file


def test_continuous_global_minima_and_unit_decoding() -> None:
    for cls in (SphereProblem, RastriginProblem, SalomonProblem):
        prob = cls(dim=6, max_nfe=20)
        span = prob.upper - prob.lower
        # Shift must be strictly away from center 0.0 and inside [-0.3*span, 0.3*span]
        assert np.all(np.abs(prob.shift) >= 0.1 * span - 1e-12)
        assert np.all(np.abs(prob.shift) <= 0.3 * span + 1e-12)

        # Deterministic shift across identical instantiations
        prob_same = cls(dim=6, max_nfe=20)
        assert np.allclose(prob.shift, prob_same.shift)

        # Global optimum at x* = shift maps to f(x*) = 0.0
        u_opt = prob.encode_to_unit(prob.shift)
        x_opt = prob.decode_unit(u_opt)
        assert np.allclose(x_opt, prob.shift, atol=1e-12)
        val_opt = prob.evaluate(x_opt)
        assert np.isclose(val_opt, 0.0, atol=1e-12)
        assert prob.nfe == 1
        assert prob.is_feasible(x_opt)

        # Domain center 0.0 must NOT be the optimum (no artificial center-bias)
        batch_u = np.array([u_opt, np.full(6, 0.5), np.full(6, 1.0), np.full(6, 0.0)])
        fits = prob.evaluate_unit_batch(batch_u)
        assert fits.shape == (4,)
        assert np.isclose(fits[0], 0.0, atol=1e-12)
        assert fits[1] > 0.0 and fits[2] > 0.0 and fits[3] > 0.0
        assert prob.nfe == 5


def test_strict_nfe_budget_enforcement() -> None:
    prob = SphereProblem(dim=4, max_nfe=5)
    prob.evaluate_batch(np.zeros((3, 4)))
    assert prob.nfe == 3
    prob.evaluate(np.ones(4))
    assert prob.nfe == 4
    with pytest.raises(NFEBudgetExceededError):
        prob.evaluate_batch(np.zeros((2, 4)))
    # Failed batch must not partially mutate NFE
    assert prob.nfe == 4
    prob.evaluate(np.zeros(4))
    assert prob.nfe == 5
    with pytest.raises(NFEBudgetExceededError):
        prob.evaluate(np.zeros(4))


def test_knapsack_exact_dp_and_unified_repair() -> None:
    prob = KnapsackProblem(dim=10, instance_seed=1001, max_nfe=100)
    assert np.all((prob.weights >= 10) & (prob.weights <= 100))
    assert np.array_equal(prob.values, prob.weights + 10)

    # Brute-force verification for n=10 (1024 subsets)
    best_bf = 0
    for mask in range(1 << 10):
        bits = np.array([(mask >> i) & 1 for i in range(10)], dtype=np.int64)
        if int(np.dot(bits, prob.weights)) <= prob.capacity:
            best_bf = max(best_bf, int(np.dot(bits, prob.values)))
    assert prob.known_raw_optimum == float(best_bf)
    assert prob.known_optimum == -float(best_bf)

    # Greedy-add must NOT run: feasible all-zeros vector remains all-zeros
    zeros = np.zeros(10, dtype=np.int8)
    assert np.array_equal(prob.repair(zeros), zeros)

    # All-ones vector is infeasible (capacity = 0.5 * sum(weights))
    ones = np.ones(10, dtype=np.int8)
    assert not prob.is_feasible(ones)
    repaired = prob.repair(ones)
    assert prob.is_feasible(repaired)
    # Repair must be idempotent
    assert np.array_equal(prob.repair(repaired), repaired)

    # Evaluating infeasible candidate repairs it and tracks feasible best_solution
    fit = prob.evaluate(ones)
    assert fit < 0.0
    assert prob.best_solution is not None
    assert prob.is_feasible(prob.best_solution)
    assert prob.optimality_error(fit) >= 0.0


def test_tsp_held_karp_exact_and_random_key_feasibility() -> None:
    # 4-city unit square: exact optimum tour length is 4.0
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tsp_sq = TSPProblem(coords=square, tsplib_nint=False, max_nfe=20)
    assert tsp_sq.known_optimum is not None
    assert np.isclose(tsp_sq.known_optimum, 4.0, atol=1e-12)

    # Random Euclidean n=8: compare Held-Karp against brute-force permutations (7! = 5040)
    tsp8 = TSPProblem.from_random_euclidean(dim=8, instance_seed=2001, max_nfe=50)
    import itertools

    bf_opt = min(
        tsp8.tour_length(np.array((0,) + perm, dtype=np.int64))
        for perm in itertools.permutations(range(1, 8))
    )
    assert tsp8.known_optimum is not None
    assert np.isclose(tsp8.known_optimum, bf_opt, atol=1e-9)

    rng = np.random.default_rng(123)
    keys = rng.uniform(0.0, 1.0, size=(10, 8))
    lengths = tsp8.evaluate_batch(keys)
    assert lengths.shape == (10,)
    assert np.all(lengths >= bf_opt - 1e-9)
    for row in keys:
        assert tsp8.is_feasible(row)

    # 2-opt must not worsen tour length
    improved_keys, improved_len = tsp8.apply_2opt(keys[0], max_passes=2)
    assert improved_len <= lengths[0] + 1e-9
    assert tsp8.is_feasible(improved_keys)


def test_tsplib_parser_and_fallback(tmp_path: Path) -> None:
    coords = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 0.0]])
    sample = tmp_path / "mini.tsp"
    write_tsplib_file(sample, name="mini", coords=coords, comment="unit test")
    parsed = parse_tsplib_file(sample)
    assert parsed["dimension"] == 3
    assert np.allclose(parsed["coords"], coords)

    # Fallback loader writes clearly labeled synthetic file when missing
    tsp_fb = TSPProblem.from_tsplib(
        "eil51", data_dir=tmp_path, allow_download=False, max_nfe=20
    )
    assert tsp_fb.dim == 51
    assert tsp_fb.metadata["source"] == "synthetic_fallback"
    assert tsp_fb.known_optimum is None
    assert (tmp_path / "eil51.tsp").exists()


def test_build_problem_factory() -> None:
    p = build_problem({"name": "sp", "type": "sphere", "dim": 6, "target_error": 1.0}, max_nfe=10)
    assert isinstance(p, SphereProblem)
    assert p.max_nfe == 10
    assert p.target_fitness == 1.0
