"""Unit tests for all 5 optimization algorithms, Qiskit 1.x/2.x APIs, reproducibility, and ablations."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.algorithms import (
    APIQIGA,
    ClassicalGA,
    GeneralHQGA,
    IslandCGA,
    StandardQIGA,
)
from src.algorithms.hqga_qiskit import _statevector_marginal_probs, build_nisq_noise_model
from src.problems import KnapsackProblem, RastriginProblem, SphereProblem, TSPProblem


def test_reproducibility_all_algorithms() -> None:
    factories = [
        lambda s: ClassicalGA(pop_size=12, max_generations=6, seed=s),
        lambda s: IslandCGA(pop_size=12, max_generations=6, num_islands=3, migration_interval=2, seed=s),
        lambda s: StandardQIGA(pop_size=12, max_generations=6, seed=s),
        lambda s: GeneralHQGA(pop_size=12, max_generations=5, mode="ideal", seed=s),
        lambda s: GeneralHQGA(pop_size=8, max_generations=4, mode="noisy", shots=128, seed=s),
        lambda s: APIQIGA(pop_size=12, max_generations=6, num_universes=3, seed=s),
    ]
    for make_opt in factories:
        p1 = SphereProblem(dim=4)
        p2 = SphereProblem(dim=4)
        r1 = make_opt(42).run(p1)
        r2 = make_opt(42).run(p2)
        assert np.isclose(r1.best_fitness, r2.best_fitness, atol=1e-12)
        assert np.allclose(r1.convergence_history, r2.convergence_history, atol=1e-12)
        assert np.allclose(r1.best_solution, r2.best_solution, atol=1e-12)


def test_hqga_qiskit_zero_deprecation_warnings_and_metrics() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        # Ideal mode
        prob_ideal = SphereProblem(dim=4)
        res_ideal = GeneralHQGA(pop_size=8, max_generations=4, mode="ideal", seed=7).run(prob_ideal)

        # Noisy mode (including thermal relaxation option)
        prob_noisy = KnapsackProblem(dim=6, instance_seed=1001)
        res_noisy = GeneralHQGA(
            pop_size=8,
            max_generations=4,
            mode="noisy",
            shots=128,
            include_thermal_relaxation=True,
            seed=7,
        ).run(prob_noisy)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) == 0, f"Unexpected deprecation warnings: {[str(w.message) for w in dep_warnings]}"

    assert res_ideal.metadata["noise_enabled"] is False
    assert res_ideal.metadata["circuit_depth"] > 0
    assert res_ideal.metadata["two_qubit_gate_count"] > 0

    assert res_noisy.metadata["noise_enabled"] is True
    assert res_noisy.metadata["circuit_depth"] > 0
    assert res_noisy.metadata["two_qubit_gate_count"] > 0
    assert res_noisy.is_feasible


def test_statevector_marginal_probability_exactness() -> None:
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.library import SaveStatevector

    thetas = np.array([0.2, 0.7, 1.1, 1.4], dtype=np.float64)
    qc = QuantumCircuit(len(thetas))
    for j, th in enumerate(thetas):
        qc.ry(2.0 * th, j)
    qc.append(SaveStatevector(len(thetas)), range(len(thetas)))

    sim = AerSimulator(method="statevector")
    sv = sim.run(qc).result().get_statevector(0)
    probs = _statevector_marginal_probs(sv, len(thetas))
    expected = np.sin(thetas) ** 2
    assert np.allclose(probs, expected, atol=1e-10)


def test_nisq_noise_model_construction() -> None:
    nm = build_nisq_noise_model(include_thermal_relaxation=True)
    assert "cx" in nm.noise_instructions
    assert "ry" in nm.noise_instructions


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"use_adaptive_interference": False},
        {"interference_enabled": False},
        {"use_phase_partner_selection": False},
        {"use_dynamic_rotation": False},
        {"use_anti_stagnation_reset": False},
    ],
)
def test_api_qiga_ablation_variants(flags: dict) -> None:
    prob = RastriginProblem(dim=6, target_error=50.0)
    opt = APIQIGA(pop_size=16, max_generations=10, num_universes=4, seed=3, **flags)
    res = opt.run(prob)
    assert res.total_nfe == 160
    assert res.is_feasible
    assert np.isfinite(res.best_fitness)
    assert len(res.convergence_history) == 10
    for k, v in flags.items():
        assert res.metadata["ablation_flags"][k] is v


def test_tsp_optional_2opt_runs_cleanly() -> None:
    tsp = TSPProblem.from_random_euclidean(dim=8, instance_seed=2001, use_2opt_budget=1)
    res = APIQIGA(pop_size=12, max_generations=6, num_universes=3, seed=1).run(tsp)
    assert res.total_nfe == 72
    assert res.is_feasible
    assert tsp.known_optimum is not None
    assert res.best_fitness >= tsp.known_optimum - 1e-9


def test_runner_checkpoint_resume_and_corrupt_recovery(tmp_path) -> None:
    from src.experiments.runner import ExperimentRunner

    cfg = {
        "experiment": {
            "name": "ckpt_test",
            "tier": "tier1",
            "output_dir": str(tmp_path / "out"),
            "seeds": [0, 1],
            "n_jobs": 1,
        },
        "budget": {"pop_size": 8, "max_generations": 3},
        "algorithms": [{"name": "CGA", "type": "cga", "params": {}}],
        "problems": [{"name": "sphere_4d", "type": "sphere", "dim": 4, "target_error": 5.0}],
    }
    runner1 = ExperimentRunner(config=cfg, resume=True)
    df1, _ = runner1.run(show_progress=False)
    assert len(df1) == 2
    assert (runner1.output_dir / "progress.jsonl").exists()

    # Corrupt one checkpoint and verify resume re-runs only the corrupted seed
    bad_ckpt = runner1.ckpt_dir / "sphere_4d__CGA__seed1.json"
    bad_ckpt.write_text("{corrupt json", encoding="utf-8")

    runner2 = ExperimentRunner(config=cfg, resume=True)
    df2, _ = runner2.run(show_progress=False)
    assert len(df2) == 2
    assert np.allclose(df1["best_fitness"].to_numpy(), df2["best_fitness"].to_numpy())
