"""Optimization algorithms package and factory."""

from .api_qiga import APIQIGA
from .base import (
    BaseOptimizer,
    OptimizationResult,
    compute_observation_sigma,
    compute_population_diversity,
    compute_quantum_entropy,
    compute_universe_diversity,
    observe_qubits,
)
from .cga import ClassicalGA, IslandCGA
from .hqga_qiskit import GeneralHQGA, build_nisq_noise_model
from .qiga import StandardQIGA


def build_optimizer(
    alg_cfg: dict,
    pop_size: int,
    max_generations: int,
    seed: int,
) -> BaseOptimizer:
    """Factory function to construct an optimizer from YAML config."""
    alg_type = alg_cfg["type"].lower()
    name = alg_cfg.get("name", alg_type)
    params = dict(alg_cfg.get("params", {}))

    if alg_type == "cga":
        return ClassicalGA(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name,
            **params,
        )
    if alg_type == "island_cga":
        return IslandCGA(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name,
            **params,
        )
    if alg_type == "qiga":
        return StandardQIGA(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name,
            **params,
        )
    if alg_type == "hqga":
        return GeneralHQGA(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name,
            **params,
        )
    if alg_type == "api_qiga":
        return APIQIGA(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name,
            **params,
        )
    raise ValueError(f"Unsupported algorithm type: {alg_type!r}")


__all__ = [
    "BaseOptimizer",
    "OptimizationResult",
    "ClassicalGA",
    "IslandCGA",
    "StandardQIGA",
    "GeneralHQGA",
    "APIQIGA",
    "build_nisq_noise_model",
    "build_optimizer",
    "observe_qubits",
    "compute_observation_sigma",
    "compute_population_diversity",
    "compute_quantum_entropy",
    "compute_universe_diversity",
]
