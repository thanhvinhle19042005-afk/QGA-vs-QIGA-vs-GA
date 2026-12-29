"""General Hybrid Quantum Genetic Algorithm (HQGA) on Qiskit 1.x/2.x + Qiskit Aer."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveStatevector
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)

from src.problems.base import BaseProblem

from .base import BaseOptimizer, compute_population_diversity
from .cga import _apply_elitism, _tournament_select_indices


def build_nisq_noise_model(
    p1_depol: float = 1e-3,
    p2_depol: float = 1e-2,
    p_readout: float = 1.5e-2,
    include_thermal_relaxation: bool = False,
    t1_us: float = 100.0,
    t2_us: float = 80.0,
    gate_time_1q_ns: float = 50.0,
    gate_time_2q_ns: float = 300.0,
) -> NoiseModel:
    """Construct a realistic NISQ Aer NoiseModel using modern qiskit_aer.noise APIs."""
    noise_model = NoiseModel()

    err_1q = depolarizing_error(p1_depol, 1)
    err_2q = depolarizing_error(p2_depol, 2)

    if include_thermal_relaxation:
        t1 = t1_us * 1e3  # ns
        t2 = min(t2_us * 1e3, 2.0 * t1)
        th_1q = thermal_relaxation_error(t1, t2, gate_time_1q_ns)
        th_2q = thermal_relaxation_error(t1, t2, gate_time_2q_ns).tensor(
            thermal_relaxation_error(t1, t2, gate_time_2q_ns)
        )
        err_1q = err_1q.compose(th_1q)
        err_2q = err_2q.compose(th_2q)

    noise_model.add_all_qubit_quantum_error(err_1q, ["h", "ry", "rx", "rz", "x", "y", "z", "sx"])
    noise_model.add_all_qubit_quantum_error(err_2q, ["cx"])

    ro_err = ReadoutError([[1.0 - p_readout, p_readout], [p_readout, 1.0 - p_readout]])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def _statevector_marginal_probs(statevector: np.ndarray, num_qubits: int) -> np.ndarray:
    """Compute exact marginal P(|1>_j) for each qubit j (Qiskit little-endian ordering)."""
    probs = np.abs(np.asarray(statevector, dtype=np.complex128)) ** 2
    p_one = np.empty(num_qubits, dtype=np.float64)
    for j in range(num_qubits):
        p_one[j] = probs.reshape(-1, 2, 1 << j)[:, 1, :].sum()
    return np.clip(p_one, 0.0, 1.0)


def _sample_bitstring_from_statevector(
    statevector: np.ndarray,
    num_qubits: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a computational-basis bitstring from exact statevector probabilities."""
    probs = np.abs(np.asarray(statevector, dtype=np.complex128)) ** 2
    total = float(np.sum(probs))
    if total > 0.0:
        probs = probs / total
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, rng.random()))
    bits = np.array([(idx >> j) & 1 for j in range(num_qubits)], dtype=np.float64)
    return bits


def _counts_to_marginal_probs(counts: dict[str, int], num_qubits: int) -> np.ndarray:
    """Compute empirical marginal P(|1>_j) from Qiskit Aer shot counts."""
    total = float(sum(counts.values()))
    p_one = np.zeros(num_qubits, dtype=np.float64)
    if total <= 0.0:
        return np.full(num_qubits, 0.5, dtype=np.float64)
    for bitstr, cnt in counts.items():
        clean = bitstr.replace(" ", "")
        # Qiskit count strings are big-endian: index (L - 1 - j) is qubit j
        for j in range(num_qubits):
            if clean[num_qubits - 1 - j] == "1":
                p_one[j] += cnt
    return np.clip(p_one / total, 0.0, 1.0)


def _sample_bitstring_from_counts(
    counts: dict[str, int],
    num_qubits: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one bitstring from empirical shot counts."""
    keys = list(counts.keys())
    weights = np.array([counts[k] for k in keys], dtype=np.float64)
    probs = weights / np.sum(weights)
    chosen = keys[int(rng.choice(len(keys), p=probs))].replace(" ", "")
    return np.array([1.0 if chosen[num_qubits - 1 - j] == "1" else 0.0 for j in range(num_qubits)], dtype=np.float64)


class GeneralHQGA(BaseOptimizer):
    """Gate-based Hybrid Quantum Genetic Algorithm on Qiskit Aer (Ideal & Noisy modes).

    Uses 1 variable = 1 qubit, shallow NISQ-friendly parameterized circuits transpiled
    once per topology, and batched `AerSimulator.run(circuits)` execution per generation.
    """

    def __init__(
        self,
        pop_size: int = 20,
        max_generations: int = 100,
        seed: int = 0,
        mode: Literal["ideal", "noisy"] = "ideal",
        shots: int = 1024,
        crossover_prob: float = 0.8,
        mutation_prob: float = 0.15,
        mutation_sigma: float = 0.15,
        tournament_k: int = 3,
        elitism: int = 2,
        eps_theta: float = 0.02,
        entangle_angle_start: float = 0.25 * np.pi,
        entangle_angle_end: float = 0.05 * np.pi,
        include_thermal_relaxation: bool = False,
        name: str | None = None,
    ) -> None:
        if mode not in ("ideal", "noisy"):
            raise ValueError(f"mode must be 'ideal' or 'noisy', got {mode!r}.")
        default_name = f"GeneralHQGA_{mode}"
        super().__init__(
            pop_size=pop_size,
            max_generations=max_generations,
            seed=seed,
            name=name or default_name,
        )
        self.mode: Literal["ideal", "noisy"] = mode
        self.shots = int(shots)
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob)
        self.mutation_sigma = float(mutation_sigma)
        self.tournament_k = int(tournament_k)
        self.elitism = int(elitism)
        self.eps_theta = float(eps_theta)
        self.entangle_angle_start = float(entangle_angle_start)
        self.entangle_angle_end = float(entangle_angle_end)
        self.include_thermal_relaxation = bool(include_thermal_relaxation)

    def _build_simulator(self) -> AerSimulator:
        if self.mode == "ideal":
            return AerSimulator(method="statevector")
        noise_model = build_nisq_noise_model(
            p1_depol=1e-3,
            p2_depol=1e-2,
            p_readout=1.5e-2,
            include_thermal_relaxation=self.include_thermal_relaxation,
        )
        return AerSimulator(noise_model=noise_model)

    def _build_template_circuit(
        self,
        num_qubits: int,
        use_hadamard_init: bool,
        entangle: bool,
    ) -> tuple[QuantumCircuit, ParameterVector, ParameterVector, Parameter | None]:
        """Build a shallow NISQ-friendly parameterized circuit template."""
        init_params = ParameterVector("a", num_qubits)
        mut_params = ParameterVector("m", num_qubits)
        ent_param: Parameter | None = Parameter("e") if (entangle and num_qubits >= 2) else None

        qc = QuantumCircuit(num_qubits, num_qubits if self.mode == "noisy" else 0)

        # 1. Initialization / Angle Encoding
        if use_hadamard_init:
            for j in range(num_qubits):
                qc.h(j)
                qc.ry(init_params[j], j)
        else:
            for j in range(num_qubits):
                qc.ry(2.0 * init_params[j], j)

        # 2. Shallow Ring-Entanglement Controlled-Ry Layer: cry(ent_angle, j, (j+1)%L)
        # Decomposes into 2 CX gates per cry upon transpilation, preserving genuine 2-qubit
        # entanglement without scrambling off-center marginal probabilities back to 0.5.
        if entangle and num_qubits >= 2 and ent_param is not None:
            if num_qubits == 2:
                qc.cry(ent_param, 0, 1)
            else:
                for j in range(0, num_qubits - 1, 2):
                    qc.cry(ent_param, j, j + 1)
                for j in range(1, num_qubits, 2):
                    qc.cry(ent_param, j, (j + 1) % num_qubits)
                if num_qubits % 2 == 1:
                    qc.cry(ent_param, num_qubits - 1, 0)

        # 3. Quantum Mutation Layer: R_y(delta_j)
        for j in range(num_qubits):
            qc.ry(mut_params[j], j)

        if self.mode == "ideal":
            qc.append(SaveStatevector(num_qubits), range(num_qubits))
        else:
            qc.measure(range(num_qubits), range(num_qubits))

        return qc, init_params, mut_params, ent_param

    @staticmethod
    def _circuit_metrics(qc: QuantumCircuit) -> tuple[int, int]:
        ops = qc.count_ops()
        two_q = int(ops.get("cx", 0)) + 2 * int(ops.get("cry", 0))
        return int(qc.depth()), two_q

    def _run_circuit_batch(
        self,
        simulator: AerSimulator,
        circuits: list[QuantumCircuit],
        num_qubits: int,
        encoding_type: str,
        sim_seed: int,
    ) -> np.ndarray:
        """Execute a generation's circuits in one batched simulator.run call."""
        if self.mode == "ideal":
            job = simulator.run(circuits, seed_simulator=sim_seed)
            res = job.result()
            obs = np.empty((len(circuits), num_qubits), dtype=np.float64)
            for idx in range(len(circuits)):
                sv = res.get_statevector(idx)
                if encoding_type == "binary":
                    obs[idx] = _sample_bitstring_from_statevector(sv, num_qubits, self.rng)
                else:
                    obs[idx] = _statevector_marginal_probs(sv, num_qubits)
            return obs

        job = simulator.run(circuits, shots=self.shots, seed_simulator=sim_seed)
        res = job.result()
        obs = np.empty((len(circuits), num_qubits), dtype=np.float64)
        for idx in range(len(circuits)):
            counts = res.get_counts(idx)
            if encoding_type == "binary":
                obs[idx] = _sample_bitstring_from_counts(counts, num_qubits, self.rng)
            else:
                obs[idx] = _counts_to_marginal_probs(counts, num_qubits)
        return obs

    def _optimize(
        self, problem: BaseProblem
    ) -> tuple[list[float], list[int], list[float], int | None, dict[str, Any]]:
        L = problem.dim
        N = self.pop_size
        theta_min = self.eps_theta
        theta_max = 0.5 * np.pi - self.eps_theta

        simulator = self._build_simulator()

        # Build and transpile templates ONCE per circuit topology using explicit 1q+CX basis
        # so every controlled-Ry (cry) decomposes into 2 CX gates in both ideal and noisy modes.
        tpl_init_raw, p_init_a, p_init_m, _ = self._build_template_circuit(
            L, use_hadamard_init=True, entangle=False
        )
        tpl_plain_raw, p_plain_a, p_plain_m, _ = self._build_template_circuit(
            L, use_hadamard_init=False, entangle=False
        )
        tpl_ent_raw, p_ent_a, p_ent_m, p_ent_e = self._build_template_circuit(
            L, use_hadamard_init=False, entangle=True
        )

        # Decompose cry -> 2 CX + single-qubit rotations before transpiling on AerSimulator
        # so both ideal & noisy modes run with native CX gates and zero transpiler warnings.
        tpl_init = transpile(tpl_init_raw, simulator, optimization_level=1)
        tpl_plain = transpile(tpl_plain_raw, simulator, optimization_level=1)
        tpl_ent = transpile(
            tpl_ent_raw.decompose(gates_to_decompose=["cry"]),
            simulator,
            optimization_level=1,
        )

        depth_init, cx_init = self._circuit_metrics(tpl_init)
        depth_plain, cx_plain = self._circuit_metrics(tpl_plain)
        depth_ent, cx_ent = self._circuit_metrics(tpl_ent)

        depths_logged: list[int] = []
        cx_logged: list[int] = []

        # Generation 0: H + random Bloch-sphere R_y perturbation
        init_angles = self.rng.uniform(-0.45 * np.pi, 0.45 * np.pi, size=(N, L))
        init_mut = np.zeros((N, L), dtype=np.float64)
        gen0_circuits = [
            tpl_init.assign_parameters(
                {p_init_a: init_angles[i], p_init_m: init_mut[i]}, inplace=False
            )
            for i in range(N)
        ]
        depths_logged.extend([depth_init] * N)
        cx_logged.extend([cx_init] * N)

        sim_seed = int(self.rng.integers(0, 2**31 - 1))
        obs = self._run_circuit_batch(simulator, gen0_circuits, L, problem.encoding_type, sim_seed)
        self._sample_rss()

        nfe_before = problem.nfe
        fitnesses = problem.evaluate_unit_batch(obs)
        nfe_to_target = self._check_nfe_to_target(problem, fitnesses, nfe_before, None)

        # Store parent angle representations in [theta_min, theta_max]
        if problem.encoding_type == "binary":
            parent_angles = np.clip(0.25 * np.pi + 0.5 * init_angles, theta_min, theta_max)
        else:
            parent_angles = np.clip(np.arcsin(np.sqrt(np.clip(obs, 0.0, 1.0))), theta_min, theta_max)

        best_idx = int(np.argmin(fitnesses))
        best_unit, best_fit = self._maybe_apply_tsp_2opt(problem, obs[best_idx], float(fitnesses[best_idx]))
        if best_fit < fitnesses[best_idx]:
            fitnesses[best_idx] = best_fit
            parent_angles[best_idx] = np.clip(
                np.arcsin(np.sqrt(np.clip(best_unit, 0.0, 1.0))), theta_min, theta_max
            )

        conv_hist: list[float] = [float(problem.best_fitness)]
        nfe_hist: list[int] = [int(problem.nfe)]
        div_hist: list[float] = [compute_population_diversity(obs)]

        for gen in range(1, self.max_generations):
            # Decay mutation sigma and controlled-Ry entanglement angle smoothly over generations
            progress = float(gen) / float(max(1, self.max_generations - 1))
            sigma_t = self.mutation_sigma * (1.0 - 0.5 * (gen / max(1, self.max_generations)))
            ent_angle = self.entangle_angle_start + (
                self.entangle_angle_end - self.entangle_angle_start
            ) * progress
            parent_idx = _tournament_select_indices(
                fitnesses, num_select=N + (N % 2), k=self.tournament_k, rng=self.rng
            )

            offspring_angles = np.empty((N, L), dtype=np.float64)
            entangle_flags = np.zeros(N, dtype=bool)
            for i in range(0, N, 2):
                pa = parent_angles[parent_idx[i]]
                pb = parent_angles[parent_idx[i + 1]]
                if self.rng.random() < self.crossover_prob:
                    w = self.rng.uniform(0.2, 0.8, size=L)
                    offspring_angles[i] = w * pa + (1.0 - w) * pb
                    entangle_flags[i] = True
                    if i + 1 < N:
                        offspring_angles[i + 1] = (1.0 - w) * pa + w * pb
                        entangle_flags[i + 1] = True
                else:
                    offspring_angles[i] = pa
                    if i + 1 < N:
                        offspring_angles[i + 1] = pb

            offspring_angles = np.clip(offspring_angles, theta_min, theta_max)

            # Quantum mutation angles delta_j ~ N(0, sigma_t^2) with prob mutation_prob
            mut_mask = self.rng.random((N, L)) < self.mutation_prob
            mut_angles = np.where(mut_mask, self.rng.normal(0.0, sigma_t, size=(N, L)), 0.0)

            circuits: list[QuantumCircuit] = []
            for i in range(N):
                if entangle_flags[i]:
                    bind_map: dict[Any, Any] = {
                        p_ent_a: offspring_angles[i],
                        p_ent_m: mut_angles[i],
                    }
                    if p_ent_e is not None:
                        bind_map[p_ent_e] = ent_angle
                    circuits.append(tpl_ent.assign_parameters(bind_map, inplace=False))
                    depths_logged.append(depth_ent)
                    cx_logged.append(cx_ent)
                else:
                    circuits.append(
                        tpl_plain.assign_parameters(
                            {p_plain_a: offspring_angles[i], p_plain_m: mut_angles[i]}, inplace=False
                        )
                    )
                    depths_logged.append(depth_plain)
                    cx_logged.append(cx_plain)

            sim_seed = int(self.rng.integers(0, 2**31 - 1))
            obs = self._run_circuit_batch(simulator, circuits, L, problem.encoding_type, sim_seed)
            self._sample_rss()

            nfe_before = problem.nfe
            off_fit = problem.evaluate_unit_batch(obs)
            nfe_to_target = self._check_nfe_to_target(problem, off_fit, nfe_before, nfe_to_target)

            # Effective offspring angles after quantum gate evolution
            if problem.encoding_type == "binary":
                eff_angles = np.clip(offspring_angles + 0.5 * mut_angles, theta_min, theta_max)
            else:
                eff_angles = np.clip(np.arcsin(np.sqrt(np.clip(obs, 0.0, 1.0))), theta_min, theta_max)

            parent_angles, fitnesses = _apply_elitism(
                parent_angles, fitnesses, eff_angles, off_fit, self.elitism
            )

            best_idx = int(np.argmin(fitnesses))
            if problem.encoding_type == "random_key":
                cand_keys = np.sin(parent_angles[best_idx]) ** 2
                new_keys, new_fit = self._maybe_apply_tsp_2opt(problem, cand_keys, float(fitnesses[best_idx]))
                if new_fit < fitnesses[best_idx]:
                    fitnesses[best_idx] = new_fit
                    parent_angles[best_idx] = np.clip(
                        np.arcsin(np.sqrt(np.clip(new_keys, 0.0, 1.0))), theta_min, theta_max
                    )

            conv_hist.append(float(problem.best_fitness))
            nfe_hist.append(int(problem.nfe))
            div_hist.append(compute_population_diversity(obs))

        avg_depth = float(np.mean(depths_logged)) if depths_logged else 0.0
        avg_cx = float(np.mean(cx_logged)) if cx_logged else 0.0

        return (
            conv_hist,
            nfe_hist,
            div_hist,
            nfe_to_target,
            {
                "mode": self.mode,
                "noise_enabled": self.mode == "noisy",
                "shots": self.shots if self.mode == "noisy" else None,
                "circuit_depth": avg_depth,
                "two_qubit_gate_count": avg_cx,
                "cnot_count": avg_cx,
                "num_qubits": L,
            },
        )
