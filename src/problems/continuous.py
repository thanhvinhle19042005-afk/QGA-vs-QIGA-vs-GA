"""Continuous benchmark functions with shifted non-zero optima and unified unit-cube decoding."""

from __future__ import annotations

import zlib

import numpy as np

from .base import BaseProblem


def _deterministic_shift_seed(name: str, dim: int) -> int:
    """Stable cross-process deterministic seed derived from problem name and dimension."""
    return int(zlib.crc32(f"{name}:{dim}".encode("utf-8")) & 0xFFFFFFFF)


class ContinuousProblem(BaseProblem):
    """Base class for shifted box-constrained continuous minimization benchmarks.

    Each problem instance uses a deterministic non-zero shift vector `shift`
    sampled with `|shift_j| in [0.1*(u-l), 0.3*(u-l)]` so the global optimum
    `x* = shift` is strictly away from the domain center `0.0`, eliminating
    artificial center-bias while preserving `known_optimum = 0.0` at `x - shift`.
    """

    def __init__(
        self,
        name: str,
        dim: int,
        lower: float,
        upper: float,
        max_nfe: int | None = None,
        target_error: float | None = None,
        shift: np.ndarray | None = None,
        shift_seed: int | None = None,
    ) -> None:
        self.lower: float = float(lower)
        self.upper: float = float(upper)
        self.bounds_low = np.full(dim, self.lower, dtype=np.float64)
        self.bounds_high = np.full(dim, self.upper, dtype=np.float64)

        resolved_seed = (
            int(shift_seed) if shift_seed is not None else _deterministic_shift_seed(name, dim)
        )
        self.shift_seed: int = resolved_seed

        if shift is not None:
            shift_arr = np.asarray(shift, dtype=np.float64)
            if shift_arr.shape != (dim,):
                raise ValueError(f"shift must have shape ({dim},), got {shift_arr.shape}.")
            self.shift = shift_arr.copy()
        else:
            span = self.upper - self.lower
            rng = np.random.default_rng(self.shift_seed)
            magnitudes = rng.uniform(0.1 * span, 0.3 * span, size=dim)
            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)
            self.shift = signs * magnitudes

        super().__init__(
            name=name,
            dim=dim,
            encoding_type="continuous",
            max_nfe=max_nfe,
            known_optimum=0.0,
            known_raw_optimum=0.0,
            target_fitness=float(target_error) if target_error is not None else None,
            metadata={
                "lower": self.lower,
                "upper": self.upper,
                "shift_seed": self.shift_seed,
                "shift": [float(v) for v in self.shift],
            },
        )

    def decode_unit(self, u: np.ndarray) -> np.ndarray:
        """Map qubit probability p in [0, 1] linearly to x = l + (u - l) * p."""
        p = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        return self.lower + (self.upper - self.lower) * p

    def encode_to_unit(self, x: np.ndarray) -> np.ndarray:
        """Inverse map from [lower, upper]^d to [0, 1]^d."""
        arr = np.asarray(x, dtype=np.float64)
        return np.clip((arr - self.lower) / (self.upper - self.lower), 0.0, 1.0)

    def is_feasible(self, candidate: np.ndarray) -> bool:
        arr = np.asarray(candidate, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
            return False
        tol = 1e-9
        return bool(np.all(arr >= self.lower - tol) and np.all(arr <= self.upper + tol))

    def _clip(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x, self.lower, self.upper)


class SphereProblem(ContinuousProblem):
    """Shifted Sphere function: f(x) = sum((x_j - shift_j)^2) on [-5.12, 5.12]^d."""

    def __init__(
        self,
        dim: int,
        max_nfe: int | None = None,
        target_error: float | None = None,
        name: str | None = None,
        shift: np.ndarray | None = None,
        shift_seed: int | None = None,
    ) -> None:
        super().__init__(
            name=name or f"sphere_{dim}d",
            dim=dim,
            lower=-5.12,
            upper=5.12,
            max_nfe=max_nfe,
            target_error=target_error,
            shift=shift,
            shift_seed=shift_seed,
        )

    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        x = self._clip(candidate)
        z = x - self.shift
        return float(np.dot(z, z)), x

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._clip(candidates)
        Z = X - self.shift[None, :]
        return np.sum(Z * Z, axis=1), X


class RastriginProblem(ContinuousProblem):
    """Shifted Rastrigin function: f(x) = 10d + sum(z_j^2 - 10 cos(2 pi z_j)), z = x - shift."""

    def __init__(
        self,
        dim: int,
        max_nfe: int | None = None,
        target_error: float | None = None,
        name: str | None = None,
        shift: np.ndarray | None = None,
        shift_seed: int | None = None,
    ) -> None:
        super().__init__(
            name=name or f"rastrigin_{dim}d",
            dim=dim,
            lower=-5.12,
            upper=5.12,
            max_nfe=max_nfe,
            target_error=target_error,
            shift=shift,
            shift_seed=shift_seed,
        )

    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        x = self._clip(candidate)
        z = x - self.shift
        val = 10.0 * self.dim + float(np.sum(z * z - 10.0 * np.cos(2.0 * np.pi * z)))
        return val, x

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._clip(candidates)
        Z = X - self.shift[None, :]
        vals = 10.0 * self.dim + np.sum(Z * Z - 10.0 * np.cos(2.0 * np.pi * Z), axis=1)
        return vals, X


class SalomonProblem(ContinuousProblem):
    """Shifted Salomon function: f(x) = 1 - cos(2 pi ||z||_2) + 0.1 ||z||_2, z = x - shift."""

    def __init__(
        self,
        dim: int,
        max_nfe: int | None = None,
        target_error: float | None = None,
        name: str | None = None,
        shift: np.ndarray | None = None,
        shift_seed: int | None = None,
    ) -> None:
        super().__init__(
            name=name or f"salomon_{dim}d",
            dim=dim,
            lower=-100.0,
            upper=100.0,
            max_nfe=max_nfe,
            target_error=target_error,
            shift=shift,
            shift_seed=shift_seed,
        )

    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        x = self._clip(candidate)
        z = x - self.shift
        norm = float(np.sqrt(np.dot(z, z)))
        val = 1.0 - float(np.cos(2.0 * np.pi * norm)) + 0.1 * norm
        return val, x

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._clip(candidates)
        Z = X - self.shift[None, :]
        norms = np.sqrt(np.sum(Z * Z, axis=1))
        vals = 1.0 - np.cos(2.0 * np.pi * norms) + 0.1 * norms
        return vals, X
