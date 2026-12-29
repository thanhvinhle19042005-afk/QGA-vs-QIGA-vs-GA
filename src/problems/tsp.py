"""Traveling Salesman Problem (TSP) with Random-Key encoding, Held-Karp DP, and TSPLIB parser."""

from __future__ import annotations

import logging
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from .base import BaseProblem

logger = logging.getLogger(__name__)

KNOWN_TSPLIB_OPTIMA: dict[str, float] = {
    "eil51": 426.0,
    "berlin52": 7542.0,
    "st70": 675.0,
}

KNOWN_TSPLIB_DIMS: dict[str, int] = {
    "eil51": 51,
    "berlin52": 52,
    "st70": 70,
}

TSPLIB_MIRROR_URLS: dict[str, list[str]] = {
    "eil51": [
        "https://raw.githubusercontent.com/mastqe/tsplib/master/eil51.tsp",
    ],
    "berlin52": [
        "https://raw.githubusercontent.com/mastqe/tsplib/master/berlin52.tsp",
    ],
    "st70": [
        "https://raw.githubusercontent.com/mastqe/tsplib/master/st70.tsp",
    ],
}


def parse_tsplib_file(filepath: str | Path) -> dict[str, Any]:
    """Parse a standard TSPLIB .tsp file supporting EUC_2D NODE_COORD_SECTION."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"TSPLIB file not found: {path}")

    header: dict[str, str] = {}
    coords: list[tuple[float, float]] = []
    in_coord_section = False

    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper == "EOF":
                break
            if upper == "NODE_COORD_SECTION":
                in_coord_section = True
                continue
            if not in_coord_section:
                if ":" in line:
                    key, val = line.split(":", 1)
                    header[key.strip().upper()] = val.strip()
            else:
                parts = line.split()
                if len(parts) >= 3:
                    coords.append((float(parts[1]), float(parts[2])))

    edge_type = header.get("EDGE_WEIGHT_TYPE", "EUC_2D").upper()
    if edge_type != "EUC_2D":
        raise ValueError(f"Only EUC_2D TSPLIB instances are supported, got {edge_type!r}.")

    coords_arr = np.asarray(coords, dtype=np.float64)
    dim = int(header.get("DIMENSION", len(coords_arr)))
    if len(coords_arr) != dim:
        raise ValueError(
            f"TSPLIB dimension mismatch in {path}: header={dim}, parsed={len(coords_arr)}."
        )

    return {
        "name": header.get("NAME", path.stem),
        "comment": header.get("COMMENT", ""),
        "dimension": dim,
        "edge_weight_type": edge_type,
        "coords": coords_arr,
    }


def write_tsplib_file(
    filepath: str | Path,
    name: str,
    coords: np.ndarray,
    comment: str = "",
) -> Path:
    """Write 2D coordinates in valid TSPLIB EUC_2D format."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"NAME : {name}\n")
        if comment:
            f.write(f"COMMENT : {comment}\n")
        f.write("TYPE : TSP\n")
        f.write(f"DIMENSION : {len(coords)}\n")
        f.write("EDGE_WEIGHT_TYPE : EUC_2D\n")
        f.write("NODE_COORD_SECTION\n")
        for idx, (x, y) in enumerate(coords, start=1):
            f.write(f"{idx} {x:.6f} {y:.6f}\n")
        f.write("EOF\n")
    return path


def _compute_distance_matrix(coords: np.ndarray, tsplib_nint: bool = False) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    if tsplib_nint:
        dist = np.floor(dist + 0.5)
    np.fill_diagonal(dist, 0.0)
    return dist


class TSPProblem(BaseProblem):
    """Symmetric Euclidean TSP using Random-Key encoding (1 city = 1 qubit).

    Given a key vector k in [0, 1]^n, the decoded Hamiltonian tour is
    `tour = np.argsort(k, kind='mergesort')`, guaranteeing 100% feasible tours
    with strictly n variables/qubits.
    """

    def __init__(
        self,
        coords: np.ndarray,
        name: str | None = None,
        max_nfe: int | None = None,
        tsplib_nint: bool = False,
        known_optimum: float | None = None,
        use_2opt_budget: int = 0,
        target_gap_ratio: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.coords = np.asarray(coords, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] != 2:
            raise ValueError(f"coords must have shape (n, 2), got {self.coords.shape}.")
        dim = int(self.coords.shape[0])
        self.tsplib_nint = bool(tsplib_nint)
        self.use_2opt_budget = int(use_2opt_budget)
        self.dist_matrix = _compute_distance_matrix(self.coords, tsplib_nint=self.tsplib_nint)

        meta = dict(metadata) if metadata is not None else {}
        meta["tsplib_nint"] = self.tsplib_nint
        meta["use_2opt_budget"] = self.use_2opt_budget

        if known_optimum is None and dim <= 12:
            known_optimum = self.solve_held_karp()
            meta["optimum_method"] = "held_karp_exact_dp"

        target_fitness: float | None = None
        if target_gap_ratio is not None and known_optimum is not None:
            target_fitness = float(known_optimum) * (1.0 + float(target_gap_ratio))

        super().__init__(
            name=name or f"tsp_{dim}",
            dim=dim,
            encoding_type="random_key",
            max_nfe=max_nfe,
            known_optimum=known_optimum,
            known_raw_optimum=known_optimum,
            target_fitness=target_fitness,
            metadata=meta,
        )

    @classmethod
    def from_random_euclidean(
        cls,
        dim: int,
        instance_seed: int = 42,
        max_nfe: int | None = None,
        use_2opt_budget: int = 0,
        target_gap_ratio: float | None = None,
        name: str | None = None,
    ) -> "TSPProblem":
        """Create a deterministic seeded 2D Euclidean TSP instance in [0, 100]^2."""
        rng = np.random.default_rng(int(instance_seed))
        coords = rng.uniform(0.0, 100.0, size=(dim, 2))
        return cls(
            coords=coords,
            name=name or f"tsp_{dim}",
            max_nfe=max_nfe,
            tsplib_nint=False,
            known_optimum=None,
            use_2opt_budget=use_2opt_budget,
            target_gap_ratio=target_gap_ratio,
            metadata={"source": "synthetic_euclidean", "instance_seed": int(instance_seed)},
        )

    @classmethod
    def from_tsplib(
        cls,
        tsplib_name: str,
        data_dir: str | Path = "data/tsplib",
        max_nfe: int | None = None,
        use_2opt_budget: int = 0,
        target_gap_ratio: float | None = None,
        allow_download: bool = False,
        name: str | None = None,
    ) -> "TSPProblem":
        """Load a TSPLIB EUC_2D instance from cache, optional download, or seeded fallback."""
        key = tsplib_name.lower()
        data_path = Path(data_dir)
        filepath = data_path / f"{key}.tsp"

        if not filepath.exists() and allow_download and key in TSPLIB_MIRROR_URLS:
            data_path.mkdir(parents=True, exist_ok=True)
            for url in TSPLIB_MIRROR_URLS[key]:
                try:
                    with urllib.request.urlopen(url, timeout=10) as resp:
                        content = resp.read().decode("utf-8")
                    if "NODE_COORD_SECTION" in content:
                        filepath.write_text(content, encoding="utf-8")
                        logger.info("Downloaded TSPLIB instance '%s' from %s", key, url)
                        break
                except Exception as exc:  # pragma: no cover - network optional
                    logger.warning("Failed to download TSPLIB '%s' from %s: %s", key, url, exc)

        if not filepath.exists():
            dim = KNOWN_TSPLIB_DIMS.get(key)
            if dim is None:
                raise FileNotFoundError(
                    f"Unknown TSPLIB instance '{tsplib_name}' and file '{filepath}' not found."
                )
            fallback_seed = 9000 + dim
            rng = np.random.default_rng(fallback_seed)
            scale = 1000.0 if key == "berlin52" else 100.0
            coords = np.round(rng.uniform(0.0, scale, size=(dim, 2)), 2)
            write_tsplib_file(
                filepath=filepath,
                name=key,
                coords=coords,
                comment=(
                    f"SYNTHETIC_FALLBACK deterministic seeded instance (seed={fallback_seed}); "
                    f"replace with official TSPLIB {key}.tsp for standard coordinates."
                ),
            )
            logger.warning(
                "Using clearly labeled SYNTHETIC_FALLBACK coordinates for '%s' at %s.",
                key,
                filepath,
            )

        parsed = parse_tsplib_file(filepath)
        is_fallback = "SYNTHETIC_FALLBACK" in parsed["comment"].upper()
        known_opt = None if is_fallback else KNOWN_TSPLIB_OPTIMA.get(key)
        meta: dict[str, Any] = {
            "tsplib_name": key,
            "filepath": str(filepath),
            "source": "synthetic_fallback" if is_fallback else "tsplib_standard",
            "comment": parsed["comment"],
        }
        if key in KNOWN_TSPLIB_OPTIMA:
            meta["standard_tsplib_optimum_reference"] = KNOWN_TSPLIB_OPTIMA[key]

        return cls(
            coords=parsed["coords"],
            name=name or f"tsp_{key}",
            max_nfe=max_nfe,
            tsplib_nint=True,
            known_optimum=known_opt,
            use_2opt_budget=use_2opt_budget,
            target_gap_ratio=target_gap_ratio,
            metadata=meta,
        )

    def solve_held_karp(self) -> float:
        """Exact TSP optimal tour length via Held-Karp dynamic programming (for n <= 12)."""
        n = int(self.coords.shape[0])
        if n <= 1:
            return 0.0
        if n == 2:
            return float(self.dist_matrix[0, 1] + self.dist_matrix[1, 0])
        if n > 14:
            raise ValueError(f"Held-Karp DP is only intended for n <= 14, got n={n}.")

        m = n - 1  # Cities 1..n-1 indexed by bits 0..m-1
        num_masks = 1 << m
        inf = math.inf
        dp = np.full((num_masks, m), inf, dtype=np.float64)
        D = self.dist_matrix

        for j in range(m):
            dp[1 << j, j] = D[0, j + 1]

        for mask in range(1, num_masks):
            # Find bits present in mask
            row = dp[mask]
            if not np.any(np.isfinite(row)):
                continue
            rem = (~mask) & (num_masks - 1)
            sub = rem
            while sub:
                low_bit = sub & -sub
                nxt = low_bit.bit_length() - 1
                next_mask = mask | low_bit
                cand = float(np.min(row + D[1:, nxt + 1]))
                if cand < dp[next_mask, nxt]:
                    dp[next_mask, nxt] = cand
                sub ^= low_bit

        full_mask = num_masks - 1
        return float(np.min(dp[full_mask] + D[1:, 0]))

    @staticmethod
    def decode_tour(keys: np.ndarray) -> np.ndarray:
        """Decode continuous random keys k in [0, 1]^n into a Hamiltonian tour."""
        return np.argsort(np.asarray(keys, dtype=np.float64), kind="mergesort")

    @staticmethod
    def encode_tour_to_keys(tour: np.ndarray) -> np.ndarray:
        """Encode a permutation tour back to canonical random keys in (0, 1)."""
        tour_arr = np.asarray(tour, dtype=np.int64)
        n = len(tour_arr)
        keys = np.empty(n, dtype=np.float64)
        keys[tour_arr] = (np.arange(n, dtype=np.float64) + 0.5) / n
        return keys

    def tour_length(self, tour: np.ndarray) -> float:
        """Compute closed Hamiltonian tour length without incrementing NFE."""
        t = np.asarray(tour, dtype=np.int64)
        nxt = np.roll(t, -1)
        return float(np.sum(self.dist_matrix[t, nxt]))

    def apply_2opt(self, keys: np.ndarray, max_passes: int | None = None) -> tuple[np.ndarray, float]:
        """Optional uniform 2-opt local refinement on a random-key candidate.

        Returns `(improved_keys, improved_length)` without mutating NFE directly.
        """
        passes = self.use_2opt_budget if max_passes is None else int(max_passes)
        tour = self.decode_tour(keys).copy()
        n = len(tour)
        D = self.dist_matrix

        for _ in range(max(0, passes)):
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    delta = (D[a, c] + D[b, d]) - (D[a, b] + D[c, d])
                    if delta < -1e-12:
                        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                        b = tour[(i + 1) % n]
                        improved = True
            if not improved:
                break

        return self.encode_tour_to_keys(tour), self.tour_length(tour)

    def decode_unit(self, u: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)

    def _evaluate_single(self, candidate: np.ndarray) -> tuple[float, np.ndarray]:
        keys = np.clip(candidate, 0.0, 1.0)
        tour = self.decode_tour(keys)
        return self.tour_length(tour), keys

    def _evaluate_batch(self, candidates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K = np.clip(candidates, 0.0, 1.0)
        tours = np.argsort(K, axis=1, kind="mergesort")
        nxt = np.roll(tours, -1, axis=1)
        lengths = np.sum(self.dist_matrix[tours, nxt], axis=1)
        return lengths, K

    def is_feasible(self, candidate: np.ndarray) -> bool:
        arr = np.asarray(candidate, dtype=np.float64)
        if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
            return False
        tour = self.decode_tour(arr)
        return bool(len(tour) == self.dim and np.array_equal(np.sort(tour), np.arange(self.dim)))
