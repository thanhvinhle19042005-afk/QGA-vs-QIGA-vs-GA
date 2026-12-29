"""Unified experiment runner with checkpointing, multiprocessing, and memory/time profiling."""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import yaml
from tqdm import tqdm

from src.algorithms import build_optimizer
from src.problems import build_problem

logger = logging.getLogger(__name__)


def _atomic_write_json(path: Path, payload: Any, indent: int | None = None) -> None:
    """Atomically write JSON with flush + fsync so power loss never leaves partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=indent)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_file, path)


def _load_valid_checkpoint(ckpt: Path) -> dict[str, Any] | None:
    """Load and validate an existing per-run checkpoint; return None if missing or corrupt."""
    if not ckpt.exists():
        return None
    try:
        with ckpt.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if (
            isinstance(data, dict)
            and isinstance(data.get("summary"), dict)
            and isinstance(data.get("history"), dict)
            and isinstance(data.get("metadata"), dict)
            and all(k in data["summary"] for k in ("problem", "algorithm", "seed", "total_nfe"))
        ):
            return data
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        logger.warning("Ignoring corrupt checkpoint %s (%s); will re-run.", ckpt, exc)
    try:
        ckpt.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def _append_progress_jsonl(progress_file: Path, summary: dict[str, Any]) -> None:
    """Append one completed run summary to progress.jsonl and fsync immediately."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    with progress_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load an experiment YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _should_run_algorithm(alg_cfg: dict[str, Any], prob_cfg: dict[str, Any]) -> bool:
    dim = int(prob_cfg["dim"])
    if "max_dim" in alg_cfg and dim > int(alg_cfg["max_dim"]):
        return False
    if "only_dims" in alg_cfg and dim not in [int(d) for d in alg_cfg["only_dims"]]:
        return False
    if "only_problems" in alg_cfg and prob_cfg["name"] not in alg_cfg["only_problems"]:
        return False
    return True


def _checkpoint_path(ckpt_dir: Path, prob_name: str, alg_name: str, seed: int) -> Path:
    safe_prob = prob_name.replace("/", "_").replace(" ", "_")
    safe_alg = alg_name.replace("/", "_").replace(" ", "_")
    return ckpt_dir / f"{safe_prob}__{safe_alg}__seed{seed}.json"


def _execute_single_task(task: dict[str, Any]) -> dict[str, Any]:
    """Worker-safe top-level function executing one (problem, algorithm, seed) run."""
    prob_cfg = task["prob_cfg"]
    alg_cfg = task["alg_cfg"]
    seed = int(task["seed"])
    pop_size = int(task["pop_size"])
    max_generations = int(task["max_generations"])
    exp_name = str(task["exp_name"])
    tier = str(task["tier"])
    ckpt_file = Path(task["ckpt_file"])

    max_nfe = pop_size * max_generations
    problem = build_problem(prob_cfg, max_nfe=max_nfe)
    optimizer = build_optimizer(
        alg_cfg=alg_cfg,
        pop_size=pop_size,
        max_generations=max_generations,
        seed=seed,
    )
    res = optimizer.run(problem)

    record: dict[str, Any] = {
        "summary": {
            "experiment": exp_name,
            "tier": tier,
            "problem": problem.name,
            "problem_type": prob_cfg["type"],
            "encoding_type": problem.encoding_type,
            "dim": int(problem.dim),
            "algorithm": res.algorithm,
            "seed": int(seed),
            "best_fitness": float(res.best_fitness),
            "best_raw_objective": float(res.best_raw_objective),
            "known_optimum": (
                float(problem.known_optimum) if problem.known_optimum is not None else None
            ),
            "known_raw_optimum": (
                float(problem.known_raw_optimum) if problem.known_raw_optimum is not None else None
            ),
            "target_fitness": (
                float(problem.target_fitness) if problem.target_fitness is not None else None
            ),
            "optimality_error": float(res.optimality_error),
            "total_nfe": int(res.total_nfe),
            "nfe_to_target": int(res.nfe_to_target) if res.nfe_to_target is not None else None,
            "wall_time_sec": float(res.wall_time_sec),
            "peak_memory_mb": float(res.peak_memory_mb),
            "is_feasible": bool(res.is_feasible),
            "circuit_depth": res.metadata.get("circuit_depth"),
            "two_qubit_gate_count": res.metadata.get("two_qubit_gate_count"),
            "noise_enabled": res.metadata.get("noise_enabled"),
            "problem_source": problem.metadata.get("source", "analytical"),
        },
        "history": {
            "problem": problem.name,
            "problem_type": prob_cfg["type"],
            "algorithm": res.algorithm,
            "seed": int(seed),
            "known_optimum": (
                float(problem.known_optimum) if problem.known_optimum is not None else None
            ),
            "known_raw_optimum": (
                float(problem.known_raw_optimum) if problem.known_raw_optimum is not None else None
            ),
            "convergence_history": res.convergence_history,
            "nfe_history": res.nfe_history,
            "diversity_history": res.diversity_history,
        },
        "metadata": {
            "optimizer": res.metadata,
            "problem": problem.metadata,
        },
    }

    # Durable atomic checkpoint write (flush + fsync + atomic replace)
    _atomic_write_json(ckpt_file, record)
    return record


class ExperimentRunner:
    """Runs benchmark suites with strict Equal-NFE, checkpoint/resume, and parallel execution."""

    def __init__(
        self,
        config: dict[str, Any],
        output_dir: str | Path | None = None,
        n_jobs: int | None = None,
        resume: bool = True,
    ) -> None:
        self.config = config
        exp_cfg = config["experiment"]
        self.exp_name: str = str(exp_cfg["name"])
        self.tier: str = str(exp_cfg.get("tier", "tier1"))
        self.output_dir = Path(output_dir or exp_cfg["output_dir"])
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.n_jobs: int = int(n_jobs if n_jobs is not None else exp_cfg.get("n_jobs", 1))
        self.resume = bool(resume)

    def _build_tasks(self) -> list[dict[str, Any]]:
        seeds = [int(s) for s in self.config["experiment"]["seeds"]]
        budget = self.config["budget"]
        pop_size = int(budget["pop_size"])
        max_generations = int(budget["max_generations"])

        tasks: list[dict[str, Any]] = []
        for prob_cfg in self.config["problems"]:
            for alg_cfg in self.config["algorithms"]:
                if not _should_run_algorithm(alg_cfg, prob_cfg):
                    continue
                for seed in seeds:
                    ckpt_file = _checkpoint_path(
                        self.ckpt_dir, prob_cfg["name"], alg_cfg["name"], seed
                    )
                    tasks.append(
                        {
                            "exp_name": self.exp_name,
                            "tier": self.tier,
                            "prob_cfg": prob_cfg,
                            "alg_cfg": alg_cfg,
                            "seed": seed,
                            "pop_size": pop_size,
                            "max_generations": max_generations,
                            "ckpt_file": str(ckpt_file),
                        }
                    )
        return tasks

    def run(self, show_progress: bool = True) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Execute all configured benchmark runs and save consolidated CSV/JSON outputs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Clean up any stale temporary files left by a previous interrupted run
        for stale_tmp in self.ckpt_dir.glob("*.tmp"):
            try:
                stale_tmp.unlink(missing_ok=True)
            except OSError:
                pass

        progress_file = self.output_dir / "progress.jsonl"
        if not self.resume and progress_file.exists():
            try:
                progress_file.unlink(missing_ok=True)
            except OSError:
                pass

        all_tasks = self._build_tasks()
        records: list[dict[str, Any]] = []
        pending_tasks: list[dict[str, Any]] = []

        for task in all_tasks:
            ckpt = Path(task["ckpt_file"])
            loaded = _load_valid_checkpoint(ckpt) if self.resume else None
            if loaded is not None:
                records.append(loaded)
            else:
                pending_tasks.append(task)

        t0 = time.perf_counter()
        if pending_tasks:
            if self.n_jobs <= 1:
                iterator = tqdm(
                    pending_tasks,
                    desc=f"[{self.exp_name}]",
                    disable=not show_progress,
                )
                for task in iterator:
                    rec = _execute_single_task(task)
                    _append_progress_jsonl(progress_file, rec["summary"])
                    records.append(rec)
            else:
                with ProcessPoolExecutor(max_workers=self.n_jobs) as pool:
                    futures = [pool.submit(_execute_single_task, task) for task in pending_tasks]
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"[{self.exp_name} x{self.n_jobs}]",
                        disable=not show_progress,
                    ):
                        rec = fut.result()
                        _append_progress_jsonl(progress_file, rec["summary"])
                        records.append(rec)
        elapsed = time.perf_counter() - t0

        # Deterministic ordering
        records.sort(
            key=lambda r: (
                r["summary"]["problem"],
                r["summary"]["algorithm"],
                int(r["summary"]["seed"]),
            )
        )

        df = pd.DataFrame([r["summary"] for r in records])
        histories = [r["history"] for r in records]

        runs_csv = self.output_dir / "runs.csv"
        tmp_csv = runs_csv.with_name(f"{runs_csv.name}.{os.getpid()}.tmp")
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, runs_csv)

        histories_json = self.output_dir / "histories.json"
        _atomic_write_json(histories_json, histories)

        problem_sources = {}
        for r in records:
            p = r["summary"]["problem"]
            if p not in problem_sources:
                problem_sources[p] = {
                    "source": r["summary"]["problem_source"],
                    "metadata": r["metadata"]["problem"],
                }

        meta = {
            "experiment": self.exp_name,
            "tier": self.tier,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": float(elapsed),
            "total_runs": len(records),
            "resumed_runs": len(all_tasks) - len(pending_tasks),
            "executed_runs": len(pending_tasks),
            "system": {
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                "numpy_version": np.__version__,
            },
            "problem_sources": problem_sources,
            "config": self.config,
        }
        _atomic_write_json(self.output_dir / "metadata.json", meta, indent=2)

        return df, histories
