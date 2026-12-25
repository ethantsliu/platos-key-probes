#!/usr/bin/env python3
"""Multi-GPU parallel orchestrator for Plato's Key Probes (designed for 8x AMD MI355X or any N-GPU node)."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from platos_probes.data_facts import DEFAULT_FACTS_PATH
from platos_probes.exp_extract import extract_for_model
from platos_probes.exp_facts import eval_factual_transfer_for_recipient
from platos_probes.exp_icl_verbs import eval_icl_verbs_for_recipient
from platos_probes.exp_working_mem import eval_working_memory_for_recipient
from platos_probes.models import MODEL_NAMES, MODELS, load_model
from platos_probes.summarize import summarize_results

log = logging.getLogger("platos_probes")


def _run_worker(args: argparse.Namespace) -> None:
    """Single-GPU worker invoked as a subprocess with CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES pinned."""
    spec = MODELS[args.recipient]
    donors = [MODELS[m] for m in args.models.split(",")]
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    log.info("[Worker %s | %s] Loading %s on %s...", args.stage, spec.name, spec.hf_id, device)
    model, tok = load_model(spec, device=device)
    if args.stage == "extract":
        extract_for_model(
            model, tok, spec, cache_dir,
            facts_path=Path(args.facts), device=device,
            batch_size=args.batch_size, max_facts=args.max_facts, seed=args.seed,
        )
    elif args.stage == "exp0":
        eval_factual_transfer_for_recipient(
            model, tok, spec, donors, cache_dir, results_dir,
            facts_path=Path(args.facts), device=device,
            batch_size=args.batch_size, seed=args.seed,
        )
    elif args.stage == "exp1":
        eval_working_memory_for_recipient(
            model, tok, spec, donors, cache_dir, results_dir,
            facts_path=Path(args.facts), device=device,
            batch_size=args.batch_size, seed=args.seed,
        )
    elif args.stage == "exp2":
        eval_icl_verbs_for_recipient(
            model, tok, spec, donors, cache_dir, results_dir,
            facts_path=Path(args.facts), device=device,
            batch_size=args.batch_size, seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown stage {args.stage!r}")
    log.info("[Worker %s | %s] Finished in %.1fs", args.stage, spec.name, time.time() - t0)


def _dispatch_jobs(
    jobs: list[tuple[str, str]],
    n_gpus: int,
    base_cmd: list[str],
    log_dir: Path,
) -> None:
    """Run (stage, model_name) jobs across available GPUs using a dynamic GPU pool."""
    log_dir.mkdir(parents=True, exist_ok=True)
    gpu_q: Queue[int] = Queue()
    for g in range(max(1, n_gpus)):
        gpu_q.put(g)

    def _run_one(stage: str, model_name: str) -> tuple[str, str, int, float]:
        gpu_id = gpu_q.get()
        t0 = time.time()
        try:
            env = os.environ.copy()
            if n_gpus > 0:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["HIP_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [*base_cmd, "--worker", "--stage", stage, "--recipient", model_name]
            log_path = log_dir / f"{stage}__{model_name}.log"
            log.info("Launching [%s | %s] on GPU %d -> %s", stage, model_name, gpu_id, log_path)
            with open(log_path, "w", encoding="utf-8") as fh:
                proc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
            return stage, model_name, proc.returncode, time.time() - t0
        finally:
            gpu_q.put(gpu_id)

    failures: list[tuple[str, str, int]] = []
    with ThreadPoolExecutor(max_workers=max(1, n_gpus)) as pool:
        futs = [pool.submit(_run_one, st, m) for st, m in jobs]
        for fut in as_completed(futs):
            stage, m, rc, dt = fut.result()
            if rc != 0:
                log.error("FAILED [%s | %s] rc=%d (%.1fs) — check %s/%s__%s.log", stage, m, rc, dt, log_dir, stage, m)
                failures.append((stage, m, rc))
            else:
                log.info("DONE   [%s | %s] in %.1fs", stage, m, dt)
    if failures:
        raise RuntimeError(f"Worker failures: {failures}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_NAMES), help="Comma-separated model keys")
    ap.add_argument("--cache-dir", default=str(ROOT / "cache"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--facts", default=str(DEFAULT_FACTS_PATH))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-facts", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--stages", default="exp0,exp1,exp2", help="Comma-separated eval stages")
    ap.add_argument("--n-gpus", type=int, default=None)
    # Internal worker flags
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--stage", default=None)
    ap.add_argument("--recipient", default=None)
    args = ap.parse_args()

    if args.worker:
        _run_worker(args)
        return

    t_start = time.time()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    n_gpus = args.n_gpus if args.n_gpus is not None else torch.cuda.device_count()
    log.info("Orchestrator starting | models=%s | detected GPUs=%d", models, n_gpus)

    base_cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--models", ",".join(models),
        "--cache-dir", args.cache_dir,
        "--results-dir", args.results_dir,
        "--facts", args.facts,
        "--batch-size", str(args.batch_size),
        "--seed", str(args.seed),
    ]
    if args.max_facts is not None:
        base_cmd += ["--max-facts", str(args.max_facts)]

    log_dir = Path(args.results_dir) / "logs"

    # Stage 1: Extract all models in parallel (1 model per GPU)
    if not args.skip_extract:
        extract_jobs = [("extract", m) for m in models]
        _dispatch_jobs(extract_jobs, n_gpus=n_gpus, base_cmd=base_cmd, log_dir=log_dir)

    # Stage 2: Run all (stage, recipient) evaluation jobs across all available GPUs
    eval_stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    eval_jobs = [(st, m) for st in eval_stages for m in models]
    if eval_jobs:
        _dispatch_jobs(eval_jobs, n_gpus=n_gpus, base_cmd=base_cmd, log_dir=log_dir)

    summary = summarize_results(Path(args.results_dir))
    elapsed = (time.time() - t_start) / 60.0
    log.info("ALL DONE in %.2f minutes! Summary written to %s/summary.json", elapsed, args.results_dir)
    print("\n=== SUMMARY ===")
    print(summary)


if __name__ == "__main__":
    main()
