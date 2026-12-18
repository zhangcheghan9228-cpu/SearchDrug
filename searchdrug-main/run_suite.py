"""Multi-task benchmark suite runner for reproducing all paper tables.

Available suites:
- main_28     : All 28 ZINC500 tasks (6 single + 8 multi x loose/strict) comparing AgentDrug+ vs SearchDrug
- iso_compute : 4 representative hard tasks under strict B_max=9 budget (AgentDrug+ T=3/T=9, BoN, RAG-BoN, SearchDrug)
- ablations   : 5 leave-one-out component ablations + Zero-DB ablation on the 4 hard tasks
- bioactivity : 4 nonlinear TDC bioactivity tasks (DRD2+ & JNK3+, loose/strict) comparing AgentDrug+ vs SearchDrug
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tqdm

from config import SearchConfig, SearchResult
from data import (
    BIOACTIVITY_TASKS,
    HARD_DIAGNOSTIC_TASKS,
    MULTI_TASKS,
    SINGLE_TASKS,
    load_retrieval_db,
    load_task_samples,
    parse_task_path,
)
from llm_client import LocalLLMClient, OpenAICompatibleLLMClient
from metrics import save_outputs
from prompts import build_task_instruction
from run import seed_everything
from search import build_runner


def build_suite_jobs(suite: str, base_cfg: SearchConfig) -> list[tuple[str, str, int, SearchConfig]]:
    """Return list of (variant_label, task_path, hit_thres, cfg)."""
    jobs: list[tuple[str, str, int, SearchConfig]] = []
    all_28 = [(t, th) for th in (0, 1) for t in (SINGLE_TASKS + MULTI_TASKS)]
    bio_4 = [(t, th) for th in (0, 1) for t in BIOACTIVITY_TASKS]

    if suite == "main_28":
        for task_path, th in all_28:
            jobs.append(("AgentDrug+", task_path, th, replace(base_cfg, method="agentdrug_plus", hit_thres=th, max_rounds=3)))
            jobs.append(("SearchDrug", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, max_rounds=3, beam_width=3)))
    elif suite == "iso_compute":
        for task_path, th in HARD_DIAGNOSTIC_TASKS:
            jobs.append(("AgentDrug+_T3", task_path, th, replace(base_cfg, method="agentdrug_plus", hit_thres=th, max_rounds=3)))
            jobs.append(("AgentDrug+_T9", task_path, th, replace(base_cfg, method="agentdrug_plus", hit_thres=th, max_rounds=9)))
            jobs.append(("BoN_N9", task_path, th, replace(base_cfg, method="bon", hit_thres=th, best_of_n_samples=9)))
            jobs.append(("RAG_BoN_N9", task_path, th, replace(base_cfg, method="rag_bon", hit_thres=th, best_of_n_samples=9)))
            jobs.append(("SearchDrug", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, max_rounds=3, beam_width=3)))
    elif suite == "ablations":
        for task_path, th in HARD_DIAGNOSTIC_TASKS:
            jobs.append(("SearchDrug_Full", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th)))
            jobs.append(("Abl_NoLocal", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, enable_local_branch=False)))
            jobs.append(("Abl_NoRelay", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, enable_frontier_relay=False)))
            jobs.append(("Abl_NoGate", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, enable_safety_gate=False)))
            jobs.append(("Abl_BankES", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, banking_mode="early_stop")))
            jobs.append(("Abl_BankDisc", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, banking_mode="discard")))
            jobs.append(("Abl_ZeroDB", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, disable_retrieval=True)))
    elif suite == "bioactivity":
        for task_path, th in bio_4:
            jobs.append(("AgentDrug+", task_path, th, replace(base_cfg, method="agentdrug_plus", hit_thres=th, max_rounds=3)))
            jobs.append(("SearchDrug", task_path, th, replace(base_cfg, method="searchdrug", hit_thres=th, max_rounds=3, beam_width=3)))
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return jobs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full SearchDrug benchmark suites.")
    p.add_argument("--suite", type=str, required=True, choices=["main_28", "iso_compute", "ablations", "bioactivity"])
    p.add_argument("--llm", type=str, default="qwen2.5-3b")
    p.add_argument("--model-path", type=str, default="")
    p.add_argument("--dataset-root", type=str, default="../dataset")
    p.add_argument("--sample-limit", type=int, default=None)
    p.add_argument("--api-base", type=str, default="")
    p.add_argument("--api-model", type=str, default="")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-root", type=str, default="outputs")
    p.add_argument("--dry-run", action="store_true", help="Print scheduled jobs without executing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = (Path(__file__).resolve().parent / dataset_root).resolve()

    base_cfg = SearchConfig(
        llm_name=args.llm,
        dataset_root=str(dataset_root),
        sample_limit=args.sample_limit,
        seed=args.seed,
        output_root=args.output_root,
    )
    jobs = build_suite_jobs(args.suite, base_cfg)
    print(f"[SUITE] {args.suite} | model={args.llm} | total_jobs={len(jobs)}")
    if args.dry_run:
        for i, (variant, tp, th, _) in enumerate(jobs, 1):
            print(f"  {i:2d}. {variant:16s} | {tp:28s} | thres={th}")
        return

    use_api = bool(args.api_base.strip())
    if use_api:
        llm = OpenAICompatibleLLMClient(base_cfg, api_base=args.api_base.strip(), api_model=args.api_model.strip() or args.llm)
        workers = max(1, int(args.workers))
    else:
        llm = LocalLLMClient(base_cfg, model_path_override=args.model_path or None)
        workers = 1

    db_cache: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    suite_dir = Path(__file__).resolve().parent / args.output_root / args.llm / f"suite_{args.suite}"

    for idx, (variant, task_path, th, cfg) in enumerate(jobs, 1):
        _, task_group, task_name = parse_task_path(task_path)
        run_dir = suite_dir / f"{variant}_{task_group}_{task_name}_t{th}"
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            print(f"[{idx}/{len(jobs)}] Resume cached: {run_dir.name}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            records.append({"variant": variant, "task_path": task_path, "hit_thres": th, "summary": summary})
            continue

        seed_everything(cfg.seed)
        if task_path not in db_cache:
            db_cache[task_path] = load_retrieval_db(cfg.dataset_root, task_path, db_size=cfg.db_size)
        samples = load_task_samples(cfg.dataset_root, task_path, sample_limit=cfg.sample_limit, seed=cfg.seed)
        instr = build_task_instruction(task_name, task_group, th)
        runner = build_runner(llm=llm, db=db_cache[task_path], config=cfg)

        t0 = time.perf_counter()
        if workers == 1:
            results = [
                runner.run_molecule(s["sample_id"], s["smiles"], task_name, task_group, instr, th, s["input_props"])
                for s in tqdm.tqdm(samples, desc=f"[{idx}/{len(jobs)}] {variant} {task_name} t={th}")
            ]
        else:
            ordered: list[SearchResult | None] = [None] * len(samples)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        runner.run_molecule, s["sample_id"], s["smiles"], task_name, task_group, instr, th, s["input_props"]
                    ): i
                    for i, s in enumerate(samples)
                }
                for fut in tqdm.tqdm(as_completed(futs), total=len(samples), desc=f"[{idx}/{len(jobs)}] {variant} {task_name}"):
                    ordered[futs[fut]] = fut.result()
            results = [r for r in ordered if r is not None]

        elapsed = time.perf_counter() - t0
        summary = save_outputs(run_dir, results, cfg, task_path, elapsed)
        records.append({"variant": variant, "task_path": task_path, "hit_thres": th, "summary": summary})

    # Print macro average summary by variant
    print(f"\n=== Suite Summary: {args.suite} ({args.llm}) ===")
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_variant.setdefault(rec["variant"], []).append(rec["summary"]["metrics_corrected"])
    for variant, ms in by_variant.items():
        print(
            f"  {variant:16s} (n={len(ms):2d}) | "
            f"Hit={np.mean([m['Hit'] for m in ms]):5.2f}% | "
            f"Hit@0.5={np.mean([m['Hit@0.5'] for m in ms]):5.2f}% | "
            f"FTS={np.mean([m['Morgan-FTS'] for m in ms]):5.2f} | "
            f"Valid={np.mean([m['Validity'] for m in ms]):6.2f}% | "
            f"Calls={np.mean([m['avg_edit_calls'] for m in ms]):4.2f}"
        )


if __name__ == "__main__":
    main()
