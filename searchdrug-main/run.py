"""Command-line interface for running SearchDrug, AgentDrug+, BoN, or RAG-BoN on a single task.

Examples:
  # Run SearchDrug on a multi-property task with local HuggingFace bf16 model
  python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b

  # Run the optimized single-trajectory baseline (AgentDrug+)
  python run.py --method agentdrug_plus --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b

  # Run against a local vLLM OpenAI-compatible server (e.g., 2x GPU Llama-3.1-70B)
  python run.py --method searchdrug --task ZINC500/single/DRD2+ --hit-thres 1 --llm llama-3.1-70b \
      --api-base http://127.0.0.1:8000/v1 --api-model llama-3.1-70b --workers 48
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import tqdm

from config import SearchConfig, SearchResult
from data import load_retrieval_db, load_task_samples, parse_task_path
from llm_client import LocalLLMClient, OpenAICompatibleLLMClient
from metrics import save_outputs
from prompts import build_task_instruction
from search import build_runner


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SearchDrug: Verifier-Guided Best-First Tree Search for Molecular Editing")
    p.add_argument("--method", type=str, default="searchdrug", choices=["searchdrug", "agentdrug_plus", "bon", "rag_bon"])
    p.add_argument("--task", type=str, default="ZINC500/multi/LogP+TPSA+")
    p.add_argument("--hit-thres", type=int, default=0, choices=[0, 1], help="0=loose, 1=strict")
    p.add_argument("--llm", type=str, default="qwen2.5-3b")
    p.add_argument("--model-path", type=str, default="", help="Optional local HuggingFace checkpoint directory")
    p.add_argument("--dataset-root", type=str, default="../dataset")
    p.add_argument("--sample-limit", type=int, default=None, help="Optional cap for quick smoke tests")
    p.add_argument("--max-rounds", type=int, default=3, help="Outer rounds T (SearchDrug & AgentDrug+)")
    p.add_argument("--max-inner-retries", type=int, default=2, help="Inner retries per round (AgentDrug+)")
    p.add_argument("--beam-width", type=int, default=3, help="Heterogeneous branches K per round (SearchDrug)")
    p.add_argument("--best-of-n", type=int, default=9, help="Rollout budget N (BoN & RAG-BoN)")
    p.add_argument("--relay-min-sim", type=float, default=0.60, help="Tanimoto safety gate tau_relay")
    p.add_argument("--no-local-branch", action="store_true", help="Ablation: disable Slot 2 reference-free local branch")
    p.add_argument("--no-frontier-relay", action="store_true", help="Ablation: disable multi-hop Open Frontier relay")
    p.add_argument("--no-safety-gate", action="store_true", help="Ablation: disable tau_relay & net-gain gate")
    p.add_argument("--banking-mode", type=str, default="bank_and_upgrade", choices=["bank_and_upgrade", "early_stop", "discard"])
    p.add_argument("--disable-retrieval", action="store_true", help="Zero-DB ablation: disable 10K reference retrieval")
    p.add_argument("--api-base", type=str, default="", help="Optional OpenAI-compatible vLLM base URL")
    p.add_argument("--api-model", type=str, default="", help="Served model name for --api-base")
    p.add_argument("--workers", type=int, default=1, help="Concurrent HTTP workers when using --api-base")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-root", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dataset_root_path = Path(args.dataset_root)
    if not dataset_root_path.is_absolute():
        dataset_root_path = (Path(__file__).resolve().parent / dataset_root_path).resolve()

    cfg = SearchConfig(
        method=args.method,
        llm_name=args.llm,
        dataset_root=str(dataset_root_path),
        hit_thres=args.hit_thres,
        sample_limit=args.sample_limit,
        max_rounds=args.max_rounds,
        max_inner_retries=args.max_inner_retries,
        beam_width=args.beam_width,
        best_of_n_samples=args.best_of_n,
        relay_min_sim=args.relay_min_sim,
        enable_local_branch=not args.no_local_branch,
        enable_frontier_relay=not args.no_frontier_relay,
        enable_safety_gate=not args.no_safety_gate,
        banking_mode=args.banking_mode,
        disable_retrieval=args.disable_retrieval,
        seed=args.seed,
        output_root=args.output_root,
    )

    use_api = bool(args.api_base.strip())
    if use_api:
        llm = OpenAICompatibleLLMClient(cfg, api_base=args.api_base.strip(), api_model=args.api_model.strip() or args.llm)
        workers = max(1, int(args.workers))
    else:
        llm = LocalLLMClient(cfg, model_path_override=args.model_path or None)
        workers = 1

    seed_everything(cfg.seed)
    _, task_group, task_name = parse_task_path(args.task)
    instruction = build_task_instruction(task_name, task_group, cfg.hit_thres)
    samples = load_task_samples(cfg.dataset_root, args.task, sample_limit=cfg.sample_limit, seed=cfg.seed)
    db = load_retrieval_db(cfg.dataset_root, args.task, db_size=cfg.db_size)

    runner = build_runner(llm=llm, db=db, config=cfg)
    t0 = time.perf_counter()

    if workers == 1:
        results: list[SearchResult] = [
            runner.run_molecule(
                sample_id=s["sample_id"],
                input_smiles=s["smiles"],
                task_name=task_name,
                task_group=task_group,
                task_instruction=instruction,
                hit_thres=cfg.hit_thres,
                input_props=s["input_props"],
            )
            for s in tqdm.tqdm(samples, desc=f"{cfg.method} | {args.task} (t={cfg.hit_thres})")
        ]
    else:
        ordered: list[SearchResult | None] = [None] * len(samples)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    runner.run_molecule,
                    s["sample_id"], s["smiles"], task_name, task_group, instruction, cfg.hit_thres, s["input_props"],
                ): i
                for i, s in enumerate(samples)
            }
            for fut in tqdm.tqdm(as_completed(futs), total=len(samples), desc=f"{cfg.method} | {args.task} (w={workers})"):
                ordered[futs[fut]] = fut.result()
        results = [r for r in ordered if r is not None]

    elapsed = time.perf_counter() - t0
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(__file__).resolve().parent
        / cfg.output_root
        / cfg.llm_name
        / f"{cfg.method}_{task_group}_{task_name}_t{cfg.hit_thres}_{ts}"
    )
    summary = save_outputs(out_dir, results, cfg, args.task, elapsed)

    c = summary["metrics_corrected"]
    o = summary["metrics_original"]
    print(f"\n[DONE] {cfg.method} | {args.task} (thres={cfg.hit_thres}) | {elapsed:.1f}s")
    print(
        f"  Corrected -> Hit={c['Hit']}% | Hit@0.5={c['Hit@0.5']}% | "
        f"FTS={c['Morgan-FTS']} | Valid={c['Validity']}% | Calls={c['avg_edit_calls']}"
    )
    print(f"  Original  -> Hit={o['Hit']}% | Hit@0.5={o['Hit@0.5']}% | FTS={o['Morgan-FTS']} | Valid={o['Validity']}%")
    print(f"  Saved to  -> {out_dir}")


if __name__ == "__main__":
    main()
