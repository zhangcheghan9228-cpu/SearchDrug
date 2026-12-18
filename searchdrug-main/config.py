"""Core configuration and data structures for SearchDrug and baselines.

Supports all formal methods reported in the paper:
- searchdrug     : Verifier-Guided Best-First Tree Search (default, T=3, K=3, B_max=9)
- agentdrug_plus : Bug-fixed, hygiene-enhanced single-trajectory linear baseline (AgentDrug+)
- bon            : Parallel Best-of-N sampling without retrieval (N=9)
- rag_bon        : Retrieval-augmented parallel Best-of-N sampling (N=9)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class SearchConfig:
    """Unified configuration for SearchDrug, AgentDrug+, and Best-of-N baselines."""

    # --- Method Selection ---
    method: Literal["searchdrug", "agentdrug_plus", "bon", "rag_bon"] = "searchdrug"

    # --- Backbone & Decoding ---
    llm_name: str = "qwen2.5-3b"
    n_gpus: int = 1
    max_new_tokens: int = 128
    do_sample: bool = False                  # Greedy decoding on Slot 0 / first attempt
    temperature: float = 1.0                 # Used only when do_sample=True
    retry_temperature: float = 0.7           # Mild stochastic sampling for exploration / recovery
    retry_repetition_penalty: float = 1.1    # Suppresses SMILES bracket / fragment loops
    seed: int = 0

    # --- Dataset & Retrieval ---
    dataset_root: str = "../dataset"
    hit_thres: int = 0                       # 0 = loose, 1 = strict
    db_size: int = 10000                     # Reference retrieval library size (random_state=42)
    sample_limit: int | None = None          # None = standard 100 test molecules per task

    # --- SearchDrug Tree Search Hyperparameters (default: T=3, K=3, B_max=9) ---
    max_rounds: int = 3                      # Outer rounds T (also used by AgentDrug+)
    max_inner_retries: int = 2               # Inner syntax/duplicate retries for AgentDrug+
    beam_width: int = 3                      # Heterogeneous branches K per round in SearchDrug
    best_of_n_samples: int = 9               # Rollout cap N for BoN / RAG-BoN
    best_of_n_early_stop_hit05: bool = True  # Stop early once Hit@0.5 is achieved
    relay_min_sim: float = 0.60              # Tanimoto safety margin tau_relay for Open Frontier
    lambda_sim: float = 0.80                 # Similarity weight lambda in Key(m)
    ref_topk: int = 1                        # Newly retrieved deduplicated references per round
    max_display_failed: int = 3              # Max recent failed molecules shown in SearchDrug prompts
    enable_dup_guard: bool = True            # Canonical isomeric SMILES deduplication guard

    # --- Leave-One-Out Ablation Switches (all enabled by default for full SearchDrug) ---
    enable_local_branch: bool = True         # Slot 2 reference-free scaffold-preserving local branch
    enable_frontier_relay: bool = True       # Multi-hop Open Frontier relay (False = always Root Reset)
    enable_safety_gate: bool = True          # Require sim >= tau_relay and net_norm_gain > 0
    banking_mode: Literal["bank_and_upgrade", "early_stop", "discard"] = "bank_and_upgrade"
    disable_retrieval: bool = False          # Zero-DB ablation: completely disable 10K retrieval library

    # --- Output Directory ---
    output_root: str = "outputs"


@dataclass
class SearchNode:
    """A single chemically valid candidate molecule evaluated by the deterministic verifier."""

    smiles: str
    canon_iso: str
    outer_round: int
    slot_k: int
    parent_smiles: str
    props: dict[str, float]
    similarity: float
    is_hit: bool
    met_count: int
    norm_gap: float
    raw_gap_sum: float
    net_norm_gain: float
    has_improvement: bool
    unmet_details: list[dict[str, Any]]
    met_details: list[dict[str, Any]]


@dataclass
class SearchResult:
    """Structured final output for a single molecular editing instance."""

    sample_id: int
    input_smiles: str
    task_name: str
    task_group: str
    hit_thres: int
    input_props: dict[str, float]

    final_smiles: str
    is_valid: bool
    is_hit: bool
    similarity: float
    current_props: dict[str, float]
    status: str                              # "success" | "failed_max_outer" | "failed_max_inner"
    outer_round: int
    total_edit_calls: int
    used_best_valid_fallback: bool
    parse_error: str = ""
    reference_molecules: list[str] = field(default_factory=list)
    failed_molecules: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
