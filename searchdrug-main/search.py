"""Molecular editing search algorithms: SearchDrug, AgentDrug+, and Best-of-N / RAG-BoN.

Includes three clean, self-contained pure-Python runners:
1. SearchDrugRunner    : Verifier-Guided Best-First Tree Search (main proposed method)
2. AgentDrugPlusRunner : Bug-fixed, hygiene-enhanced single-trajectory baseline (AgentDrug+)
3. BestOfNRunner       : Flat parallel sampling baseline without or with retrieval (BoN / RAG-BoN)
"""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import torch
from rdkit import Chem

from config import SearchConfig, SearchNode, SearchResult
from prompts import (
    SYSTEM_PROMPT,
    build_clean_retry_prompt,
    build_guided_edit_prompt,
    build_local_scaffold_prompt,
    clean_smiles_output,
    format_property_feedback,
)
from verifier import (
    check_smiles_validity,
    compute_morgan_similarity,
    compute_net_normalized_gain,
    compute_normalized_gap,
    compute_task_properties,
    evaluate_property_status,
    has_any_property_improvement,
    parse_task_subgoals,
    retrieve_reference_molecules,
)


def frontier_priority_key(
    node: SearchNode,
    lambda_sim: float = 0.80,
    enable_safety_gate: bool = True,
) -> tuple[int, float, float, float]:
    """Lexicographic Open Frontier priority key Key(m) (higher is expanded first).

    Full key (enable_safety_gate=True):
        Key(m) = (met(m), -G(m) + lambda * sim(m, m_0), Delta_net(m), sim(m, m_0))
    """
    if not enable_safety_gate:
        return (node.met_count, -node.norm_gap, 0.0, 0.0)
    combined_score = -node.norm_gap + float(lambda_sim) * node.similarity
    return (node.met_count, combined_score, node.net_norm_gain, node.similarity)


def best_valid_priority_key(node: SearchNode) -> tuple[int, float, float]:
    """Deterministic tie-breaking key among valid non-hit nodes (SearchDrug & Best-of-N)."""
    return (node.met_count, -node.norm_gap, node.similarity)


def linear_best_valid_key(node: SearchNode) -> tuple[int, float, float]:
    """Deterministic tie-breaking key among valid non-hit nodes in AgentDrug+."""
    return (node.met_count, -node.raw_gap_sum, node.similarity)


def is_eligible_for_frontier(
    node: SearchNode,
    relay_min_sim: float,
    enable_safety_gate: bool = True,
) -> bool:
    """Safety-gated eligibility test for inserting a valid non-hit node into Open Frontier."""
    if node.is_hit:
        return False
    if not enable_safety_gate:
        return True
    if node.similarity < relay_min_sim:
        return False
    if not (node.met_count >= 1 or node.has_improvement):
        return False
    if node.net_norm_gain <= 1e-6:
        return False
    return True


def _finalize_result(
    sample_id: int,
    input_smiles: str,
    task_name: str,
    task_group: str,
    hit_thres: int,
    input_props: dict[str, float],
    chosen: SearchNode | None,
    fallback_smiles: str,
    status: str,
    outer_round: int,
    total_edit_calls: int,
    used_fallback: bool,
    parse_error: str,
    reference_molecules: list[str],
    failed_molecules: list[str],
    trace: list[dict[str, Any]],
) -> SearchResult:
    if chosen is not None:
        return SearchResult(
            sample_id=sample_id,
            input_smiles=input_smiles,
            task_name=task_name,
            task_group=task_group,
            hit_thres=hit_thres,
            input_props=dict(input_props),
            final_smiles=chosen.smiles,
            is_valid=True,
            is_hit=chosen.is_hit,
            similarity=chosen.similarity,
            current_props=dict(chosen.props),
            status=status,
            outer_round=outer_round,
            total_edit_calls=total_edit_calls,
            used_best_valid_fallback=used_fallback,
            parse_error=parse_error,
            reference_molecules=reference_molecules,
            failed_molecules=failed_molecules,
            trace=trace,
        )
    return SearchResult(
        sample_id=sample_id,
        input_smiles=input_smiles,
        task_name=task_name,
        task_group=task_group,
        hit_thres=hit_thres,
        input_props=dict(input_props),
        final_smiles=fallback_smiles,
        is_valid=False,
        is_hit=False,
        similarity=0.0,
        current_props={},
        status=status,
        outer_round=outer_round,
        total_edit_calls=total_edit_calls,
        used_best_valid_fallback=False,
        parse_error=parse_error,
        reference_molecules=reference_molecules,
        failed_molecules=failed_molecules,
        trace=trace,
    )


def _render_feedback(
    feedback_node: SearchNode | None,
    input_props: dict[str, float],
    subgoals: list[str],
    hit_thres: int,
) -> str:
    if feedback_node is not None:
        return format_property_feedback(
            unmet_details=feedback_node.unmet_details,
            met_details=feedback_node.met_details,
            similarity=feedback_node.similarity,
        )
    _, unmet_details, met_details = evaluate_property_status(
        input_props=input_props,
        current_props=input_props,
        subgoals=subgoals,
        hit_thres=hit_thres,
    )
    return format_property_feedback(unmet_details=unmet_details, met_details=met_details, similarity=1.0)


def _make_search_node(
    smiles: str,
    mol: Any,
    input_mol: Any,
    input_props: dict[str, float],
    subgoals: list[str],
    hit_thres: int,
    outer_round: int,
    slot_k: int,
    parent_smiles: str,
) -> SearchNode:
    props = compute_task_properties(mol, subgoals)
    sim = compute_morgan_similarity(input_mol, mol, radius=2)
    is_hit, unmet_details, met_details = evaluate_property_status(
        input_props=input_props,
        current_props=props,
        subgoals=subgoals,
        hit_thres=hit_thres,
    )
    return SearchNode(
        smiles=smiles,
        canon_iso=Chem.MolToSmiles(mol, isomericSmiles=True),
        outer_round=outer_round,
        slot_k=slot_k,
        parent_smiles=parent_smiles,
        props=props,
        similarity=sim,
        is_hit=is_hit,
        met_count=len(met_details),
        norm_gap=compute_normalized_gap(unmet_details),
        raw_gap_sum=sum(float(d.get("gap", 0.0)) for d in unmet_details),
        net_norm_gain=compute_net_normalized_gain(input_props, props, subgoals),
        has_improvement=has_any_property_improvement(input_props, props, subgoals),
        unmet_details=unmet_details,
        met_details=met_details,
    )


class SearchDrugRunner:
    """Verifier-Guided Best-First Tree Search (Algorithm 1 in the SearchDrug paper)."""

    def __init__(self, llm: Any, db: pd.DataFrame, config: SearchConfig) -> None:
        self.llm = llm
        self.db = db
        self.config = config

    def _set_step_seed(self, sample_id: int, outer_round: int, slot_k: int) -> None:
        step_seed = (
            int(self.config.seed) * 100003
            + int(sample_id) * 1009
            + int(outer_round) * 97
            + int(slot_k) * 13
        )
        torch.manual_seed(step_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(step_seed)

    def _select_frontier_parent(
        self,
        frontier_nodes: list[SearchNode],
        expanded_canonicals: set[str],
    ) -> SearchNode | None:
        candidates = [n for n in frontier_nodes if n.canon_iso not in expanded_canonicals]
        if not candidates:
            return None
        candidates.sort(
            key=lambda n: frontier_priority_key(
                n,
                lambda_sim=self.config.lambda_sim,
                enable_safety_gate=self.config.enable_safety_gate,
            ),
            reverse=True,
        )
        return candidates[0]

    def run_molecule(
        self,
        sample_id: int,
        input_smiles: str,
        task_name: str,
        task_group: str,
        task_instruction: str,
        hit_thres: int,
        input_props: dict[str, float],
    ) -> SearchResult:
        cfg = self.config
        input_smiles = input_smiles.strip()
        subgoals = parse_task_subgoals(task_name, task_group=task_group)
        input_mol = Chem.MolFromSmiles(input_smiles)

        seen_canonicals: set[str] = set()
        if input_mol is not None:
            seen_canonicals.add(Chem.MolToSmiles(input_mol, isomericSmiles=True))

        expanded_canonicals: set[str] = set()
        frontier_nodes: list[SearchNode] = []
        best_low_sim_hit: SearchNode | None = None
        best_valid_node: SearchNode | None = None
        latest_round_best_valid: SearchNode | None = None

        reference_molecules: list[str] = []
        failed_molecules: list[str] = []
        trace: list[dict[str, Any]] = []

        total_edit_calls = 0
        last_attempt_smiles = ""
        last_attempt_was_valid = False
        last_parse_error = ""

        for outer_round in range(1, cfg.max_rounds + 1):
            # Stage 1: Parent Selection (Frontier Relay vs. Root Reset) & Anchor Retrieval
            parent_node: SearchNode | None = None
            property_feedback = ""

            if outer_round == 1:
                working_smiles = input_smiles
            else:
                if cfg.enable_frontier_relay:
                    parent_node = self._select_frontier_parent(frontier_nodes, expanded_canonicals)

                if parent_node is not None:
                    expanded_canonicals.add(parent_node.canon_iso)
                    working_smiles = parent_node.smiles
                    anchor_mol = Chem.MolFromSmiles(working_smiles)
                    selected_mode = "frontier_relay"
                    feedback_source = parent_node
                else:
                    working_smiles = input_smiles
                    anchor_mol = input_mol
                    selected_mode = "root_reset" if cfg.enable_frontier_relay else "root_reset_no_relay"
                    feedback_source = (
                        latest_round_best_valid if latest_round_best_valid is not None else best_valid_node
                    )

                if cfg.disable_retrieval:
                    new_refs, new_ref_sims = [], []
                else:
                    new_refs, new_ref_sims = retrieve_reference_molecules(
                        db=self.db,
                        anchor_mol=anchor_mol,
                        input_props=input_props,
                        subgoals=subgoals,
                        hit_thres=hit_thres,
                        exclude_smiles=reference_molecules,
                        top_k=cfg.ref_topk,
                    )
                reference_molecules.extend(new_refs)

                trace.append(
                    {
                        "node": "tree_select_and_retrieve",
                        "outer_round": outer_round,
                        "selected_mode": selected_mode,
                        "working_smiles": working_smiles,
                        "parent_round": parent_node.outer_round if parent_node is not None else 0,
                        "parent_slot_k": parent_node.slot_k if parent_node is not None else -1,
                        "parent_similarity": round(parent_node.similarity, 4) if parent_node is not None else 1.0,
                        "new_references": new_refs,
                        "new_reference_sims": [round(s, 4) for s in new_ref_sims],
                    }
                )

                property_feedback = _render_feedback(feedback_source, input_props, subgoals, hit_thres)
                trace.append(
                    {
                        "node": "direct_feedback",
                        "outer_round": outer_round - 1,
                        "working_smiles": working_smiles,
                        "property_feedback": property_feedback,
                    }
                )

            # Stage 2: Heterogeneous K-Branch Expansion
            round_best_valid: SearchNode | None = None
            prev_slot_invalid = False
            prev_slot_low_sim_hit = False
            prev_slot_added_new_failed = False

            for slot_k in range(max(1, cfg.beam_width)):
                recent_failed = failed_molecules[-cfg.max_display_failed :]

                if slot_k == 0:
                    branch_mode = "greedy_outer"
                    prompt = build_guided_edit_prompt(
                        task_instruction=task_instruction,
                        input_smiles=input_smiles,
                        working_smiles=working_smiles,
                        outer_round=outer_round,
                        reference_molecules=reference_molecules,
                        failed_molecules=recent_failed,
                        property_feedback=property_feedback,
                    )
                    use_sample = cfg.do_sample
                    use_temp = cfg.temperature
                    use_rep_penalty: float | None = None

                elif outer_round == 1:
                    branch_mode = "round1_conservative_sample"
                    prompt = build_clean_retry_prompt(
                        task_instruction=task_instruction,
                        working_smiles=working_smiles,
                        outer_round=1,
                        retry_index=slot_k,
                        dup_triggered=not prev_slot_invalid,
                    )
                    use_sample = True
                    use_temp = cfg.retry_temperature
                    use_rep_penalty = cfg.retry_repetition_penalty

                elif slot_k == 1:
                    if prev_slot_invalid:
                        branch_mode = "syntax_fix_sample"
                        prompt = build_clean_retry_prompt(
                            task_instruction=task_instruction,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            retry_index=1,
                            dup_triggered=False,
                        )
                    elif not cfg.enable_local_branch:
                        branch_mode = "guided_outer_sample_1"
                        prompt = build_guided_edit_prompt(
                            task_instruction=task_instruction,
                            input_smiles=input_smiles,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            reference_molecules=reference_molecules,
                            failed_molecules=recent_failed,
                            property_feedback=property_feedback,
                        )
                    elif prev_slot_low_sim_hit or (best_low_sim_hit is not None):
                        branch_mode = "scaffold_local_upgrade_1"
                        local_fb = property_feedback if working_smiles != input_smiles else ""
                        prompt = build_local_scaffold_prompt(
                            task_instruction=task_instruction,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            branch_index=1,
                            property_feedback=local_fb,
                        )
                    elif not prev_slot_added_new_failed:
                        branch_mode = "scaffold_local_sample_1"
                        local_fb = property_feedback if working_smiles != input_smiles else ""
                        prompt = build_local_scaffold_prompt(
                            task_instruction=task_instruction,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            branch_index=1,
                            property_feedback=local_fb,
                        )
                    else:
                        branch_mode = "guided_outer_sample"
                        prompt = build_guided_edit_prompt(
                            task_instruction=task_instruction,
                            input_smiles=input_smiles,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            reference_molecules=reference_molecules,
                            failed_molecules=recent_failed,
                            property_feedback=property_feedback,
                        )
                    use_sample = True
                    use_temp = cfg.retry_temperature
                    use_rep_penalty = cfg.retry_repetition_penalty

                else:
                    if cfg.enable_local_branch:
                        branch_mode = f"scaffold_local_sample_{slot_k}"
                        local_fb = property_feedback if working_smiles != input_smiles else ""
                        prompt = build_local_scaffold_prompt(
                            task_instruction=task_instruction,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            branch_index=slot_k,
                            property_feedback=local_fb,
                        )
                    else:
                        branch_mode = f"guided_outer_sample_{slot_k}"
                        prompt = build_guided_edit_prompt(
                            task_instruction=task_instruction,
                            input_smiles=input_smiles,
                            working_smiles=working_smiles,
                            outer_round=outer_round,
                            reference_molecules=reference_molecules,
                            failed_molecules=recent_failed,
                            property_feedback=property_feedback,
                        )
                    use_sample = True
                    use_temp = cfg.retry_temperature
                    use_rep_penalty = cfg.retry_repetition_penalty

                if use_sample:
                    self._set_step_seed(sample_id=sample_id, outer_round=outer_round, slot_k=slot_k)

                raw_output = self.llm.generate(
                    prompt=prompt,
                    max_new_tokens=cfg.max_new_tokens,
                    system_prompt=SYSTEM_PROMPT,
                    do_sample=use_sample,
                    temperature=use_temp,
                    repetition_penalty=use_rep_penalty,
                )
                cleaned_smiles = clean_smiles_output(raw_output)
                total_edit_calls += 1
                last_attempt_smiles = cleaned_smiles

                trace.append(
                    {
                        "node": "edit_agent",
                        "outer_round": outer_round,
                        "slot_k": slot_k,
                        "branch_mode": branch_mode,
                        "working_smiles": working_smiles,
                        "do_sample": use_sample,
                        "temperature": use_temp if use_sample else 0.0,
                        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                        "prompt": prompt,
                        "raw_output": raw_output,
                        "cleaned_smiles": cleaned_smiles,
                    }
                )

                # Stage 3: Deterministic Verification & Three-Way Triage
                is_valid, cand_mol, parse_error = check_smiles_validity(cleaned_smiles)
                if not is_valid:
                    last_attempt_was_valid = False
                    last_parse_error = parse_error
                    prev_slot_invalid = True
                    prev_slot_low_sim_hit = False
                    prev_slot_added_new_failed = False
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "slot_k": slot_k,
                            "smiles": cleaned_smiles,
                            "is_valid": False,
                            "parse_error": parse_error,
                            "status": "running",
                        }
                    )
                    continue

                last_attempt_was_valid = True
                last_parse_error = ""
                prev_slot_invalid = False

                cand_node = _make_search_node(
                    smiles=cleaned_smiles,
                    mol=cand_mol,
                    input_mol=input_mol,
                    input_props=input_props,
                    subgoals=subgoals,
                    hit_thres=hit_thres,
                    outer_round=outer_round,
                    slot_k=slot_k,
                    parent_smiles=working_smiles,
                )
                is_dup = cfg.enable_dup_guard and (cand_node.canon_iso in seen_canonicals)
                seen_canonicals.add(cand_node.canon_iso)

                # Outcome 1: Hit@0.5 -> instant early stop
                if cand_node.is_hit and cand_node.similarity >= 0.50:
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "slot_k": slot_k,
                            "smiles": cleaned_smiles,
                            "is_valid": True,
                            "is_hit": True,
                            "is_hit_05": True,
                            "similarity": cand_node.similarity,
                            "status": "success",
                        }
                    )
                    return _finalize_result(
                        sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                        chosen=cand_node, fallback_smiles=cleaned_smiles, status="success",
                        outer_round=outer_round, total_edit_calls=total_edit_calls,
                        used_fallback=False, parse_error="",
                        reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
                    )

                # Outcome 2: Low-similarity Hit -> bank and continue upgrading toward Hit@0.5
                if cand_node.is_hit and cand_node.similarity < 0.50:
                    prev_slot_low_sim_hit = True
                    prev_slot_added_new_failed = False

                    if cfg.banking_mode == "early_stop":
                        trace.append(
                            {
                                "node": "validate_and_eval",
                                "outer_round": outer_round,
                                "slot_k": slot_k,
                                "smiles": cleaned_smiles,
                                "is_valid": True,
                                "is_hit": True,
                                "is_hit_05": False,
                                "early_stop_low_sim_hit": True,
                                "similarity": cand_node.similarity,
                                "status": "success",
                            }
                        )
                        return _finalize_result(
                            sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                            chosen=cand_node, fallback_smiles=cleaned_smiles, status="success",
                            outer_round=outer_round, total_edit_calls=total_edit_calls,
                            used_fallback=False, parse_error="",
                            reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
                        )

                    banked = False
                    if cfg.banking_mode == "bank_and_upgrade":
                        if best_low_sim_hit is None or cand_node.similarity > best_low_sim_hit.similarity:
                            best_low_sim_hit = cand_node
                            banked = True

                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "slot_k": slot_k,
                            "smiles": cleaned_smiles,
                            "is_valid": True,
                            "is_hit": True,
                            "is_hit_05": False,
                            "banked_low_sim_hit": banked,
                            "discarded_low_sim_hit": cfg.banking_mode == "discard",
                            "similarity": cand_node.similarity,
                            "status": "running",
                        }
                    )
                    continue

                # Outcome 3: Valid non-hit -> update best-valid and screen for Open Frontier
                prev_slot_low_sim_hit = False
                if best_valid_node is None or best_valid_priority_key(cand_node) > best_valid_priority_key(best_valid_node):
                    best_valid_node = cand_node
                if round_best_valid is None or best_valid_priority_key(cand_node) > best_valid_priority_key(round_best_valid):
                    round_best_valid = cand_node

                entered_frontier = False
                prev_slot_added_new_failed = False
                if not is_dup:
                    if cleaned_smiles and cleaned_smiles not in failed_molecules:
                        failed_molecules.append(cleaned_smiles)
                        prev_slot_added_new_failed = True
                    if is_eligible_for_frontier(
                        cand_node,
                        relay_min_sim=cfg.relay_min_sim,
                        enable_safety_gate=cfg.enable_safety_gate,
                    ):
                        frontier_nodes.append(cand_node)
                        entered_frontier = True

                trace.append(
                    {
                        "node": "validate_and_eval",
                        "outer_round": outer_round,
                        "slot_k": slot_k,
                        "smiles": cleaned_smiles,
                        "is_valid": True,
                        "is_hit": False,
                        "is_duplicate_noop": is_dup,
                        "entered_frontier": entered_frontier,
                        "similarity": cand_node.similarity,
                        "met_count": cand_node.met_count,
                        "norm_gap": round(cand_node.norm_gap, 4),
                        "net_norm_gain": round(cand_node.net_norm_gain, 4),
                        "status": "running",
                    }
                )

            if round_best_valid is not None:
                latest_round_best_valid = round_best_valid

        # Stage 4: Deterministic Fallback Priority (m_bank > m_best_valid > m_last)
        if best_low_sim_hit is not None:
            trace.append(
                {
                    "node": "tree_finalize",
                    "decision": "return_banked_low_sim_hit",
                    "selected_smiles": best_low_sim_hit.smiles,
                    "similarity": best_low_sim_hit.similarity,
                }
            )
            return _finalize_result(
                sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                chosen=best_low_sim_hit, fallback_smiles=best_low_sim_hit.smiles, status="success",
                outer_round=cfg.max_rounds, total_edit_calls=total_edit_calls,
                used_fallback=False, parse_error="",
                reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
            )

        if best_valid_node is not None:
            final_status = "failed_max_outer" if last_attempt_was_valid else "failed_max_inner"
            used_fallback = not last_attempt_was_valid
            trace.append(
                {
                    "node": "tree_finalize",
                    "decision": "return_best_valid_node",
                    "selected_smiles": best_valid_node.smiles,
                    "similarity": best_valid_node.similarity,
                    "used_best_valid_fallback": used_fallback,
                }
            )
            return _finalize_result(
                sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                chosen=best_valid_node, fallback_smiles=best_valid_node.smiles, status=final_status,
                outer_round=cfg.max_rounds, total_edit_calls=total_edit_calls,
                used_fallback=used_fallback, parse_error=last_parse_error,
                reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
            )

        trace.append({"node": "tree_finalize", "decision": "all_attempts_invalid", "last_attempt_smiles": last_attempt_smiles})
        return _finalize_result(
            sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
            chosen=None, fallback_smiles=last_attempt_smiles, status="failed_max_inner",
            outer_round=cfg.max_rounds, total_edit_calls=total_edit_calls,
            used_fallback=False, parse_error=last_parse_error,
            reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
        )


class AgentDrugPlusRunner:
    """Optimized single-trajectory nested-loop baseline (AgentDrug+).

    Fixes all three audited bugs in the original AgentDrug codebase and adds:
    (i) context-isolated inner syntax/duplicate recovery with mild stochastic sampling,
    (ii) canonical isomeric SMILES deduplication, (iii) best-valid fallback, and
    (iv) deterministic numerical residual and similarity feedback.
    """

    def __init__(self, llm: Any, db: pd.DataFrame, config: SearchConfig) -> None:
        self.llm = llm
        self.db = db
        self.config = config

    def _set_retry_seed(self, sample_id: int, outer_round: int, inner_retry: int) -> None:
        step_seed = (
            int(self.config.seed) * 100003
            + int(sample_id) * 1009
            + int(outer_round) * 37
            + int(inner_retry)
        )
        torch.manual_seed(step_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(step_seed)

    def run_molecule(
        self,
        sample_id: int,
        input_smiles: str,
        task_name: str,
        task_group: str,
        task_instruction: str,
        hit_thres: int,
        input_props: dict[str, float],
    ) -> SearchResult:
        cfg = self.config
        input_smiles = input_smiles.strip()
        subgoals = parse_task_subgoals(task_name, task_group=task_group)
        input_mol = Chem.MolFromSmiles(input_smiles)

        seen_canonicals: set[str] = set()
        if input_mol is not None:
            seen_canonicals.add(Chem.MolToSmiles(input_mol, isomericSmiles=True))

        reference_molecules: list[str] = []
        failed_molecules: list[str] = []
        property_feedback = ""
        best_valid_node: SearchNode | None = None
        trace: list[dict[str, Any]] = []
        total_edit_calls = 0

        for outer_round in range(1, cfg.max_rounds + 1):
            inner_retry = 0
            parse_error = ""
            dup_triggered = False
            round_invalid_attempts: list[str] = []
            round_resolved_node: SearchNode | None = None

            while True:
                is_retry = bool(parse_error) or (inner_retry >= 1) or bool(round_invalid_attempts) or dup_triggered
                if is_retry:
                    prompt = build_clean_retry_prompt(
                        task_instruction=task_instruction,
                        working_smiles=input_smiles,
                        outer_round=outer_round,
                        retry_index=inner_retry,
                        dup_triggered=dup_triggered,
                    )
                    use_sample = True
                    use_temp = cfg.retry_temperature
                    use_rep_penalty: float | None = cfg.retry_repetition_penalty
                    self._set_retry_seed(sample_id=sample_id, outer_round=outer_round, inner_retry=inner_retry)
                else:
                    prompt = build_guided_edit_prompt(
                        task_instruction=task_instruction,
                        input_smiles=input_smiles,
                        working_smiles=input_smiles,
                        outer_round=outer_round,
                        reference_molecules=reference_molecules,
                        failed_molecules=failed_molecules,
                        property_feedback=property_feedback,
                    )
                    use_sample = cfg.do_sample
                    use_temp = cfg.temperature
                    use_rep_penalty = None

                raw_output = self.llm.generate(
                    prompt=prompt,
                    max_new_tokens=cfg.max_new_tokens,
                    system_prompt=SYSTEM_PROMPT,
                    do_sample=use_sample,
                    temperature=use_temp,
                    repetition_penalty=use_rep_penalty,
                )
                cleaned_smiles = clean_smiles_output(raw_output)
                total_edit_calls += 1

                trace.append(
                    {
                        "node": "edit_agent",
                        "outer_round": outer_round,
                        "inner_retry": inner_retry,
                        "is_validity_fix": is_retry,
                        "do_sample": use_sample,
                        "temperature": use_temp if use_sample else 0.0,
                        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                        "prompt": prompt,
                        "raw_output": raw_output,
                        "cleaned_smiles": cleaned_smiles,
                    }
                )

                is_valid, cand_mol, cur_parse_error = check_smiles_validity(cleaned_smiles)
                if not is_valid:
                    round_invalid_attempts.append(cleaned_smiles if cleaned_smiles else "<empty output>")
                    if inner_retry < cfg.max_inner_retries:
                        trace.append(
                            {
                                "node": "validate_and_eval",
                                "outer_round": outer_round,
                                "inner_retry": inner_retry,
                                "smiles": cleaned_smiles,
                                "is_valid": False,
                                "parse_error": cur_parse_error,
                                "status": "running",
                            }
                        )
                        parse_error = cur_parse_error
                        dup_triggered = False
                        inner_retry += 1
                        continue

                    # Re-plan from best valid on non-final outer rounds if available
                    if outer_round < cfg.max_rounds and best_valid_node is not None:
                        trace.append(
                            {
                                "node": "validate_and_eval",
                                "outer_round": outer_round,
                                "inner_retry": inner_retry,
                                "smiles": cleaned_smiles,
                                "is_valid": False,
                                "parse_error": cur_parse_error,
                                "status": "running",
                                "replan_from_best_valid": True,
                                "fallback_smiles": best_valid_node.smiles,
                            }
                        )
                        if best_valid_node.smiles not in failed_molecules:
                            failed_molecules.append(best_valid_node.smiles)
                        round_resolved_node = best_valid_node
                        break

                    # Terminate with best-valid fallback if available
                    used_fb = best_valid_node is not None
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "inner_retry": inner_retry,
                            "smiles": cleaned_smiles,
                            "is_valid": False,
                            "parse_error": cur_parse_error,
                            "status": "failed_max_inner",
                            "fallback_to_best_valid": used_fb,
                        }
                    )
                    return _finalize_result(
                        sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                        chosen=best_valid_node,
                        fallback_smiles=best_valid_node.smiles if best_valid_node is not None else cleaned_smiles,
                        status="failed_max_inner",
                        outer_round=outer_round,
                        total_edit_calls=total_edit_calls,
                        used_fallback=used_fb,
                        parse_error=cur_parse_error,
                        reference_molecules=reference_molecules,
                        failed_molecules=failed_molecules,
                        trace=trace,
                    )

                cand_node = _make_search_node(
                    smiles=cleaned_smiles,
                    mol=cand_mol,
                    input_mol=input_mol,
                    input_props=input_props,
                    subgoals=subgoals,
                    hit_thres=hit_thres,
                    outer_round=outer_round,
                    slot_k=inner_retry,
                    parent_smiles=input_smiles,
                )
                is_dup = cfg.enable_dup_guard and (cand_node.canon_iso in seen_canonicals)
                seen_canonicals.add(cand_node.canon_iso)

                if is_dup and inner_retry < cfg.max_inner_retries:
                    if (not cand_node.is_hit) and (
                        best_valid_node is None or linear_best_valid_key(cand_node) > linear_best_valid_key(best_valid_node)
                    ):
                        best_valid_node = cand_node
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "inner_retry": inner_retry,
                            "smiles": cleaned_smiles,
                            "is_valid": True,
                            "is_hit": cand_node.is_hit,
                            "is_duplicate_noop": True,
                            "similarity": cand_node.similarity,
                            "status": "running",
                        }
                    )
                    parse_error = ""
                    dup_triggered = True
                    inner_retry += 1
                    continue

                if cand_node.is_hit or best_valid_node is None or linear_best_valid_key(cand_node) > linear_best_valid_key(best_valid_node):
                    best_valid_node = cand_node

                if cand_node.is_hit:
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "inner_retry": inner_retry,
                            "smiles": cleaned_smiles,
                            "is_valid": True,
                            "is_hit": True,
                            "similarity": cand_node.similarity,
                            "status": "success",
                        }
                    )
                    return _finalize_result(
                        sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                        chosen=cand_node, fallback_smiles=cleaned_smiles, status="success",
                        outer_round=outer_round, total_edit_calls=total_edit_calls,
                        used_fallback=False, parse_error="",
                        reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
                    )

                if cleaned_smiles and cleaned_smiles not in failed_molecules:
                    failed_molecules.append(cleaned_smiles)

                if outer_round >= cfg.max_rounds:
                    trace.append(
                        {
                            "node": "validate_and_eval",
                            "outer_round": outer_round,
                            "inner_retry": inner_retry,
                            "smiles": cleaned_smiles,
                            "is_valid": True,
                            "is_hit": False,
                            "similarity": cand_node.similarity,
                            "status": "failed_max_outer",
                        }
                    )
                    return _finalize_result(
                        sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                        chosen=cand_node, fallback_smiles=cleaned_smiles, status="failed_max_outer",
                        outer_round=outer_round, total_edit_calls=total_edit_calls,
                        used_fallback=False, parse_error="",
                        reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
                    )

                trace.append(
                    {
                        "node": "validate_and_eval",
                        "outer_round": outer_round,
                        "inner_retry": inner_retry,
                        "smiles": cleaned_smiles,
                        "is_valid": True,
                        "is_hit": False,
                        "similarity": cand_node.similarity,
                        "status": "running",
                    }
                )
                round_resolved_node = cand_node
                break

            # Outer-loop retrieval and deterministic residual feedback for next round
            if round_resolved_node is not None and outer_round < cfg.max_rounds:
                if not cfg.disable_retrieval:
                    anchor_mol = Chem.MolFromSmiles(round_resolved_node.smiles)
                    new_refs, new_ref_sims = retrieve_reference_molecules(
                        db=self.db,
                        anchor_mol=anchor_mol,
                        input_props=input_props,
                        subgoals=subgoals,
                        hit_thres=hit_thres,
                        exclude_smiles=reference_molecules,
                        top_k=cfg.ref_topk,
                    )
                    reference_molecules.extend(new_refs)
                    trace.append(
                        {
                            "node": "retrieve_ref",
                            "outer_round": outer_round,
                            "query_smiles": round_resolved_node.smiles,
                            "new_references": new_refs,
                            "new_reference_sims": [round(s, 4) for s in new_ref_sims],
                        }
                    )
                property_feedback = _render_feedback(round_resolved_node, input_props, subgoals, hit_thres)
                trace.append(
                    {
                        "node": "direct_feedback",
                        "outer_round": outer_round,
                        "property_feedback": property_feedback,
                    }
                )

        # Fallback guard (should normally exit inside loop)
        return _finalize_result(
            sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
            chosen=best_valid_node,
            fallback_smiles=best_valid_node.smiles if best_valid_node is not None else "",
            status="failed_max_outer",
            outer_round=cfg.max_rounds,
            total_edit_calls=total_edit_calls,
            used_fallback=False,
            parse_error="",
            reference_molecules=reference_molecules,
            failed_molecules=failed_molecules,
            trace=trace,
        )


class BestOfNRunner:
    """Flat parallel Best-of-N (bon) and retrieval-augmented Best-of-N (rag_bon) iso-compute baselines."""

    def __init__(self, llm: Any, db: pd.DataFrame, config: SearchConfig, use_rag: bool = False) -> None:
        self.llm = llm
        self.db = db
        self.config = config
        self.use_rag = use_rag

    def _set_step_seed(self, sample_id: int, outer_round: int, call_idx: int) -> None:
        step_seed = (
            int(self.config.seed) * 100003
            + int(sample_id) * 1009
            + int(outer_round) * 97
            + int(call_idx) * 13
        )
        torch.manual_seed(step_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(step_seed)

    def run_molecule(
        self,
        sample_id: int,
        input_smiles: str,
        task_name: str,
        task_group: str,
        task_instruction: str,
        hit_thres: int,
        input_props: dict[str, float],
    ) -> SearchResult:
        cfg = self.config
        input_smiles = input_smiles.strip()
        subgoals = parse_task_subgoals(task_name, task_group=task_group)
        input_mol = Chem.MolFromSmiles(input_smiles)

        budget_n = max(1, int(cfg.best_of_n_samples))
        early_stop_hit05 = bool(cfg.best_of_n_early_stop_hit05)

        best_hit05_node: SearchNode | None = None
        best_low_sim_hit: SearchNode | None = None
        best_valid_node: SearchNode | None = None
        call0_valid_node: SearchNode | None = None

        reference_molecules: list[str] = []
        failed_molecules: list[str] = []
        rag_initialized = False
        trace: list[dict[str, Any]] = []

        total_edit_calls = 0
        last_attempt_smiles = ""
        last_attempt_was_valid = False
        last_parse_error = ""

        base_prompt = build_guided_edit_prompt(
            task_instruction=task_instruction,
            input_smiles=input_smiles,
            working_smiles=input_smiles,
            outer_round=1,
            reference_molecules=[],
            failed_molecules=[],
            property_feedback="",
        )
        rag_prompt = base_prompt

        for call_idx in range(budget_n):
            if call_idx == 1 and self.use_rag and (not rag_initialized):
                rag_initialized = True
                if not cfg.disable_retrieval:
                    anchor_mol = (
                        Chem.MolFromSmiles(call0_valid_node.smiles)
                        if call0_valid_node is not None
                        else input_mol
                    )
                    new_refs, new_ref_sims = retrieve_reference_molecules(
                        db=self.db,
                        anchor_mol=anchor_mol,
                        input_props=input_props,
                        subgoals=subgoals,
                        hit_thres=hit_thres,
                        exclude_smiles=reference_molecules,
                        top_k=cfg.ref_topk,
                    )
                    reference_molecules = list(new_refs)
                    trace.append(
                        {
                            "node": "best_of_n_retrieve",
                            "outer_round": 2,
                            "working_smiles": input_smiles,
                            "anchor_mode": "input" if call0_valid_node is None else "call0_valid",
                            "new_references": new_refs,
                            "new_reference_sims": [round(s, 4) for s in new_ref_sims],
                        }
                    )

                rag_feedback = _render_feedback(call0_valid_node, input_props, subgoals, hit_thres)
                rag_prompt = build_guided_edit_prompt(
                    task_instruction=task_instruction,
                    input_smiles=input_smiles,
                    working_smiles=input_smiles,
                    outer_round=2,
                    reference_molecules=reference_molecules,
                    failed_molecules=failed_molecules[:1],
                    property_feedback=rag_feedback,
                )

            if call_idx == 0:
                prompt = base_prompt
                branch_mode = "best_of_n_greedy_0"
                use_sample = cfg.do_sample
                use_temp = cfg.temperature
                use_rep_penalty: float | None = None
                log_round = 1
            elif self.use_rag and call_idx == 1:
                prompt = rag_prompt
                branch_mode = "rag_best_of_n_greedy_1"
                use_sample = False
                use_temp = cfg.temperature
                use_rep_penalty = None
                log_round = 2
            elif self.use_rag:
                prompt = rag_prompt
                branch_mode = f"rag_best_of_n_sample_{call_idx}"
                use_sample = True
                use_temp = cfg.retry_temperature
                use_rep_penalty = cfg.retry_repetition_penalty
                log_round = 2
            else:
                prompt = base_prompt
                branch_mode = f"best_of_n_sample_{call_idx}"
                use_sample = True
                use_temp = cfg.retry_temperature
                use_rep_penalty = cfg.retry_repetition_penalty
                log_round = 1

            if use_sample:
                self._set_step_seed(sample_id=sample_id, outer_round=log_round, call_idx=call_idx)

            raw_output = self.llm.generate(
                prompt=prompt,
                max_new_tokens=cfg.max_new_tokens,
                system_prompt=SYSTEM_PROMPT,
                do_sample=use_sample,
                temperature=use_temp,
                repetition_penalty=use_rep_penalty,
            )
            cleaned_smiles = clean_smiles_output(raw_output)
            total_edit_calls += 1
            last_attempt_smiles = cleaned_smiles

            trace.append(
                {
                    "node": "edit_agent",
                    "outer_round": log_round,
                    "slot_k": call_idx,
                    "branch_mode": branch_mode,
                    "working_smiles": input_smiles,
                    "do_sample": use_sample,
                    "temperature": use_temp if use_sample else 0.0,
                    "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                    "prompt": prompt,
                    "raw_output": raw_output,
                    "cleaned_smiles": cleaned_smiles,
                }
            )

            is_valid, cand_mol, parse_error = check_smiles_validity(cleaned_smiles)
            if not is_valid:
                last_attempt_was_valid = False
                last_parse_error = parse_error
                trace.append(
                    {
                        "node": "validate_and_eval",
                        "outer_round": log_round,
                        "slot_k": call_idx,
                        "smiles": cleaned_smiles,
                        "is_valid": False,
                        "parse_error": parse_error,
                        "status": "running",
                    }
                )
                continue

            last_attempt_was_valid = True
            last_parse_error = ""
            cand_node = _make_search_node(
                smiles=cleaned_smiles,
                mol=cand_mol,
                input_mol=input_mol,
                input_props=input_props,
                subgoals=subgoals,
                hit_thres=hit_thres,
                outer_round=log_round,
                slot_k=call_idx,
                parent_smiles=input_smiles,
            )

            if call_idx == 0 and (not cand_node.is_hit):
                call0_valid_node = cand_node
                if cleaned_smiles and cleaned_smiles not in failed_molecules:
                    failed_molecules.append(cleaned_smiles)

            if cand_node.is_hit and cand_node.similarity >= 0.50:
                if best_hit05_node is None or cand_node.similarity > best_hit05_node.similarity:
                    best_hit05_node = cand_node
                trace.append(
                    {
                        "node": "validate_and_eval",
                        "outer_round": log_round,
                        "slot_k": call_idx,
                        "smiles": cleaned_smiles,
                        "is_valid": True,
                        "is_hit": True,
                        "is_hit_05": True,
                        "similarity": cand_node.similarity,
                        "status": "success" if early_stop_hit05 else "running",
                    }
                )
                if early_stop_hit05:
                    return _finalize_result(
                        sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                        chosen=best_hit05_node, fallback_smiles=best_hit05_node.smiles, status="success",
                        outer_round=log_round, total_edit_calls=total_edit_calls,
                        used_fallback=False, parse_error="",
                        reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
                    )
                continue

            if cand_node.is_hit and cand_node.similarity < 0.50:
                if best_low_sim_hit is None or cand_node.similarity > best_low_sim_hit.similarity:
                    best_low_sim_hit = cand_node
                trace.append(
                    {
                        "node": "validate_and_eval",
                        "outer_round": log_round,
                        "slot_k": call_idx,
                        "smiles": cleaned_smiles,
                        "is_valid": True,
                        "is_hit": True,
                        "is_hit_05": False,
                        "similarity": cand_node.similarity,
                        "status": "running",
                    }
                )
                continue

            if best_valid_node is None or best_valid_priority_key(cand_node) > best_valid_priority_key(best_valid_node):
                best_valid_node = cand_node

            trace.append(
                {
                    "node": "validate_and_eval",
                    "outer_round": log_round,
                    "slot_k": call_idx,
                    "smiles": cleaned_smiles,
                    "is_valid": True,
                    "is_hit": False,
                    "similarity": cand_node.similarity,
                    "status": "running",
                }
            )

        final_round = 2 if (self.use_rag and rag_initialized) else 1
        if best_hit05_node is not None:
            return _finalize_result(
                sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                chosen=best_hit05_node, fallback_smiles=best_hit05_node.smiles, status="success",
                outer_round=final_round, total_edit_calls=total_edit_calls,
                used_fallback=False, parse_error="",
                reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
            )
        if best_low_sim_hit is not None:
            return _finalize_result(
                sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                chosen=best_low_sim_hit, fallback_smiles=best_low_sim_hit.smiles, status="success",
                outer_round=final_round, total_edit_calls=total_edit_calls,
                used_fallback=False, parse_error="",
                reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
            )
        if best_valid_node is not None:
            final_status = "failed_max_outer" if last_attempt_was_valid else "failed_max_inner"
            return _finalize_result(
                sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
                chosen=best_valid_node, fallback_smiles=best_valid_node.smiles, status=final_status,
                outer_round=final_round, total_edit_calls=total_edit_calls,
                used_fallback=not last_attempt_was_valid, parse_error=last_parse_error,
                reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
            )
        return _finalize_result(
            sample_id, input_smiles, task_name, task_group, hit_thres, input_props,
            chosen=None, fallback_smiles=last_attempt_smiles, status="failed_max_inner",
            outer_round=final_round, total_edit_calls=total_edit_calls,
            used_fallback=False, parse_error=last_parse_error,
            reference_molecules=reference_molecules, failed_molecules=failed_molecules, trace=trace,
        )


def build_runner(llm: Any, db: pd.DataFrame, config: SearchConfig) -> Any:
    """Factory returning the requested runner (searchdrug, agentdrug_plus, bon, rag_bon)."""
    if config.method == "searchdrug":
        return SearchDrugRunner(llm=llm, db=db, config=config)
    if config.method == "agentdrug_plus":
        return AgentDrugPlusRunner(llm=llm, db=db, config=config)
    if config.method == "bon":
        return BestOfNRunner(llm=llm, db=db, config=config, use_rag=False)
    if config.method == "rag_bon":
        return BestOfNRunner(llm=llm, db=db, config=config, use_rag=True)
    raise ValueError(f"Unsupported method: {config.method}")
