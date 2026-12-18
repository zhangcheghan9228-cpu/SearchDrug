"""English prompt templates, deterministic property feedback rendering, and SMILES cleaning.

Templates:
1. build_guided_edit_prompt    : Outer-loop reference-guided editing (Slot 0 / AgentDrug+ / RAG-BoN)
2. build_clean_retry_prompt    : Isolated syntax-repair or Round-1 conservative exploration (strips noisy history)
3. build_local_scaffold_prompt : Reference-free scaffold-preserving local refinement (Slot 2 / Hit@0.5 upgrade)
"""

from __future__ import annotations

import re
from typing import Any

from verifier import PROP_DISPLAY_NAME_EN, get_threshold, parse_task_subgoals, split_subgoal

SYSTEM_PROMPT: str = (
    "You are a precise molecular editing assistant. "
    "Respond with only the SMILES string of the modified molecule, with no explanation."
)

_LEADING_LABEL_PATTERN = re.compile(
    r"^(?:Output\s*molecule|Modified\s*molecule|SMILES|Answer)\s*:\s*",
    flags=re.IGNORECASE,
)


def _format_threshold_number(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _format_prop_value(prop_key: str, value: float) -> str:
    if prop_key in ("HBD", "HBA"):
        return f"{int(round(value))}"
    if prop_key in ("DRD2", "JNK3"):
        return f"{value:.4f}"
    if prop_key == "QED":
        return f"{value:.3f}"
    return f"{value:.2f}"


def build_task_instruction(task_name: str, task_group: str, hit_thres: int) -> str:
    """Build standard English natural-language molecular editing instruction."""
    subgoals = parse_task_subgoals(task_name, task_group=task_group)
    clauses: list[str] = []
    for subgoal in subgoals:
        prop_key, direction = split_subgoal(subgoal)
        prop_label = PROP_DISPLAY_NAME_EN[prop_key]
        threshold = get_threshold(subgoal, hit_thres)
        display_thres = threshold + 1.0 if (hit_thres > 0 and prop_key in ("HBD", "HBA")) else threshold
        verb = "increase" if direction == "+" else "decrease"
        if threshold <= 0.0:
            clauses.append(f"{verb} its {prop_label}")
        else:
            clauses.append(f"{verb} its {prop_label} by at least {_format_threshold_number(display_thres)}")

    joined = " and ".join(clauses)
    return f"Given a molecule, modify it to {joined}. The modified molecule should be similar to the original one."


def format_property_feedback(
    unmet_details: list[dict[str, Any]],
    met_details: list[dict[str, Any]],
    similarity: float,
) -> str:
    """Render deterministic property residuals, preserved objectives, and similarity reminder."""
    parts: list[str] = []
    for d in unmet_details:
        prop_key, direction = d["prop_key"], d["direction"]
        cur_txt = _format_prop_value(prop_key, float(d["current_val"]))
        inp_txt = _format_prop_value(prop_key, float(d["input_val"]))
        gap = float(d["gap"])
        verb = "increase" if direction == "+" else "decrease"
        if gap <= 1e-6:
            parts.append(f"{prop_key} is currently {cur_txt} (original {inp_txt}), still needs further {verb}")
        else:
            gap_txt = _format_prop_value(prop_key, gap)
            parts.append(f"{prop_key} is currently {cur_txt} (original {inp_txt}), needs to {verb} by at least {gap_txt} more")

    for d in met_details:
        prop_key = d["prop_key"]
        cur_txt = _format_prop_value(prop_key, float(d["current_val"]))
        inp_txt = _format_prop_value(prop_key, float(d["input_val"]))
        parts.append(f"{prop_key} already meets the goal (current {cur_txt}, original {inp_txt}); please preserve it")

    sim_str = f"similarity to original is {similarity:.2f}"
    if similarity < 0.5:
        sim_str += " (preserve the core scaffold)"
    parts.append(sim_str)
    return "; ".join(parts) + "."


def build_guided_edit_prompt(
    task_instruction: str,
    input_smiles: str,
    working_smiles: str,
    outer_round: int,
    reference_molecules: list[str],
    failed_molecules: list[str],
    property_feedback: str,
) -> str:
    """Template 1: Outer-loop reference-guided editing prompt."""
    display_failed = (
        [smi for smi in failed_molecules if smi != working_smiles]
        if working_smiles != input_smiles
        else list(failed_molecules)
    )
    lines: list[str] = [
        task_instruction,
        "Respond with only the SMILES string of your modified molecule. No explanation is needed.",
        "",
        f"Round {outer_round}:",
        f"Input molecule: {working_smiles}",
    ]
    if reference_molecules:
        lines.append(f"Reference molecules: {', '.join(reference_molecules)}")
    if display_failed:
        lines.append(f"Failed molecules: {', '.join(display_failed)}")
    if property_feedback.strip():
        lines.append(f"Property feedback: {property_feedback.strip()}")
    lines.append("Output molecule:")
    return "\n".join(lines)


def build_clean_retry_prompt(
    task_instruction: str,
    working_smiles: str,
    outer_round: int,
    retry_index: int,
    dup_triggered: bool,
) -> str:
    """Template 2: Context-isolated syntax/duplicate recovery and Round-1 conservative sampling."""
    retry_label = max(1, int(retry_index))
    lines: list[str] = [
        task_instruction,
        "Respond with only the SMILES string of your modified molecule. No explanation is needed.",
        "",
        f"Round {outer_round} (Retry {retry_label}):",
    ]
    if dup_triggered:
        lines.append(
            "Note: Your previous attempt left the Input molecule unchanged or repeated an already-tested structure. "
            "Please apply a distinct, small, conservative local functional group modification directly on the Input molecule below "
            "so that all rings, parentheses, and atom valences are valid."
        )
    else:
        lines.append(
            f"Note: Your previous {retry_label} modification attempt(s) could not be parsed by RDKit as a valid molecule. "
            "Please try a different, small, conservative local modification directly on the Input molecule below "
            "so that all rings, parentheses, and atom valences are valid."
        )
    lines.append(f"Input molecule: {working_smiles}")
    lines.append("Output molecule:")
    return "\n".join(lines)


def build_local_scaffold_prompt(
    task_instruction: str,
    working_smiles: str,
    outer_round: int,
    branch_index: int,
    property_feedback: str,
) -> str:
    """Template 3: Reference-free scaffold-preserving local refinement (Slot 2 & upgrade branch)."""
    lines: list[str] = [
        task_instruction,
        "Respond with only the SMILES string of your modified molecule. No explanation is needed.",
        "",
        f"Round {outer_round} (Local refinement {branch_index}):",
        "Note: Apply a distinct, small, conservative local functional group modification directly on the Input molecule below "
        "to satisfy the remaining objective while preserving its core scaffold and ensuring valid rings, parentheses, and atom valences.",
        f"Input molecule: {working_smiles}",
    ]
    if property_feedback.strip():
        lines.append(f"Property feedback: {property_feedback.strip()}")
    lines.append("Output molecule:")
    return "\n".join(lines)


def clean_smiles_output(raw_output: str) -> str:
    """Extract a clean candidate SMILES token from raw LLM text output."""
    if not raw_output:
        return ""
    text = raw_output.strip()

    if "```" in text:
        blocks = text.split("```")
        if len(blocks) >= 2:
            inner_lines = blocks[1].strip().splitlines()
            if inner_lines and inner_lines[0].strip().lower() in ("smiles", "smi", "text", "plain"):
                inner_lines = inner_lines[1:]
            text = "\n".join(inner_lines).strip()

    first_non_empty = ""
    for line in text.splitlines():
        if line.strip():
            first_non_empty = line.strip()
            break
    text = first_non_empty

    if "->" in text:
        text = text.split("->")[-1].strip()
    if "becomes" in text:
        text = text.split("becomes")[-1].strip()

    text = _LEADING_LABEL_PATTERN.sub("", text).strip()
    text = text.strip("`'\" \t").rstrip(";,")
    if " " in text:
        text = text.split()[0].strip("`'\",;")
    return text
