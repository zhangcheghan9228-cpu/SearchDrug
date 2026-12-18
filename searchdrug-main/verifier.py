"""Deterministic chemical verifier V(m) and anchor-based reference retrieval.

Provides:
1. Thread-safe RDKit SMILES validity checking with exact ParseError capture;
2. Physicochemical descriptors (LogP, TPSA, QED, HBD, HBA) and nonlinear TDC
   bioactivity scoring (DRD2, JNK3);
3. Morgan fingerprint (radius=2) Tanimoto similarity computation;
4. Scale-normalized remaining gap G(m) and net normalized progress Delta_net(m);
5. Bug-fixed, deduplicated reference retrieval anchored at the active search node.
"""

from __future__ import annotations

import io
import logging
import re
import threading
from typing import Any, Callable

import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import AllChem, Descriptors

from oracles import score_drd2_mol, score_jnk3_mol

# Redirect RDKit C++ logs to Python logger for thread-safe ParseError capture
rdBase.LogToPythonLogger()
_RDKIT_LOGGER = logging.getLogger("rdkit")
_RDKIT_LOGGER.setLevel(logging.ERROR)
_RDKIT_LOGGER.handlers.clear()
_RDKIT_LOGGER.addHandler(logging.NullHandler())
_RDKIT_LOGGER.propagate = False
_RDKIT_LOG_LOCK = threading.Lock()
_TIMESTAMP_PATTERN = re.compile(r"\[\d{2}:\d{2}:\d{2}\]\s*")

PROP_TO_FUNC: dict[str, Callable[[Any], float]] = {
    "LogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "QED": Descriptors.qed,
    "HBD": Descriptors.NumHDonors,
    "HBA": Descriptors.NumHAcceptors,
    "DRD2": score_drd2_mol,
    "JNK3": score_jnk3_mol,
}

# Property shift thresholds: (loose=0, strict=1)
TASK_TO_THRES: dict[str, tuple[float, float]] = {
    "LogP+": (0.0, 0.5),
    "LogP-": (0.0, 0.5),
    "TPSA+": (0.0, 10.0),
    "TPSA-": (0.0, 10.0),
    "HBD+": (0.0, 1.0),
    "HBD-": (0.0, 1.0),
    "HBA+": (0.0, 1.0),
    "HBA-": (0.0, 1.0),
    "QED+": (0.0, 0.1),
    "QED-": (0.0, 0.1),
    "DRD2+": (0.05, 0.10),
    "JNK3+": (0.05, 0.10),
}

# Natural property scales s_i used to normalize heterogeneous multi-property residuals
PROP_NATURAL_SCALE: dict[str, float] = {
    "LogP": 0.5,
    "TPSA": 10.0,
    "QED": 0.1,
    "HBD": 1.0,
    "HBA": 1.0,
    "DRD2": 0.1,
    "JNK3": 0.1,
}

PROP_DISPLAY_NAME_EN: dict[str, str] = {
    "LogP": "LogP value",
    "TPSA": "topological polar surface area (TPSA)",
    "QED": "drug-likeness (QED)",
    "HBD": "hydrogen bond donors",
    "HBA": "hydrogen bond acceptors",
    "DRD2": "dopamine receptor D2 (DRD2) activity score",
    "JNK3": "c-Jun N-terminal kinase 3 (JNK3) activity score",
}


def parse_task_subgoals(task_name: str, task_group: str | None = None) -> list[str]:
    """Parse a task identifier into subgoals, e.g. 'LogP+TPSA-' -> ['LogP+', 'TPSA-']."""
    subgoals = re.findall(r"[A-Za-z0-9]+[+-]", task_name)
    if not subgoals:
        raise ValueError(f"Cannot parse subgoals from task name: {task_name}")
    for subgoal in subgoals:
        if subgoal not in TASK_TO_THRES:
            raise ValueError(f"Unsupported subgoal '{subgoal}' in task '{task_name}'")
    if task_group == "single" and len(subgoals) != 1:
        raise ValueError(f"Single-property task must have 1 subgoal, got: {subgoals}")
    if task_group == "multi" and len(subgoals) < 2:
        raise ValueError(f"Multi-property task must have >=2 subgoals, got: {subgoals}")
    return subgoals


def split_subgoal(subgoal: str) -> tuple[str, str]:
    """Split a subgoal into (property_key, direction), e.g. 'LogP+' -> ('LogP', '+')."""
    prop_key, direction = subgoal[:-1], subgoal[-1]
    if prop_key not in PROP_TO_FUNC:
        raise ValueError(f"Unsupported property: {prop_key}")
    if direction not in ("+", "-"):
        raise ValueError(f"Unsupported direction: {direction}")
    return prop_key, direction


def get_threshold(subgoal: str, hit_thres: int) -> float:
    """Return threshold delta_i for loose (0) or strict (1) evaluation."""
    if hit_thres not in (0, 1):
        raise ValueError(f"hit_thres must be 0 or 1, got: {hit_thres}")
    return TASK_TO_THRES[subgoal][hit_thres]


def safe_mol_from_smiles(smiles: str) -> Any:
    """Safely parse a SMILES string, rejecting empty or non-ASCII text."""
    if not isinstance(smiles, str):
        return None
    cleaned = smiles.strip()
    if not cleaned or not cleaned.isascii():
        return None
    try:
        return Chem.MolFromSmiles(cleaned)
    except (UnicodeDecodeError, SystemError, ValueError, RuntimeError):
        return None


def canonicalize_smiles(smiles: str) -> str | None:
    """Return canonical SMILES if valid, else None."""
    mol = safe_mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def check_smiles_validity(smiles: str) -> tuple[bool, Any, str]:
    """Validate SMILES with RDKit and capture its native ParseError message."""
    if not isinstance(smiles, str) or not smiles.strip():
        return False, None, "Empty SMILES string."

    cleaned = smiles.strip()
    if not cleaned.isascii():
        return False, None, "SMILES Parse Error: non-ASCII characters are not allowed in SMILES."

    log_buffer = io.StringIO()
    handler = logging.StreamHandler(log_buffer)
    handler.setLevel(logging.ERROR)
    with _RDKIT_LOG_LOCK:
        _RDKIT_LOGGER.addHandler(handler)
        try:
            mol = Chem.MolFromSmiles(cleaned)
        except (UnicodeDecodeError, SystemError, ValueError, RuntimeError):
            mol = None
        finally:
            _RDKIT_LOGGER.removeHandler(handler)
            handler.close()

    if mol is not None:
        return True, mol, ""

    clean_error = _TIMESTAMP_PATTERN.sub("", log_buffer.getvalue().strip()).strip()
    if len(clean_error) > 600:
        clean_error = clean_error[:600].rstrip() + " ... (truncated)"
    if not clean_error:
        clean_error = f"SMILES Parse Error: failed to parse '{cleaned}'."
    return False, None, clean_error


def compute_morgan_fingerprint(mol: Any, radius: int = 2) -> Any:
    """Sparse count-based Morgan fingerprint matching the ZINC500 evaluation standard."""
    return AllChem.GetMorganFingerprint(mol, radius)


def compute_morgan_similarity(mol_a: Any, mol_b: Any, radius: int = 2) -> float:
    """Compute Morgan Tanimoto similarity in [0.0, 1.0]."""
    return float(
        DataStructs.TanimotoSimilarity(
            compute_morgan_fingerprint(mol_a, radius=radius),
            compute_morgan_fingerprint(mol_b, radius=radius),
        )
    )


def compute_task_properties(mol: Any, subgoals: list[str]) -> dict[str, float]:
    """Evaluate all target properties required by subgoals on an RDKit Mol."""
    props: dict[str, float] = {}
    for subgoal in subgoals:
        prop_key, _ = split_subgoal(subgoal)
        if prop_key not in props:
            props[prop_key] = float(PROP_TO_FUNC[prop_key](mol))
    return props


def evaluate_property_status(
    input_props: dict[str, float],
    current_props: dict[str, float],
    subgoals: list[str],
    hit_thres: int,
) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate deterministic threshold satisfaction and return (is_hit, unmet, met)."""
    unmet_details: list[dict[str, Any]] = []
    met_details: list[dict[str, Any]] = []

    for subgoal in subgoals:
        prop_key, direction = split_subgoal(subgoal)
        threshold = get_threshold(subgoal, hit_thres)
        input_val = float(input_props[prop_key])
        current_val = float(current_props[prop_key])

        if direction == "+":
            target_bound = input_val + threshold
            sub_hit = current_val > target_bound
            gap = max(0.0, target_bound - current_val)
        else:
            target_bound = input_val - threshold
            sub_hit = (current_val + threshold) < input_val
            gap = max(0.0, current_val - target_bound)

        detail = {
            "subgoal": subgoal,
            "prop_key": prop_key,
            "direction": direction,
            "input_val": input_val,
            "current_val": current_val,
            "threshold": threshold,
            "target_bound": target_bound,
            "gap": gap,
            "is_hit": sub_hit,
        }
        (met_details if sub_hit else unmet_details).append(detail)

    return len(unmet_details) == 0, unmet_details, met_details


def has_any_property_improvement(
    input_props: dict[str, float],
    current_props: dict[str, float],
    subgoals: list[str],
) -> bool:
    """Return True iff at least one subgoal strictly moves in the desired direction."""
    eps = 1e-9
    for subgoal in subgoals:
        prop_key, direction = split_subgoal(subgoal)
        inp, cur = float(input_props[prop_key]), float(current_props[prop_key])
        if direction == "+" and cur > inp + eps:
            return True
        if direction == "-" and cur < inp - eps:
            return True
    return False


def compute_normalized_gap(unmet_details: list[dict[str, Any]]) -> float:
    """Compute scale-normalized remaining residual G(m) = sum(gap_i / s_i)."""
    return sum(
        float(d.get("gap", 0.0)) / PROP_NATURAL_SCALE.get(str(d.get("prop_key", "")), 1.0)
        for d in unmet_details
    )


def compute_net_normalized_gain(
    input_props: dict[str, float],
    current_props: dict[str, float],
    subgoals: list[str],
) -> float:
    """Compute net normalized multi-property progress Delta_net(m) = sum(sigma_i * (p_i(m) - p_i(m_0)) / s_i)."""
    net_gain = 0.0
    for subgoal in subgoals:
        prop_key, direction = split_subgoal(subgoal)
        scale = PROP_NATURAL_SCALE.get(prop_key, 1.0)
        delta = float(current_props[prop_key]) - float(input_props[prop_key])
        net_gain += (delta if direction == "+" else -delta) / scale
    return net_gain


def retrieve_reference_molecules(
    db: pd.DataFrame,
    anchor_mol: Any,
    input_props: dict[str, float],
    subgoals: list[str],
    hit_thres: int,
    exclude_smiles: list[str] | None = None,
    top_k: int = 1,
) -> tuple[list[str], list[float]]:
    """Retrieve top-k deduplicated hitting reference molecules most similar to anchor_mol.

    Fixes the operator-precedence bug in negative multi-property pandas filtering
    present in the original AgentDrug codebase.
    """
    if top_k <= 0 or db.empty or anchor_mol is None:
        return [], []

    mask = pd.Series(True, index=db.index)
    for subgoal in subgoals:
        prop_key, direction = split_subgoal(subgoal)
        threshold = get_threshold(subgoal, hit_thres)
        input_val = float(input_props[prop_key])
        col = f"prop_{prop_key}"
        if direction == "+":
            sub_mask = db[col] > (input_val + threshold)
        else:
            sub_mask = (db[col] + threshold) < input_val
        mask = mask & sub_mask

    candidates = db.loc[mask]
    if candidates.empty:
        return [], []

    excluded_raw: set[str] = set()
    excluded_canon: set[str] = set()
    for smi in exclude_smiles or []:
        if not smi:
            continue
        excluded_raw.add(smi)
        canon = canonicalize_smiles(smi)
        if canon is not None:
            excluded_canon.add(canon)

    anchor_fp = compute_morgan_fingerprint(anchor_mol, radius=2)
    similarities = DataStructs.BulkTanimotoSimilarity(anchor_fp, candidates["morgan_fp"].tolist())
    scored_indices = sorted(range(len(similarities)), key=similarities.__getitem__, reverse=True)

    cand_smiles = candidates["SMILES"].tolist()
    cand_canons = candidates["canonical_smiles"].tolist() if "canonical_smiles" in candidates.columns else None

    selected: list[str] = []
    selected_sims: list[float] = []
    for idx in scored_indices:
        smi = cand_smiles[idx]
        if smi in excluded_raw:
            continue
        canon = cand_canons[idx] if cand_canons is not None else canonicalize_smiles(smi)
        if canon is not None and canon in excluded_canon:
            continue
        selected.append(smi)
        selected_sims.append(float(similarities[idx]))
        excluded_raw.add(smi)
        if canon is not None:
            excluded_canon.add(canon)
        if len(selected) >= top_k:
            break

    return selected, selected_sims
