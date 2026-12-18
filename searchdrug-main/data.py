"""Dataset and 10K retrieval library loading utilities.

Strictly matches the ZINC500 evaluation sampling protocol:
- Test split      : 100 molecules sampled with random_state=seed (default 0)
- Retrieval DB    : database.csv shuffled with random_state=42, top 10,000 rows,
                    with precomputed Morgan fingerprints and task property columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

from oracles import BATCH_ORACLE_FUNCS
from verifier import (
    compute_morgan_fingerprint,
    compute_task_properties,
    parse_task_subgoals,
    split_subgoal,
)

SINGLE_TASKS: list[str] = [
    "ZINC500/single/LogP+",
    "ZINC500/single/LogP-",
    "ZINC500/single/TPSA+",
    "ZINC500/single/TPSA-",
    "ZINC500/single/QED+",
    "ZINC500/single/QED-",
]

MULTI_TASKS: list[str] = [
    "ZINC500/multi/LogP+TPSA+",
    "ZINC500/multi/LogP+TPSA-",
    "ZINC500/multi/LogP-TPSA+",
    "ZINC500/multi/LogP-TPSA-",
    "ZINC500/multi/LogP+QED+",
    "ZINC500/multi/LogP+QED-",
    "ZINC500/multi/LogP-QED+",
    "ZINC500/multi/LogP-QED-",
]

BIOACTIVITY_TASKS: list[str] = [
    "ZINC500/single/DRD2+",
    "ZINC500/single/JNK3+",
]

HARD_DIAGNOSTIC_TASKS: list[tuple[str, int]] = [
    ("ZINC500/single/LogP+", 1),
    ("ZINC500/single/TPSA-", 1),
    ("ZINC500/multi/LogP+TPSA+", 0),
    ("ZINC500/multi/LogP+TPSA+", 1),
]


def parse_task_path(task_path: str) -> tuple[str, str, str]:
    """Parse task path, e.g. 'ZINC500/multi/LogP+TPSA+' -> ('ZINC500', 'multi', 'LogP+TPSA+')."""
    parts = task_path.replace("\\", "/").strip("/").split("/")
    if len(parts) < 3 or parts[-2] not in ("single", "multi"):
        raise ValueError(f"Invalid task_path format: {task_path}")
    return "/".join(parts[:-2]), parts[-2], parts[-1]


def _normalize_smiles_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace("\\\\", "\\", regex=False)


def load_task_samples(
    dataset_root: str,
    task_path: str,
    sample_limit: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Load test molecules for a given task (100-molecule subset with random_state=seed)."""
    dataset_name, task_group, task_name = parse_task_path(task_path)
    csv_path = Path(dataset_root) / dataset_name / task_group / task_name / "test.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["SMILES"] = _normalize_smiles_series(df["SMILES"])
    if len(df) > 100:
        df = df.sample(n=100, random_state=seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if sample_limit is not None:
        df = df.head(int(sample_limit)).reset_index(drop=True)

    subgoals = parse_task_subgoals(task_name, task_group=task_group)
    samples: list[dict[str, Any]] = []
    for idx in range(len(df)):
        smiles = str(df.iloc[idx]["SMILES"]).strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid input SMILES at row {idx}: {smiles}")
        samples.append(
            {
                "sample_id": idx,
                "smiles": smiles,
                "input_props": compute_task_properties(mol, subgoals),
            }
        )
    return samples


def load_retrieval_db(
    dataset_root: str,
    task_path: str,
    db_size: int = 10000,
) -> pd.DataFrame:
    """Load the 10K reference library and precompute Morgan fingerprints and property columns."""
    dataset_name, task_group, task_name = parse_task_path(task_path)
    subgoals = parse_task_subgoals(task_name, task_group=task_group)
    db_csv = Path(dataset_root) / dataset_name / "database.csv"
    if not db_csv.exists():
        raise FileNotFoundError(f"Retrieval database not found: {db_csv}")

    df = pd.read_csv(db_csv)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    if db_size is not None and db_size > 0:
        df = df.head(int(db_size)).copy()

    df["SMILES"] = _normalize_smiles_series(df["SMILES"]).str.strip()
    df["mol"] = df["SMILES"].apply(Chem.MolFromSmiles)
    df = df[df["mol"].notna()].reset_index(drop=True)
    df["canonical_smiles"] = df["mol"].apply(lambda m: Chem.MolToSmiles(m, canonical=True))
    df["morgan_fp"] = df["mol"].apply(lambda m: compute_morgan_fingerprint(m, radius=2))

    prop_keys: list[str] = []
    for sg in subgoals:
        pk, _ = split_subgoal(sg)
        if pk not in prop_keys:
            prop_keys.append(pk)

    mols_list = df["mol"].tolist()
    for pk in prop_keys:
        col = f"prop_{pk}"
        if pk in BATCH_ORACLE_FUNCS:
            df[col] = BATCH_ORACLE_FUNCS[pk](mols_list)
        else:
            df[col] = [compute_task_properties(m, [f"{pk}+"])[pk] for m in mols_list]

    keep_cols = ["SMILES", "canonical_smiles", "mol", "morgan_fp"] + [f"prop_{k}" for k in prop_keys]
    return df[keep_cols]
