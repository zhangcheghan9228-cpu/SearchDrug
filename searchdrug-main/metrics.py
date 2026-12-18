"""Dual-protocol evaluation metrics and output serialization.

Reports both:
1. Corrected protocol (exact denominator N, multiplier 100.0, Hit@0.3/0.4/0.5,
   Morgan-FTS, Validity, average LLM calls, QED, SA Score, PAINS clean rate);
2. Original AgentDrug protocol (reproducing original evaluation.py for strict
   apples-to-apples comparison against published tables).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import RDConfig
from rdkit.Chem import Descriptors, FilterCatalog

from config import SearchConfig, SearchResult
from data import parse_task_path
from verifier import (
    compute_morgan_similarity,
    compute_task_properties,
    evaluate_property_status,
    parse_task_subgoals,
    safe_mol_from_smiles,
)

_SA_SCORER: Any = None
_SA_CHECKED: bool = False
_PAINS_CATALOG: Any = None


def _get_sa_scorer() -> Any:
    global _SA_SCORER, _SA_CHECKED
    if _SA_CHECKED:
        return _SA_SCORER
    _SA_CHECKED = True
    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if os.path.isdir(sa_dir):
        if sa_dir not in sys.path:
            sys.path.append(sa_dir)
        try:
            import sascorer  # type: ignore[import-not-found]
            _SA_SCORER = sascorer
        except Exception:
            _SA_SCORER = None
    return _SA_SCORER


def _get_pains_catalog() -> Any:
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def compute_metrics_corrected(
    results: list[SearchResult],
    task_path: str,
    hit_thres: int,
) -> dict[str, Any]:
    """Compute true metrics under exact denominator N and multiplier 100.0."""
    _, task_group, task_name = parse_task_path(task_path)
    subgoals = parse_task_subgoals(task_name, task_group=task_group)
    n = len(results)
    if n == 0:
        return {}

    valid_cnt = hit_cnt = hit03_cnt = hit04_cnt = hit05_cnt = pains_clean = 0
    sims: list[float] = []
    qeds: list[float] = []
    sas: list[float] = []

    sa_scorer = _get_sa_scorer()
    pains_cat = _get_pains_catalog()

    for r in results:
        mol_pred = safe_mol_from_smiles(r.final_smiles)
        mol_inp = safe_mol_from_smiles(r.input_smiles)
        if mol_pred is None or mol_pred.GetNumAtoms() == 0 or mol_inp is None:
            continue
        valid_cnt += 1
        sim = compute_morgan_similarity(mol_pred, mol_inp, radius=2)
        sims.append(sim)
        qeds.append(float(Descriptors.qed(mol_pred)))
        if sa_scorer is not None:
            try:
                sas.append(float(sa_scorer.calculateScore(mol_pred)))
            except Exception:
                pass
        if not pains_cat.HasMatch(mol_pred):
            pains_clean += 1

        props_pred = compute_task_properties(mol_pred, subgoals)
        props_inp = compute_task_properties(mol_inp, subgoals)
        is_hit, _, _ = evaluate_property_status(props_inp, props_pred, subgoals, hit_thres)
        if is_hit:
            hit_cnt += 1
            if sim >= 0.3:
                hit03_cnt += 1
            if sim >= 0.4:
                hit04_cnt += 1
            if sim >= 0.5:
                hit05_cnt += 1

    return {
        "total_samples": n,
        "Hit": round(100.0 * hit_cnt / n, 2),
        "Hit@0.3": round(100.0 * hit03_cnt / n, 2),
        "Hit@0.4": round(100.0 * hit04_cnt / n, 2),
        "Hit@0.5": round(100.0 * hit05_cnt / n, 2),
        "Morgan-FTS": round(100.0 * float(np.mean(sims)), 2) if sims else 0.0,
        "Validity": round(100.0 * valid_cnt / n, 2),
        "avg_edit_calls": round(float(np.mean([r.total_edit_calls for r in results])), 2),
        "avg_qed": round(float(np.mean(qeds)), 4) if qeds else 0.0,
        "avg_sa": round(float(np.mean(sas)), 4) if sas else None,
        "pains_clean_rate": round(100.0 * pains_clean / valid_cnt, 2) if valid_cnt > 0 else 0.0,
    }


def compute_metrics_original(
    results: list[SearchResult],
    task_path: str,
    hit_thres: int,
) -> dict[str, float]:
    """Reproduce original AgentDrug evaluation.py metric protocol for legacy table comparison."""
    _, task_group, task_name = parse_task_path(task_path)
    subgoals = parse_task_subgoals(task_name, task_group=task_group)

    validities: list[int] = []
    hits: list[bool] = []
    hit5s: list[bool] = []
    sims: list[float] = []

    for r in results:
        try:
            mol_pred = safe_mol_from_smiles(r.final_smiles)
            mol_inp = safe_mol_from_smiles(r.input_smiles)
            validities.append(1)
            sim = compute_morgan_similarity(mol_pred, mol_inp, radius=2)
            sims.append(sim)
            is_hit, _, _ = evaluate_property_status(
                compute_task_properties(mol_inp, subgoals),
                compute_task_properties(mol_pred, subgoals),
                subgoals,
                hit_thres,
            )
            hits.append(is_hit)
            hit5s.append(is_hit and sim >= 0.5)
        except Exception:
            validities.append(0)

    denom = len(validities)
    if denom == 0:
        return {"Hit": 0.0, "Hit@0.5": 0.0, "Morgan-FTS": 0.0, "Validity": 0.0}
    return {
        "Hit": round(99.99 * sum(hits) / denom, 2),
        "Hit@0.5": round(99.99 * sum(hit5s) / denom, 2),
        "Morgan-FTS": round(99.99 * float(np.mean(sims)), 2) if sims else 0.0,
        "Validity": round(99.99 * sum(validities) / denom, 2),
    }


def save_outputs(
    output_dir: Path,
    results: list[SearchResult],
    config: SearchConfig,
    task_path: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Save predictions.csv, traces.jsonl, and summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_corr = compute_metrics_corrected(results, task_path, config.hit_thres)
    metrics_orig = compute_metrics_original(results, task_path, config.hit_thres)

    rows = [
        {
            "id": r.sample_id,
            "label": r.input_smiles,
            "pred": r.final_smiles,
            "status": r.status,
            "is_valid": r.is_valid,
            "is_hit": r.is_hit,
            "similarity": round(r.similarity, 4),
            "outer_round": r.outer_round,
            "total_edit_calls": r.total_edit_calls,
            "used_best_valid_fallback": r.used_best_valid_fallback,
        }
        for r in results
    ]
    pd.DataFrame(rows).to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8")

    with (output_dir / "traces.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(
                json.dumps(
                    {
                        "sample_id": r.sample_id,
                        "input_smiles": r.input_smiles,
                        "final_smiles": r.final_smiles,
                        "status": r.status,
                        "is_valid": r.is_valid,
                        "is_hit": r.is_hit,
                        "similarity": round(r.similarity, 4),
                        "total_edit_calls": r.total_edit_calls,
                        "trace": r.trace,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "task_path": task_path,
        "config": asdict(config),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "metrics_corrected": metrics_corr,
        "metrics_original": metrics_orig,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
