"""Dependency-free pure-NumPy TDC nonlinear bioactivity oracles (DRD2 & JNK3).

Weights exported from official Harvard Dataverse PyTDC oracle checkpoints:
- DRD2: ExCAPE-DB RBF-SVM classifier (drd2_oracle.npz)
- JNK3: 100-tree Random Forest classifier (jnk3_oracle.npz)

Verified numerical accuracy against original scikit-learn checkpoints (N=504):
- DRD2 max absolute error: 1.74e-14
- JNK3 max absolute error: 0.00e+00

This pure-NumPy implementation eliminates scikit-learn pickle version drift across
Python/CUDA environments while preserving exact oracle scores.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import AllChem

ORACLE_DIR = Path(__file__).resolve().parent / "oracles"

_LOAD_LOCK = threading.Lock()
_DRD2_WEIGHTS: dict[str, np.ndarray] | None = None
_JNK3_WEIGHTS: dict[str, np.ndarray] | None = None


def _get_drd2_weights() -> dict[str, np.ndarray]:
    global _DRD2_WEIGHTS
    if _DRD2_WEIGHTS is None:
        with _LOAD_LOCK:
            if _DRD2_WEIGHTS is None:
                path = ORACLE_DIR / "drd2_oracle.npz"
                if not path.exists():
                    raise FileNotFoundError(f"Missing DRD2 oracle weights: {path}")
                raw = np.load(path)
                _DRD2_WEIGHTS = {
                    k: raw[k].astype(np.float64)
                    for k in ("support_vectors", "sv_sq_norm", "dual_coef", "intercept", "gamma", "probA", "probB")
                }
    return _DRD2_WEIGHTS


def _get_jnk3_weights() -> dict[str, np.ndarray]:
    global _JNK3_WEIGHTS
    if _JNK3_WEIGHTS is None:
        with _LOAD_LOCK:
            if _JNK3_WEIGHTS is None:
                path = ORACLE_DIR / "jnk3_oracle.npz"
                if not path.exists():
                    raise FileNotFoundError(f"Missing JNK3 oracle weights: {path}")
                raw = np.load(path)
                _JNK3_WEIGHTS = {k: raw[k] for k in raw.files}
    return _JNK3_WEIGHTS


def _drd2_fingerprint(mol: Any) -> np.ndarray:
    """Compute 2048-dim FCFP6 count fingerprint matching PyTDC."""
    fp = AllChem.GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)
    nfp = np.zeros((2048,), dtype=np.float64)
    for idx, val in fp.GetNonzeroElements().items():
        nfp[idx % 2048] += float(val)
    return nfp


def _jnk3_fingerprint(mol: Any) -> np.ndarray:
    """Compute 2048-dim ECFP4 bit fingerprint matching PyTDC."""
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros((2048,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _predict_drd2_matrix(X: np.ndarray) -> np.ndarray:
    w = _get_drd2_weights()
    sv, sv_sq, dual = w["support_vectors"], w["sv_sq_norm"], w["dual_coef"]
    intercept = float(w["intercept"][0])
    gamma = float(w["gamma"][0])
    prob_a, prob_b = float(w["probA"][0]), float(w["probB"][0])

    Xf = np.asarray(X, dtype=np.float64)
    x_sq = np.sum(Xf * Xf, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, x_sq + sv_sq[None, :] - 2.0 * (Xf @ sv.T))
    df = np.exp(-gamma * dist_sq) @ dual + intercept

    # Exact LIBSVM svm_predict_probability(k=2) Platt calibration
    z = (-df) * prob_a + prob_b
    p0_raw = np.where(z >= 0.0, np.exp(-z) / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(z)))
    r01 = np.clip(p0_raw, 1e-7, 1.0 - 1e-7)
    r10 = 1.0 - r01

    Q00, Q11, Q01 = r10 * r10, r01 * r01, -r01 * r10
    p0 = np.full_like(r01, 0.5)
    p1 = np.full_like(r01, 0.5)
    eps = 0.005 / 2.0
    for _ in range(100):
        Qp0 = Q00 * p0 + Q01 * p1
        Qp1 = Q01 * p0 + Q11 * p1
        pQp = p0 * Qp0 + p1 * Qp1
        active = np.maximum(np.abs(Qp0 - pQp), np.abs(Qp1 - pQp)) >= eps
        if not np.any(active):
            break
        diff0 = (-Qp0 + pQp) / Q00
        p0_new = np.where(active, p0 + diff0, p0)
        pQp_new = np.where(active, (pQp + diff0 * (diff0 * Q00 + 2.0 * Qp0)) / ((1.0 + diff0) ** 2), pQp)
        scale0 = np.where(active, 1.0 / (1.0 + diff0), 1.0)
        p0, p1 = p0_new * scale0, p1 * scale0
        Qp0 = (Qp0 + np.where(active, diff0 * Q00, 0.0)) * scale0
        Qp1 = (Qp1 + np.where(active, diff0 * Q01, 0.0)) * scale0
        pQp = pQp_new

        diff1 = (-Qp1 + pQp) / Q11
        p1_new = np.where(active, p1 + diff1, p1)
        scale1 = np.where(active, 1.0 / (1.0 + diff1), 1.0)
        p0, p1 = p0 * scale1, p1_new * scale1
    return p1


def _predict_jnk3_matrix(X: np.ndarray) -> np.ndarray:
    w = _get_jnk3_weights()
    offsets, left, right = w["tree_offsets"], w["left_child"], w["right_child"]
    feat, thresh, leaf_p1 = w["feature"], w["threshold"], w["leaf_prob1"]
    n_trees = len(offsets) - 1

    acc = np.zeros(X.shape[0], dtype=np.float64)
    for t in range(n_trees):
        base = int(offsets[t])
        nodes = np.zeros(X.shape[0], dtype=np.int64)
        while True:
            g = base + nodes
            lc = left[g]
            active = lc != -1
            if not np.any(active):
                break
            idx = np.nonzero(active)[0]
            gi = g[idx]
            go_left = X[idx, feat[gi]] <= thresh[gi]
            nodes[idx] = np.where(go_left, lc[idx], right[gi])
        acc += leaf_p1[base + nodes]
    return acc / n_trees


def score_drd2_mol(mol: Any) -> float:
    """Return TDC DRD2 activity probability in [0, 1] for a single RDKit Mol."""
    if mol is None:
        return 0.0
    return float(_predict_drd2_matrix(_drd2_fingerprint(mol).reshape(1, -1))[0])


def score_jnk3_mol(mol: Any) -> float:
    """Return TDC JNK3 activity probability in [0, 1] for a single RDKit Mol."""
    if mol is None:
        return 0.0
    return float(_predict_jnk3_matrix(_jnk3_fingerprint(mol).reshape(1, -1))[0])


def score_drd2_batch(mols: list[Any], chunk_size: int = 2000) -> list[float]:
    """Vectorized batch scoring for DRD2 over a list of RDKit Mol objects."""
    out: list[float] = []
    for start in range(0, len(mols), chunk_size):
        X = np.stack([_drd2_fingerprint(m) for m in mols[start : start + chunk_size]], axis=0)
        out.extend(float(v) for v in _predict_drd2_matrix(X))
    return out


def score_jnk3_batch(mols: list[Any], chunk_size: int = 2000) -> list[float]:
    """Vectorized batch scoring for JNK3 over a list of RDKit Mol objects."""
    out: list[float] = []
    for start in range(0, len(mols), chunk_size):
        X = np.stack([_jnk3_fingerprint(m) for m in mols[start : start + chunk_size]], axis=0)
        out.extend(float(v) for v in _predict_jnk3_matrix(X))
    return out


BATCH_ORACLE_FUNCS: dict[str, Callable[[list[Any]], list[float]]] = {
    "DRD2": score_drd2_batch,
    "JNK3": score_jnk3_batch,
}
