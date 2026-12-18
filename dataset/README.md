# SearchDrug Benchmark Datasets (`ZINC500` + Nonlinear Bioactivity `DRD2+` / `JNK3+`)

This directory contains the complete molecular editing benchmark suite evaluated in **SearchDrug**.

## Directory Layout

```text
dataset/ZINC500/
├── database.csv           # 248,962 ZINC reference molecules (top 10,000 sampled with random_state=42)
├── single/
│   ├── LogP+/test.csv     # Single-property physicochemical tasks (loose delta=0, strict delta=0.5)
│   ├── LogP-/test.csv
│   ├── TPSA+/test.csv     # loose delta=0, strict delta=10.0
│   ├── TPSA-/test.csv
│   ├── QED+/test.csv      # loose delta=0, strict delta=0.1
│   ├── QED-/test.csv
│   ├── HBA+/test.csv      # Auxiliary hydrogen bond tasks
│   ├── HBA-/test.csv
│   ├── HBD+/test.csv
│   ├── HBD-/test.csv
│   ├── DRD2+/test.csv     # Curated low-activity DRD2 leads (491 molecules, baseline score < 0.05)
│   └── JNK3+/test.csv     # Curated low-activity JNK3 leads (449 molecules, baseline score < 0.05)
└── multi/
    ├── LogP+TPSA+/test.csv
    ├── LogP+TPSA-/test.csv
    ├── LogP-TPSA+/test.csv
    ├── LogP-TPSA-/test.csv
    ├── LogP+QED+/test.csv
    ├── LogP+QED-/test.csv
    ├── LogP-QED+/test.csv
    ├── LogP-QED-/test.csv
    └── ... (HBA / HBD combinations)
```

## Sampling & Curation Protocol

1. **Standard ZINC500 Physicochemical Tasks (28 tasks)**:
   - 6 single-property objectives (`LogP+/-`, `TPSA+/-`, `QED+/-`) and 8 multi-property objectives (`LogP+/- x {TPSA+/-, QED+/-}`), each under loose (`hit_thres=0`) and strict (`hit_thres=1`) thresholds.
   - Each task evaluates on the exact 100-molecule split sampled with `random_state=0`, paired with the 10,000-molecule reference library sampled from `database.csv` with `random_state=42`.
2. **Curated Nonlinear Bioactivity Tasks (`DRD2+` & `JNK3+`, 4 tasks)**:
   - Constructed by filtering ZINC500 compounds with low baseline bioactivity (`score < 0.05`) to avoid ceiling dead-ends:
     - **`DRD2+`**: 491 molecules (full-pool range `[0.0000, 0.0464]`, mean `0.0043`; 100-sample test split mean `0.0047`).
     - **`JNK3+`**: 449 molecules (full-pool range `[0.0000, 0.0400]`, mean `0.0090`; 100-sample test split mean `0.0090`).
   - Evaluated under loose (`+0.05`) and strict (`+0.10`) probability thresholds using our dependency-free pure-NumPy TDC oracle checkpoints in `searchdrug-main/oracles/`.
