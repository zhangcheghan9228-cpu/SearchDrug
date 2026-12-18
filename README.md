# SearchDrug: Verifier-Guided Best-First Tree Search for Zero-Shot Molecular Editing

Official code and benchmark release for **SearchDrug**, a verifier-guided best-first tree search framework for zero-shot molecular editing with frozen open-weight large language models (LLMs).

This repository also includes:
- **`AgentDrug+`**: our bug-fixed, hygiene-enhanced single-trajectory baseline (addressing implementation bugs in prior evaluation/retrieval pipelines while keeping the linear refinement topology intact for strictly controlled comparisons);
- **`BoN` & `RAG-BoN`**: flat parallel iso-compute sampling baselines;
- **`dataset/`**: the complete ZINC500 benchmark extended with curated low-activity nonlinear bioactivity targets (**`DRD2+`** and **`JNK3+`**) and dependency-free pure-NumPy TDC oracle checkpoints.

---

## Repository Structure

```text
SearchDrug/
├── README.md
├── LICENSE
├── requirements.txt
├── dataset/
│   ├── README.md                  # Dataset card, curation protocol, and oracle specs
│   └── ZINC500/
│       ├── database.csv           # 248,962 ZINC reference molecules (10K sampled w/ seed=42)
│       ├── single/                # Single-property physicochemical + DRD2+ & JNK3+ bioactivity tasks
│       └── multi/                 # Multi-property physicochemical editing tasks
└── searchdrug-main/
    ├── config.py                  # Hyperparameters & leave-one-out ablation switches
    ├── data.py                    # Test split (N=100, seed=0) & 10K reference library loader
    ├── llm_client.py              # Frozen-LLM backends: local HuggingFace bf16 & OpenAI-compatible vLLM
    ├── metrics.py                 # Dual-protocol evaluator (Corrected + Original protocol, Hit@0.3/0.4/0.5, QED/SA/PAINS)
    ├── oracles.py                 # Pure-NumPy TDC DRD2 (RBF-SVM) & JNK3 (100-tree RF) oracles
    ├── oracles/
    │   ├── drd2_oracle.npz        # Exact DRD2 oracle weights (max abs error <= 1.74e-14 vs PyTDC)
    │   └── jnk3_oracle.npz        # Exact JNK3 oracle weights (max abs error = 0.00 vs PyTDC)
    ├── prompts.py                 # English prompt templates & SMILES output cleaner
    ├── search.py                  # SearchDrugRunner, AgentDrugPlusRunner (AgentDrug+), and BestOfNRunner
    ├── verifier.py                # Deterministic RDKit/TDC verifier V(m), G(m), Delta_net(m), anchor retrieval
    ├── run.py                     # Single-task CLI runner
    └── run_suite.py               # Multi-task suite runner (28-task main, iso-compute, ablations, bioactivity)
```

---

## Installation

```bash
conda create -n searchdrug python=3.11 -y
conda activate searchdrug
pip install -r requirements.txt
```

> **Note**: Install a PyTorch wheel matching your CUDA version if running on GPU (all paper experiments use native `bfloat16` without quantization).

---

## Quick Start

### 1. Run `SearchDrug` on a Single Task (Local HuggingFace `bfloat16`)

```bash
cd searchdrug-main

# Antagonistic multi-property task (loose threshold)
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b

# Nonlinear TDC bioactivity task (strict threshold: +0.10)
python run.py --method searchdrug --task ZINC500/single/DRD2+ --hit-thres 1 --llm qwen2.5-7b
```

If you have local HuggingFace weights downloaded, pass `--model-path /path/to/checkpoint`.

### 2. Run `AgentDrug+` (Optimized Single-Trajectory Baseline) or Iso-Compute Baselines

```bash
# AgentDrug+ (T=3 linear refinement with bug fixes, clean recovery, deduplication, and best-valid fallback)
python run.py --method agentdrug_plus --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b --max-rounds 3

# Deep linear AgentDrug+ (T=9)
python run.py --method agentdrug_plus --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b --max-rounds 9

# Flat parallel Best-of-N (N=9) and RAG-Best-of-N (N=9)
python run.py --method bon     --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b --best-of-n 9
python run.py --method rag_bon --task ZINC500/multi/LogP+TPSA+ --hit-thres 0 --llm qwen2.5-3b --best-of-n 9
```

### 3. Run Component Ablations & Zero-DB Stress Test

```bash
# w/o Slot-2 Reference-Free Local Refinement
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --no-local-branch

# w/o Multi-Hop Frontier Relay (Root Reset only)
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --no-frontier-relay

# w/o Safety Gate (tau_relay = 0, no Delta_net filter)
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --no-safety-gate

# Banking policy ablations (early_stop or discard)
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --banking-mode early_stop
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --banking-mode discard

# Retrieval-free stress test (Zero-DB)
python run.py --method searchdrug --task ZINC500/multi/LogP+TPSA+ --hit-thres 1 --llm qwen2.5-3b --disable-retrieval
```

### 4. High-Throughput 70B Evaluation via Local `vLLM` (`bfloat16`)

Start a local OpenAI-compatible `vLLM` server (e.g., on `2 x 96GB` GPUs with tensor parallelism):

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --served-model-name llama-3.1-70b \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --port 8000
```

Then run full benchmark suites with concurrent workers:

```bash
cd searchdrug-main
python run_suite.py --suite main_28     --llm llama-3.1-70b --api-base http://127.0.0.1:8000/v1 --api-model llama-3.1-70b --workers 48
python run_suite.py --suite iso_compute --llm llama-3.1-70b --api-base http://127.0.0.1:8000/v1 --api-model llama-3.1-70b --workers 48
python run_suite.py --suite ablations   --llm llama-3.1-70b --api-base http://127.0.0.1:8000/v1 --api-model llama-3.1-70b --workers 48
python run_suite.py --suite bioactivity --llm llama-3.1-70b --api-base http://127.0.0.1:8000/v1 --api-model llama-3.1-70b --workers 48
```

---

## Summary of Main Results (Native `bfloat16`)

### 28 ZINC500 Physicochemical Benchmarks (Macro Average, Corrected Protocol)

| Backbone | Method | Hit (%) | **Hit@0.5 (%)** | Morgan-FTS | Validity (%) | Avg Calls | PAINS Clean (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-3B** | AgentDrug+ | 35.50 | 18.39 | 56.13 | 80.89 | 3.95 | 95.5 |
| | **SearchDrug** | **48.61** | **30.57** | **58.85** | **97.36** | 7.38 | **96.1** |
| **Qwen2.5-7B** | AgentDrug+ | 40.89 | 28.57 | 66.39 | 91.39 | 3.84 | 95.6 |
| | **SearchDrug** | **54.86** | **44.39** | **67.18** | **99.54** | 6.62 | **96.1** |
| **Llama-3.1-8B** | AgentDrug+ | 57.43 | 21.36 | 44.73 | 89.82 | 3.16 | 94.6 |
| | **SearchDrug** | **71.68** | **35.89** | **49.01** | **99.68** | 7.07 | **95.4** |
| **Llama-3.1-70B** | AgentDrug+ | 60.04 | 51.39 | 64.85 | 96.21 | 2.59 | 93.5 |
| | **SearchDrug** | **75.46** | **66.00** | 64.72 | **99.75** | **4.94** | **94.2** |

### Nonlinear TDC Bioactivity Benchmarks (`DRD2+` & `JNK3+`, 4-Task Average)

| Backbone | Method | Hit (%) | **Hit@0.5 (%)** | Validity (%) | Relative Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Qwen2.5-3B** | AgentDrug+ -> **SearchDrug** | 5.50 -> **12.75** | 0.75 -> **1.50** | 77.50 -> **98.00** | 2.32x Hit / 2.00x Hit@0.5 |
| **Qwen2.5-7B** | AgentDrug+ -> **SearchDrug** | 6.75 -> **12.75** | 2.75 -> **5.50** | 93.25 -> **99.25** | 1.89x Hit / 2.00x Hit@0.5 |
| **Llama-3.1-8B** | AgentDrug+ -> **SearchDrug** | 23.50 -> **26.75** | 1.25 -> **2.50** | 91.25 -> **99.75** | 1.14x Hit / 2.00x Hit@0.5 |
| **Llama-3.1-70B** | AgentDrug+ -> **SearchDrug** | 7.25 -> **17.75** | 2.25 -> **8.00** | 98.25 -> **99.75** | **2.45x Hit / 3.56x Hit@0.5** |

---

## Dual-Protocol Evaluation

Every run writes `predictions.csv`, `traces.jsonl`, and `summary.json` reporting **both**:
1. **Corrected Protocol**: exact denominator $N=100$, multiplier $100.0$, similarity-constrained $\text{Hit}@\{0.3, 0.4, 0.5\}$, Morgan-FTS, Validity, QED, SA Score, and PAINS clean rate;
2. **Original AgentDrug Protocol**: exact reproduction of the legacy evaluator for direct apples-to-apples comparison against published tables in prior work.

---

## License

This project is released under the [MIT License](LICENSE).
