# BOND-RAG

**Boundary-Aware Graph Collaboration for Federated Retrieval-Augmented Generation**

Research implementation of BOND-RAG, a budget-constrained federated RAG framework for cross-client evidence retrieval.

## Overview

BOND-RAG builds local graph–text indexes, aligns entity fingerprints across clients, selectively publishes boundary relations with provenance, and searches the boundary graph to identify complementary clients. Retrieval and answer generation use the same local index and reader protocol throughout the main evaluation.

## Installation

The experiments use Python, CUDA-enabled PyTorch, LightRAG, BGE-M3, and Qwen2.5-7B-Instruct. Dependency requirements are specified in `pyproject.toml`. Use a CUDA/PyTorch build compatible with your GPU and driver (the paper uses RTX 5090).

From the repository root:

```bash
conda create -n bond-rag python=3.12 -y
conda activate bond-rag
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
```

For inference, install a vLLM release compatible with your GPU and PyTorch/CUDA environment (e.g. `python -m pip install vllm`). Set the module search path before running scripts:

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

## Data and model preparation

The evaluation uses HotpotQA (distractor development split), 2WikiMultiHopQA (development split), and RAGBench EManual (train-based expanded evaluation). Raw datasets and model weights are not redistributed.

| Dataset | Evaluation queries per run | Clients | Source |
| :--- | ---: | ---: | :--- |
| HotpotQA | 300 | 10 | [HotpotQA](https://hotpotqa.github.io/) |
| 2WikiMultiHopQA | 300 | 10 | [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) |
| EManual | 300 | 10 | [RAGBench EManual](https://huggingface.co/datasets/galileo-ai/ragbench/tree/main/emanual) |

Download the raw inputs:

```bash
bash scripts/download_data.sh
```

If online download is unavailable, place the original files at:

```text
data/raw/hotpot_dev_distractor_v1.json
data/raw/2wiki/dev.json
data/raw/emanual_ragbench/train-00000-of-00001.parquet
data/raw/emanual_ragbench/test-00000-of-00001.parquet
```

Then run:

```bash
python scripts/verify_data.py
```

The download/verification script records the input SHA-256 checksums in `data/raw/download_sha256.json`. The 2Wiki downloader includes a pinned mirror. The 15 reference query digests are checked after data preparation; the generated document-to-client mapping is saved as `client_partitions.json` in each prepared dataset directory.

Download the embedding and generation models:

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
python -m bond_rag_core --config configs/hotpot300_10clients.yaml download --what models
```

The model directories are `models/bge-m3` ([BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)) and `models/Qwen2.5-7B-Instruct` ([Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)). When reproducing from previously downloaded weights, use those exact files.

### Start the LLM service

In a separate terminal (with vLLM installed):

```bash
QWEN_GPU=0 QWEN_PORT=8000 bash scripts/start_qwen.sh
```

The experiment configurations use the OpenAI-compatible endpoint `http://127.0.0.1:8000/v1` and the served model name `Qwen/Qwen2.5-7B-Instruct`. Check that the server is ready:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

Use a different physical GPU for embeddings if possible. `EMBED_GPU=1` makes physical GPU 1 visible as logical `cuda:0` to the experiment process; adjust the number to your hardware. Do not start a second server on the same port.

## Reproduce BOND-RAG

### Quick start

A five-query retrieval-only check (the complete 300-query corpus is still prepared and indexed):

```bash
DATASETS="hotpot" BUDGETS="2" EMBED_GPU=1 LIMIT=5 RUN_ANSWERS=0 \
bash scripts/run_main.sh 42
```

### Main evaluation

Run BOND-RAG with a client access budget of two on all three benchmarks and all five experimental seeds:

```bash
DATASETS="hotpot 2wiki emanual" BUDGETS="2" EMBED_GPU=1 \
bash scripts/run_main.sh 42 43 44 45 46
```

The launcher prepares the datasets, builds local and boundary indexes, and evaluates BOND-RAG with cached query profiles. Valid intermediate artifacts are reused, and incomplete evaluations resume from the last completed query. Each seed has its own data, indexes, and results.

### Client-access budget

Evaluate the effect of the budget with the same corpora, index configurations, query profiles and reader:

```bash
DATASETS="hotpot 2wiki emanual" BUDGETS="2 3 4 5" EMBED_GPU=1 \
bash scripts/run_main.sh all
```

The special argument `all` executes seeds 42–46 sequentially. A subset of datasets or seeds can be specified; each seed is isolated in its own result root.

### Results

Per-query predictions, retrieval scores, client coverage, latency, communication bytes and run manifests are written to:

```text
results/bond_rag/multiseed/seed<seed>/<dataset>/n300_ans1/B<budget>_bond_rag.jsonl
```

The three dataset-directory names are `hotpot300`, `2wiki300`, and `emanual300_train_qseed42`.

Aggregate the main method over five runs (mean and sample standard deviation):

```bash
python scripts/summarize.py --budgets 2 --out results/main_summary.csv
python scripts/summarize.py --budgets 2 3 4 5 --out results/budget_summary.csv
```

Retrieval, answer and routing scores are represented as percentages in these CSVs; communication is in bytes and latency in seconds. Run manifests identify the configuration, input digests, method and measurement protocol. Online latency excludes frozen query analysis and offline construction. Communication is measured by serialized request and response payloads, before evidence fusion.

Performance comparisons use `scripts/significance.py`: two-sided paired sign-flip tests with 10,000 randomizations, grouped by query ID, and Holm adjustment across the seven comparisons for each dataset, budget and metric. It reads complete per-query prediction files and their manifests.

### System measurements

After building the indexes, measure the publication and boundary graph construction stages and optionally profile path exploration with cached query profiles:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/measure_system.py \
  --config configs/hotpot300_10clients.yaml \
  --profiles results/bond_rag/multiseed/seed42/profiles/hotpot300_n300.json \
  --out results/system/hotpot42.json
```

The measurement uses a temporary boundary graph, records wall-clock time, serialized payload sizes, integrated graph size and process peak RSS, and leaves the evaluation graph unchanged. Online retrieval and reader times are recorded by the main evaluator.

## Evaluation protocol

- Five experimental seeds: **42, 43, 44, 45, 46**. HotpotQA and 2WikiMultiHopQA sample queries from their labeled development splits; the EManual evaluation queries are fixed with sampling seed 42, excluding questions in the original test split. Documents are balanced across ten clients independently by partition seed, without using supporting-evidence labels for placement.
- EManual uses a train-based evaluation split with 218 unique deduplicated passages, 300 evaluation queries and 220 disjoint question-only auxiliary queries. Reference answers and support annotations are from RAGBench.
- Learning-based routers use separate question pools: 1,500 auxiliary queries from each multi-hop source and 220 for EManual, excluding the evaluation question identifiers and normalized texts. Each pool uses an 85/15 training/validation split, with dense top-five document ownership as the supervision signal. RAGRoute and MKP-QA are trained independently for each partition.
- Main settings: maximum path length 3, beam width 8, default retrieval depth 5, a per-client base budget of six passages with a maximum expanded pool of 18, ten reader passages with at most two per document, and a 160-token generation limit. Local same-document expansion and hybrid retrieval follow the released implementation. See the YAML files and `bond_rag/options.py` for the complete settings.
- The primary method is `bond_rag`. The seven comparison methods in `baselines/` share the local retrieval, reader and evaluation protocol. Architectures, hyperparameters and upstream references are provided in their respective implementations.

## Repository structure

```text
src/bond_rag_core/       Local indexing, LLM/embedding clients, graph publication,
                       entity alignment, query analysis, routing, and reader
bond_rag/               BOND-RAG routing, paths, alignment and shared runtime
baselines/             Comparison methods and learned router training
configs/               Dataset- and seed-specific experimental settings
scripts/
  run_main.sh          Main method
  download_data.sh     Data acquisition and source verification
  summarize.py        Aggregation over seeds
  significance.py     Query-grouped paired tests
  measure_system.py   Boundary construction and path profiling
  data/               Dataset preparation and validation
reproducibility/      Reference query digests and source fingerprints
tests/                 Core tests (package-specific tests are also retained)
```

Key implementation locations: boundary relations and entity alignment are in `src/bond_rag_core/publisher.py`, `src/bond_rag_core/alignment.py` and `bond_rag/alignment.py`; local relation extraction is configured in `src/bond_rag_core/local_node.py` and delegated to the pinned LightRAG dependency. Path exploration and query-conditioned routing are in `src/bond_rag_core/router.py`, `bond_rag/model.py` and the associated routing/support modules. Query and reader prompts are defined in `src/bond_rag_core/analyzer.py` and `src/bond_rag_core/reader.py`. LightRAG extraction settings are specified in the local index configuration.

## Citation and license

If you use this repository, please cite the paper *BOND-RAG: Boundary-Aware Graph Collaboration for Federated Retrieval-Augmented Generation*. See [LICENSE](LICENSE) for the source-code license. Models, dependencies and datasets are governed by their respective licenses; they are not included in the source archive.

Version information is defined in `pyproject.toml`. Reference evaluation fingerprints are recorded in `reproducibility/source_fingerprints.json`.

## Acknowledgments

We thank the [LightRAG](https://github.com/HKUDS/LightRAG) team for their excellent open-source implementation, which provides the foundation for our local indexing and graph construction.
