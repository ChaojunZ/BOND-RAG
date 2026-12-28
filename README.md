# BOND-RAG

**Boundary-Aware Graph Collaboration for Federated Retrieval-Augmented Generation**

This repository provides the research implementation of BOND-RAG, a federated retrieval-augmented generation framework designed for cross-client evidence retrieval under a constrained client-access budget.

## Overview

BOND-RAG constructs local graph–text indexes at individual clients, aligns entity fingerprints across clients, and selectively publishes provenance-aware boundary relations. The resulting boundary graph is used to identify clients that provide complementary evidence for a given query. All methods in the primary evaluation follow a common local indexing and answer generation protocol.

## Installation

The implementation uses Python, CUDA-enabled PyTorch, LightRAG, BGE-M3, and Qwen2.5-7B-Instruct. Software dependencies are specified in `pyproject.toml`. The reported experiments were conducted using an NVIDIA GeForce RTX 5090 GPU. The installed PyTorch and CUDA versions must be compatible with the target hardware and GPU driver.

Execute the following commands from the repository root to configure the experimental environment:

```bash
conda create -n bond-rag python=3.12 -y
conda activate bond-rag
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
```

Language model inference requires vLLM compatible with the target GPU and PyTorch/CUDA environment. Configure the Python module search path:

```bash
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

## Data and model preparation

The experimental evaluation is conducted on three benchmarks: HotpotQA (distractor development split), 2WikiMultiHopQA (development split), and RAGBench EManual (an expanded evaluation set derived from the training split). This repository does not redistribute the original datasets or model weights.

| Dataset | Evaluation queries per run | Clients | Source |
| :--- | ---: | ---: | :--- |
| HotpotQA | 300 | 10 | [HotpotQA](https://hotpotqa.github.io/) |
| 2WikiMultiHopQA | 300 | 10 | [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) |
| EManual | 300 | 10 | [RAGBench EManual](https://huggingface.co/datasets/galileo-ai/ragbench/tree/main/emanual) |

Acquire the original datasets using the following script:

```bash
bash scripts/download_data.sh
```

If automated download is unavailable, obtain the original dataset files separately and place them at the following paths:

```text
data/raw/hotpot_dev_distractor_v1.json
data/raw/2wiki/dev.json
data/raw/emanual_ragbench/train-00000-of-00001.parquet
data/raw/emanual_ragbench/test-00000-of-00001.parquet
```

Subsequently, execute the data verification script:

```bash
python scripts/verify_data.py
```

To support reproducibility, the data acquisition and verification procedure records SHA-256 checksums of the source files in `data/raw/download_sha256.json`. The 2WikiMultiHopQA download script specifies a pinned mirror. Following data preparation, the 15 reference query digests are verified, and the document-to-client assignment for each prepared dataset is stored in its corresponding `client_partitions.json` file.

Retrieve the embedding and language generation model weights:

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
python -m bond_rag_core --config configs/hotpot300_10clients.yaml download --what models
```

The embedding model [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) and the generation model [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) are stored in `models/bge-m3` and `models/Qwen2.5-7B-Instruct`, respectively. Use identical model weights across experiments.

### Language model inference service

Initialize the vLLM inference service in a separate terminal:

```bash
QWEN_GPU=0 QWEN_PORT=8000 bash scripts/start_qwen.sh
```

The experimental configurations specify the OpenAI-compatible endpoint `http://127.0.0.1:8000/v1` and the served model identifier `Qwen/Qwen2.5-7B-Instruct`. Verify service availability before initiating the experiments:

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

Assign embedding and language model inference to separate GPUs when available. `EMBED_GPU` specifies the physical GPU for embedding inference, exposed as logical device `cuda:0`.

## Experimental reproduction

### Preliminary verification

Five-query retrieval-only verification with full dataset preparation and indexing:

```bash
DATASETS="hotpot" BUDGETS="2" EMBED_GPU=1 LIMIT=5 RUN_ANSWERS=0 \
bash scripts/run_main.sh 42
```

### Main evaluation

To reproduce the primary evaluation, execute BOND-RAG with a client-access budget of two across all three benchmarks and five experimental seeds:

```bash
DATASETS="hotpot 2wiki emanual" BUDGETS="2" EMBED_GPU=1 \
bash scripts/run_main.sh 42 43 44 45 46
```

The experiment pipeline performs dataset preparation, local and boundary index construction, and BOND-RAG evaluation using cached query profiles. Valid intermediate artifacts are reused to avoid redundant computation. Interrupted evaluations can resume from the last completed query. Data partitions, indexes, and evaluation outputs are maintained separately for each experimental seed.

### Evaluation across client-access budgets

To assess the effect of the client-access budget, vary the budget while holding the corpora, index configurations, query profiles, and reader fixed:

```bash
DATASETS="hotpot 2wiki emanual" BUDGETS="2 3 4 5" EMBED_GPU=1 \
bash scripts/run_main.sh all
```

The argument `all` executes seeds 42–46 sequentially. Each seed has an independent output directory.

### Evaluation outputs and statistical analysis

The evaluation procedure records per-query predictions, retrieval scores, client coverage, latency, communication volume, and run manifests at the following path:

```text
results/bond_rag/multiseed/seed<seed>/<dataset>/n300_ans1/B<budget>_bond_rag.jsonl
```

The dataset identifiers used in the output paths are `hotpot300`, `2wiki300`, and `emanual300_train_qseed42`.

Aggregate the BOND-RAG evaluation results across five runs to obtain the mean and sample standard deviation:

```bash
python scripts/summarize.py --budgets 2 --out results/main_summary.csv
python scripts/summarize.py --budgets 2 3 4 5 --out results/budget_summary.csv
```

In the aggregated CSV files, retrieval, answer, and routing scores are expressed as percentages, communication volume is reported in bytes, and latency is reported in seconds. Each run manifest records the experimental configuration, input digests, evaluated method, and measurement protocol. Online latency excludes frozen query analysis and offline index construction. Communication volume is quantified using the serialized request and response payloads prior to evidence fusion.

Statistical significance is assessed using `scripts/significance.py`, which implements two-sided paired sign-flip tests with 10,000 randomizations, grouped by query identifier. The Holm correction is applied across the seven method comparisons for each dataset, budget, and metric. The analysis requires the complete per-query prediction files and their associated run manifests.

### System-level measurements

Measure boundary publication, boundary graph construction, and optional path exploration after index construction:

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/measure_system.py \
  --config configs/hotpot300_10clients.yaml \
  --profiles results/bond_rag/multiseed/seed42/profiles/hotpot300_n300.json \
  --out results/system/hotpot42.json
```

The measurement procedure constructs a temporary boundary graph without modifying the graph used for evaluation. It records wall-clock execution time, serialized payload sizes, the size of the integrated boundary graph, and process peak resident set size (RSS). Online retrieval and reader execution times are recorded separately by the main evaluator.

## Evaluation protocol

- **Experimental seeds and client partitioning.** The evaluation uses five experimental seeds: **42, 43, 44, 45, 46**. Evaluation queries for HotpotQA and 2WikiMultiHopQA are sampled from their labeled development splits. The EManual evaluation query set is fixed using sampling seed 42, excluding questions from the original test split. Documents are distributed in a balanced manner across ten clients independently for each partition seed, without using supporting-evidence annotations to determine document placement.
- **EManual evaluation.** The train-derived evaluation split comprises 218 unique passages after deduplication, 300 evaluation queries, and 220 disjoint question-only auxiliary queries. Reference answers and supporting-evidence annotations are obtained from RAGBench.
- **Training protocol for learning-based routers.** Separate auxiliary question pools comprise 1,500 queries from each multi-hop benchmark and 220 queries from EManual. Evaluation questions are excluded by both question identifier and normalized text. Each auxiliary pool is divided into training and validation subsets using an 85/15 split. The client ownership of the five highest-ranked documents under dense retrieval provides the supervision signal. RAGRoute and MKP-QA are trained independently for each client partition.
- **Experimental configurations.** The maximum path length is set to 3, the beam width to 8, and the default retrieval depth to 5. The per-client base retrieval budget is six passages, with a maximum expanded candidate pool of 18 passages. The reader receives ten passages, subject to a maximum of two passages per document, and uses a generation limit of 160 tokens. Local same-document expansion and hybrid retrieval follow the released implementation. Complete configuration settings are provided in the YAML files and `bond_rag/options.py`.
- **Comparison protocol.** BOND-RAG is implemented as `bond_rag`. The seven comparative methods in `baselines/` share the local retrieval, reader, and evaluation protocols. Method architectures, hyperparameter settings, and references to upstream implementations are documented in the corresponding source files.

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

The principal implementation components are organized as follows:

- **Boundary relation publication and entity alignment:** `src/bond_rag_core/publisher.py`, `src/bond_rag_core/alignment.py`, and `bond_rag/alignment.py`.
- **Local relation extraction:** `src/bond_rag_core/local_node.py`. Relation extraction uses the pinned LightRAG dependency, with extraction settings specified in the local index configuration.
- **Path exploration and query-conditioned routing:** `src/bond_rag_core/router.py`, `bond_rag/model.py`, and their associated routing and supporting modules.
- **Query analysis and reader prompts:** `src/bond_rag_core/analyzer.py` and `src/bond_rag_core/reader.py`.

## Citation and licensing

If this implementation contributes to your research, please cite the associated paper, *BOND-RAG: Boundary-Aware Graph Collaboration for Federated Retrieval-Augmented Generation*.

The source code is released under the license provided in [LICENSE](LICENSE). Third-party models, software dependencies, and datasets remain subject to their respective licenses and are not distributed as part of the source archive.

Software version information is specified in `pyproject.toml`. Reference evaluation fingerprints are maintained in `reproducibility/source_fingerprints.json`.

## Acknowledgments

We thank the developers of [LightRAG](https://github.com/HKUDS/LightRAG) for their open-source implementation, which is used for local graph–text indexing and relation extraction in BOND-RAG.
