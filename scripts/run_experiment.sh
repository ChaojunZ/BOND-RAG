#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo 'Usage: bash scripts/run_experiment.sh {42|43|44|45|46|all}' >&2
  echo '       bash scripts/run_experiment.sh 42 43 44' >&2
  echo '       SEEDS="42 43 44" bash scripts/run_experiment.sh all' >&2
}
[[ $# -ge 1 ]] || { usage; exit 2; }
if [[ "$1" == all ]]; then
  [[ $# -eq 1 ]] || { usage; exit 2; }
  read -r -a SEED_LIST <<< "${SEEDS:-42 43 44 45 46}"
else
  SEED_LIST=("$@")
fi
[[ ${#SEED_LIST[@]} -gt 0 ]] || { usage; exit 2; }
declare -A seen_seed=()
for seed in "${SEED_LIST[@]}"; do
  [[ "$seed" =~ ^4[2-6]$ ]] || { usage; exit 2; }
  [[ -z "${seen_seed[$seed]:-}" ]] || { echo "Duplicate seed: $seed" >&2; exit 2; }
  seen_seed[$seed]=1
done
if [[ ${#SEED_LIST[@]} -gt 1 && -n "${OUT_ROOT:-}" ]]; then
  echo 'OUT_ROOT can be overridden only for a single seed; use the default for multiple seeds.' >&2
  exit 2
fi

DATASETS="${DATASETS:-hotpot 2wiki emanual}"
BUDGETS="${BUDGETS:-2 3 4 5}"
LIMIT="${LIMIT:-300}"
RUN_ANSWERS="${RUN_ANSWERS:-1}"
EMBED_GPU="${EMBED_GPU:-0}"
TRAIN_QUERIES="${TRAIN_QUERIES:-1500}"
PROTOTYPES="${PROTOTYPES:-8}"
KNN="${KNN:-6}"
RAGROUTE_EPOCHS="${RAGROUTE_EPOCHS:-30}"

EMANUAL_QUERY_SEED=42
EMANUAL_TAG=emanual300_train_qseed42
EMANUAL_TRAIN_SOURCE="${EMANUAL_TRAIN_SOURCE:-data/raw/emanual_ragbench/train-00000-of-00001.parquet}"
EMANUAL_TEST_SOURCE="${EMANUAL_TEST_SOURCE:-data/raw/emanual_ragbench/test-00000-of-00001.parquet}"

[[ "$LIMIT" =~ ^[1-9][0-9]*$ && "$LIMIT" -le 300 ]] || { echo 'LIMIT must be 1..300' >&2; exit 2; }
[[ "$RUN_ANSWERS" == 0 || "$RUN_ANSWERS" == 1 ]] || { echo 'RUN_ANSWERS must be 0 or 1' >&2; exit 2; }
read -r -a DS_LIST <<< "$DATASETS"
read -r -a B_LIST <<< "$BUDGETS"
[[ ${#DS_LIST[@]} -gt 0 && ${#B_LIST[@]} -gt 0 ]] || { echo 'Empty DATASETS/BUDGETS' >&2; exit 2; }
declare -A seen_ds=()
for ds in "${DS_LIST[@]}"; do
  case "$ds" in hotpot|2wiki|emanual) ;; *) echo "Unsupported dataset: $ds" >&2; exit 2;; esac
  [[ -z "${seen_ds[$ds]:-}" ]] || { echo "Duplicate dataset: $ds" >&2; exit 2; }
  seen_ds[$ds]=1
done
declare -A seen_budget=()
for b in "${B_LIST[@]}"; do
  case "$b" in 2|3|4|5) ;; *) echo "Unsupported budget: $b" >&2; exit 2;; esac
  [[ -z "${seen_budget[$b]:-}" ]] || { echo "Duplicate budget: $b" >&2; exit 2; }
  seen_budget[$b]=1
done
export CUDA_VISIBLE_DEVICES="$EMBED_GPU"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p runs/locks data/baselines runs/baselines
read -r -a METHODS <<< "${METHODS:-bond_rag}"
for m in "${METHODS[@]}"; do
  case "$m" in bond_rag|random|dense_centroid|ragroute|mkp_qa|ragspot_full|fedgrag_route|resllm) ;; *) echo "Unknown method $m" >&2; exit 2;; esac
done
NEED_BASELINES=0
for m in "${METHODS[@]}"; do [[ "$m" == bond_rag || "$m" == random ]] || NEED_BASELINES=1; done
ANSWER_ARGS=()
if [[ "$RUN_ANSWERS" == 0 ]]; then ANSWER_ARGS+=(--no-answer); fi


run_one_seed() (
  SEED="$1"
  OUT_ROOT="${OUT_ROOT:-results/bond_rag/multiseed/seed${SEED}}"
  export PYTHONHASHSEED="$SEED"
  if command -v flock >/dev/null; then
    exec 9>"runs/locks/seed${SEED}.lock"
    flock -n 9 || { echo "Seed $SEED is already running." >&2; exit 2; }
  fi
  echo "Starting seed=$SEED datasets=$DATASETS budgets=$BUDGETS output=$OUT_ROOT"
  DATASET_ARGS=()
  for ds in "${DS_LIST[@]}"; do
    TRAIN_SEED=$((2026+SEED))
    NTRAIN="$TRAIN_QUERIES"
    if [[ "$ds" == emanual ]]; then
      TAG="$EMANUAL_TAG"
      NAME="${TAG}_random_10clients_seed${SEED}"
      CFG="configs/${NAME}.yaml"
      PREP="data/${NAME}"
      TRAIN="data/baselines/${NAME}_train_queries.jsonl"
      RAW="$EMANUAL_TRAIN_SOURCE"
      TRAIN_SEED="$EMANUAL_QUERY_SEED"
      NTRAIN=220
      DATASET_NAME=EManual

      if command -v flock >/dev/null; then
        exec 8>"runs/locks/${NAME}.lock"
        flock -n 8 || { echo "Already running: $NAME" >&2; exit 2; }
      fi

      if [[ ! -f "$PREP/manifest.json" && ! -e "$TRAIN" && ! -e "${TRAIN%.jsonl}.metadata.json" ]]; then
        [[ -f scripts/data/emanual.py ]] || { echo 'Missing scripts/data/emanual.py' >&2; exit 2; }
        prep_args=(--mode train --count 300 --query-seed "$EMANUAL_QUERY_SEED" --seeds "$SEED" --train "$EMANUAL_TRAIN_SOURCE" --test "$EMANUAL_TEST_SOURCE")
        if [[ -f "$CFG" ]]; then


          qwen_base=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["models"]["qwen_api_base"])' "$CFG")
          prep_args+=(--qwen-api-base "$qwen_base")
        fi

        if command -v flock >/dev/null; then
          ( flock -x 7; python scripts/prepare_emanual.py "${prep_args[@]}" ) 7>runs/locks/emanual_prepare.lock
        else
          python scripts/prepare_emanual.py "${prep_args[@]}"
        fi
      fi
      [[ -f "$CFG" && -f "$PREP/manifest.json" && -f "$TRAIN" && -f "${TRAIN%.jsonl}.metadata.json" ]] || {
        echo "Incomplete EManual preparation for seed $SEED; check files, do not overwrite existing data." >&2; exit 2;
      }
    else
      TAG="${ds}300"
      NAME="${TAG}_random_10clients_seed${SEED}"
      TRAIN="data/baselines/${TAG}_seed${SEED}_train_queries.jsonl"
      case "$ds" in
        hotpot) RAW=data/raw/hotpot_dev_distractor_v1.json; DATASET_NAME=HotpotQA;;
        2wiki) RAW=data/raw/2wiki/dev.json; DATASET_NAME=2WikiMultiHopQA;;
      esac
      if [[ "$SEED" == 42 ]]; then

        CFG="configs/${TAG}_10clients.yaml"
        PREP="data/${TAG}_random_10clients"
        [[ -f "$CFG" ]] || { echo "Configuration not found: $CFG" >&2; exit 2; }
        if command -v flock >/dev/null; then
          exec 8>"runs/locks/${ds}.lock"
          flock -n 8 || { echo "Dataset indexes are in use by another run: $ds" >&2; exit 2; }
        fi
      else
        CFG="configs/${TAG}_seed${SEED}_10clients.yaml"
        PREP="data/${NAME}"
        [[ -f "$CFG" ]] || { echo "Configuration not found: $CFG" >&2; exit 2; }
      fi
      if [[ "$ds" == 2wiki ]]; then
        if [[ "$SEED" == 42 ]]; then COMPAT=data/raw/2wiki/dev_300_compatible.json
        else COMPAT="data/raw/2wiki/dev_300_compatible_seed${SEED}.json"; fi
        if [[ ! -f "$COMPAT" || ! -f "${COMPAT%.json}.metadata.json" ]]; then
          python scripts/data/convert_2wiki.py --dataset 2wiki --input "$RAW" --output "$COMPAT" --count 300 --seed "$SEED"
        fi
        python scripts/data/verify_conversion.py --input "$RAW" --output "$COMPAT" --seed "$SEED"
      fi
      if [[ ! -f "$PREP/manifest.json" ]]; then
        if [[ -d "$PREP" ]] && [[ -n "$(find "$PREP" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
          echo "Incomplete prepared directory: $PREP. Inspect and archive it before retrying." >&2; exit 2
        fi
        python -m bond_rag_core --config "$CFG" prepare
      fi
    fi

    INDEX_ROOT="runs/baselines/${NAME}"
    ROUTE_CKPT="${INDEX_ROOT}_ragroute.pt"
    MKP_CKPT="${INDEX_ROOT}_mkp_qa.json"
    PUBLICATION="${INDEX_ROOT}_resllm_publication.json"
    PROFILE="${OUT_ROOT}/profiles/${TAG}_n${LIMIT}.json"
    OUT="${OUT_ROOT}/${TAG}/n${LIMIT}_ans${RUN_ANSWERS}"


    python - "$CFG" "$PREP" "$SEED" <<'PY'
import sys
from pathlib import Path
from bond_rag_core.config import load_config
c = load_config(sys.argv[1])
if c.data.seed != int(sys.argv[3]) or Path(c.data.prepared_dir).resolve() != Path(sys.argv[2]).resolve():
    raise SystemExit('Config/seed/prepared directory mismatch; refusing to run.')
PY
    python scripts/data/verify_seed.py --config "$CFG"

    python scripts/verify_partition.py --dataset "$TAG" --seed "$SEED" --prepared "$PREP"
    python scripts/build_indexes.py --config "$CFG"

    if [[ "$NEED_BASELINES" == 1 ]]; then
      python -m baselines --config "$CFG" --index-root "$INDEX_ROOT" prepare-index --prototypes "$PROTOTYPES" --knn "$KNN"
      if [[ "$ds" != emanual && ! -f "$TRAIN" && ! -f "${TRAIN%.jsonl}.metadata.json" ]]; then
        python -m baselines.make_train_queries --dataset "$ds" --source "$RAW" \
          --prepared "$PREP" --output "$TRAIN" --count "$NTRAIN" --seed "$TRAIN_SEED"
      fi
      python scripts/data/verify_train_queries.py --dataset "$ds" --source "$RAW" \
        --prepared "$PREP" --train "$TRAIN" --seed "$TRAIN_SEED" --count "$NTRAIN"
      python -m baselines \
        --config "$CFG" --index-root "$INDEX_ROOT" train-ragroute --train-queries "$TRAIN" \
        --checkpoint "$ROUTE_CKPT" --teacher-k 5 --epochs "$RAGROUTE_EPOCHS"
      python -m baselines.adapters --config "$CFG" --index-root "$INDEX_ROOT" --publication "$PUBLICATION" \
        --mkp-checkpoint "$MKP_CKPT" --train-queries "$TRAIN"
    fi

    mkdir -p "$(dirname "$PROFILE")" "$OUT"
    python -m bond_rag --config "$CFG" profiles --profiles "$PROFILE" --limit "$LIMIT"
    cloud_args=()
    if [[ "${REBUILD_CLOUD:-0}" == 1 ]]; then cloud_args+=(--rebuild); fi
    python -m bond_rag --config "$CFG" build-cloud --alignment conservative "${cloud_args[@]}"

    for b in "${B_LIST[@]}"; do
      for method in "${METHODS[@]}"; do
        cmd=(python -m bond_rag --config "$CFG" evaluate --method "$method" --budget "$b" \
          --limit "$LIMIT" --profiles "$PROFILE" --index-root "$INDEX_ROOT" \
          --output "$OUT/B${b}_${method}.jsonl" --resume)
        case "$method" in
          ragroute) cmd+=(--checkpoint "$ROUTE_CKPT" --train-queries "$TRAIN");;
          mkp_qa) cmd+=(--checkpoint "$MKP_CKPT" --train-queries "$TRAIN");;
          resllm) cmd+=(--publication "$PUBLICATION");;
        esac
        "${cmd[@]}" "${ANSWER_ARGS[@]}"
      done
    done

    python -m bond_rag.report audit "$OUT" --expect "$LIMIT" --require "${METHODS[@]}" --budgets "${B_LIST[@]}"
    DATASET_ARGS+=(--dataset "$DATASET_NAME" "$OUT")
    echo "Completed seed=$SEED dataset=$ds -> $OUT"
    if command -v flock >/dev/null; then exec 8>&-; fi
  done


  REPORT="${OUT_ROOT}/summary_n${LIMIT}_ans${RUN_ANSWERS}.csv"
  if [[ ${#DS_LIST[@]} -ne 3 ]]; then
    suffix=$(IFS=_; echo "${DS_LIST[*]}")
    REPORT="${OUT_ROOT}/summary_${suffix}_n${LIMIT}_ans${RUN_ANSWERS}.csv"
  fi
  python -m bond_rag.report summary "${DATASET_ARGS[@]}" --out "$REPORT"
  echo "SEED $SEED FINISHED: $OUT_ROOT"
)

for seed in "${SEED_LIST[@]}"; do
  run_one_seed "$seed"
done
echo "ALL REQUESTED SEEDS FINISHED: ${SEED_LIST[*]}"
