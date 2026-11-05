#!/bin/bash -l

#SBATCH --job-name=semantic-rebuild
#SBATCH --output=slurm_out_%j.txt
#SBATCH -n 8
#SBATCH -N 1
#SBATCH --gres=gpu:3        # number of requested GPUs for run
#SBATCH -p arandu
# #SBATCH --time=24:00:00   # check the limits of the partition
# #SBATCH --mem=32G

set -euo pipefail

PROJECT_NAME="semantic-rebuild-yago"
SRC_DIR="/home/gabriel-nc/${PROJECT_NAME}"
WORK_DIR="/output/gabriel-nc/${PROJECT_NAME}_${SLURM_JOB_ID}"
HF_CACHE="/output/gabriel-nc/hf_cache"      # persistent model cache (not deleted)
IMAGE="semantic-rebuild:latest"

# Folder names, relative to the project root. Used for the copy, the python
# flags and the copy back, so they can never get out of sync.
DATA_DIR="./data/yago45"        # folder with the .ttl files (set to your real name)
PROC_DIR="./data/proc_data"     # intermediate data (graphs, matrices, maps)
RESULTS_DIR="./data/results"    # metrics results

echo "Running on"
hostname
date
nvidia-smi || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# ---------------------------------------------------------------------------
# Cleanup: always runs (success or failure).
# Copies back whatever was produced. The work folder is deleted only if the
# copy succeeded AND there is something to keep.
# ---------------------------------------------------------------------------
copy_back() {
  mkdir -p "${SRC_DIR}/${PROC_DIR}" "${SRC_DIR}/${RESULTS_DIR}" &&
  { [ ! -d "${WORK_DIR}/${PROC_DIR}" ]    || cp -a "${WORK_DIR}/${PROC_DIR}/."    "${SRC_DIR}/${PROC_DIR}/"; } &&
  { [ ! -d "${WORK_DIR}/${RESULTS_DIR}" ] || cp -a "${WORK_DIR}/${RESULTS_DIR}/." "${SRC_DIR}/${RESULTS_DIR}/"; }
}

has_outputs() {
  [ -n "$(find "${WORK_DIR}/${PROC_DIR}" "${WORK_DIR}/${RESULTS_DIR}" -type f -print -quit 2>/dev/null)" ]
}

finish() {
  local status=$?
  echo "Pipeline exit status: ${status}"
  if [ -d "${WORK_DIR}" ]; then
    if ! copy_back; then
      echo "WARNING: copy back failed. Keeping ${WORK_DIR} for manual recovery." >&2
      status=1
    elif [ "${status}" -eq 0 ] && ! has_outputs; then
      echo "WARNING: the run succeeded but ${PROC_DIR}/ and ${RESULTS_DIR}/ have no files." >&2
      echo "Check where main.py wrote its outputs. Keeping ${WORK_DIR}." >&2
      status=1
    else
      rm -rf "${WORK_DIR}"      # !!! frees the space on arandu
      echo "Results copied back and work folder removed."
    fi
  fi
  date
  if [ "${status}" -eq 0 ]; then
    echo "Job finished successfully."
  else
    echo "Job FAILED." >&2
  fi
  exit "${status}"
}
trap finish EXIT

# ---------------------------------------------------------------------------
# Copy the project to arandu (without old outputs and git history)
# ---------------------------------------------------------------------------
mkdir -p "${WORK_DIR}" "${HF_CACHE}"
tar -C "${SRC_DIR}" \
    --exclude="./${PROC_DIR}" --exclude="./${RESULTS_DIR}" --exclude=./.git \
    -cf - . | tar -C "${WORK_DIR}" -xf -
mkdir -p "${WORK_DIR}/${PROC_DIR}" "${WORK_DIR}/${RESULTS_DIR}"

# ---------------------------------------------------------------------------
# Build the image (cached after the first time on this node)
# ---------------------------------------------------------------------------
docker build -t "${IMAGE}" "${WORK_DIR}"

# ---------------------------------------------------------------------------
# Run the pipeline (all paths relative to /workspace, the mounted project)
# ---------------------------------------------------------------------------
docker run --rm \
  --gpus "\"device=${CUDA_VISIBLE_DEVICES:-0}\"" \
  --network host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/hf_cache \
  -e PYTHONUNBUFFERED=1 \
  -v "${WORK_DIR}":/workspace \
  -v "${HF_CACHE}":/hf_cache \
  -w /workspace \
  "${IMAGE}" \
  python main.py \
    --schema-file "./${DATA_DIR}/yago-schema.ttl" \
    --taxonomy-file "./${DATA_DIR}/yago-taxonomy.ttl" \
    --descriptions-file "./${PROC_DIR}/descriptions.json" \
    --results-folder "./${RESULTS_DIR}/" \
    --run-name "slurm_${SLURM_JOB_ID}" \
    --root-nodes http://yago-knowledge.org/resource/Disease http://yago-knowledge.org/resource/Chemical_compound http://yago-knowledge.org/resource/Machine \
    --n-random-leaves 200 200 200 \
    --leaf-padding 9 \
    --models Qwen/Qwen3-Embedding-8B intfloat/multilingual-e5-large-instruct sentence-transformers/paraphrase-multilingual-mpnet-base-v2 \
    --models-kwargs '[
      {"device": "cuda:0", "tokenizer_kwargs": {"padding_side": "left"}, "model_kwargs": {"torch_dtype": "bfloat16"}, "model_query_document_sim_method": true},
      {"device": "cuda:1", "model_query_document_sim_method": true},
      {"device": "cuda:2", "model_query_document_sim_method": false}
    ]' \
    --transform-tau 0.05 \
    --criteria  '{
      "mean_std": [
        { "k": 1 },
        { "k": 2 },
        { "k": 3 },
      ],
      "bernoulli": [{}],
      "volume": [{}],
      "max_f1": [{}],
      "topk": [
        { "k": 1, "extra_ratio": 0.0 },
        { "k": 1, "extra_ratio": 0.2 },
        { "k": 2, "extra_ratio": 0.0 },
      ],
      "arborescence": [
        { "k_cand": 10, "root_quantile": 0.05, "extra_ratio": 0.2 },
        { "k_cand": 20, "root_quantile": 0.05, "extra_ratio": 0.2 },
      ],
    }'
  