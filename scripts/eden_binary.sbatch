#!/usr/bin/env bash
# Binary task (persuasion present / absent) on the Eden cluster. The models run one after
# another on the same GPU, so the job waits in the queue only once.
#
#   sbatch scripts/eden_binary.sbatch                                      # bielik, pllum, mistral_nemo
#   sbatch --time=02:00:00 --export=ALL,MODELS="pllum mistral_nemo" scripts/eden_binary.sbatch
#
# Run from the repository root, after `mkdir -p logs` (Slurm does not create the folder).
# For every model the job starts the vLLM server, waits until it answers, runs the pilot and
# calibration roles of semeval_pl_binary with prompt p1, analyses both runs and stops the server.
# An interrupted job can be submitted again: routing.run continues where it stopped.
#
# Expected environments (paths can be changed with the variables below):
#   VLLM_BIN  vllm binary from the server environment (README, "Run an experiment on a GPU")
#   PYTHON    python of the analysis environment with `pip install -e .`
# If the compute nodes have no internet access, download the weights on the login node first,
# e.g. `huggingface-cli download speakleash/Bielik-11B-v3.0-Instruct-awq --revision <rev>`.
#
#SBATCH --job-name=binary
#SBATCH --account=19-stud-2627-z
#SBATCH --partition=student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODELS="${MODELS:-bielik pllum mistral_nemo}"
VLLM_BIN="${VLLM_BIN:-$HOME/envs/vllm/bin/vllm}"
PYTHON="${PYTHON:-$HOME/envs/nlp-routing/bin/python}"
export GPU_UTIL="${GPU_UTIL:-0.90}"  # the card is not shared with a desktop session here
export HF_HUB_OFFLINE=1  # weights are downloaded on the login node, compute nodes may have no internet
# A node has two GPUs, so another job (ours or someone else's) can run vLLM on the same node.
# A port taken from the job id keeps our jobs apart and stays off the default port 8000.
export PORT=$((10000 + SLURM_JOB_ID % 10000))
URL="http://127.0.0.1:$PORT/v1"

echo "job $SLURM_JOB_ID on $(hostname), port $PORT, models: $MODELS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

SERVER_PID=""
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for MODEL in $MODELS; do
  echo "=== $MODEL, $(date +%H:%M:%S)"
  LOG="logs/vllm_${MODEL}_${SLURM_JOB_ID}.log"
  VLLM_BIN="$VLLM_BIN" scripts/serve_vllm.sh "$MODEL" > "$LOG" 2>&1 &
  SERVER_PID=$!

  # wait up to 20 minutes for the model to load
  for _ in $(seq 240); do
    if curl -sf "$URL/models" > /dev/null; then break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "vLLM exited, see $LOG" >&2; exit 1; fi
    sleep 5
  done
  curl -sf "$URL/models" > /dev/null || { echo "vLLM did not start in time" >&2; exit 1; }

  for ROLE in pilot calibration; do
    "$PYTHON" -m routing.run "configs/${MODEL}.yaml" --source semeval_pl_binary --role "$ROLE" --prompt p1 --base-url "$URL"
    "$PYTHON" -m routing.analyze "outputs/runs/${MODEL}_semeval_pl_binary_${ROLE}_p1"
  done

  # free the GPU before the next model
  kill "$SERVER_PID"
  wait "$SERVER_PID" 2>/dev/null || true
done
