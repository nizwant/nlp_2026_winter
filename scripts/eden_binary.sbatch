#!/usr/bin/env bash
# Binary task (persuasion present / absent) on the Eden cluster, one model per job.
#
#   sbatch --export=ALL,MODEL=bielik scripts/eden_binary.sbatch
#   sbatch --export=ALL,MODEL=pllum scripts/eden_binary.sbatch
#   sbatch --export=ALL,MODEL=mistral_nemo scripts/eden_binary.sbatch
#
# Run from the repository root, after `mkdir -p logs` (Slurm does not create the folder).
# The job starts the vLLM server on its GPU, waits until it answers, runs the pilot and
# calibration roles of semeval_pl_binary with prompt p1 and analyses both runs.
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
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODEL="${MODEL:-bielik}"
VLLM_BIN="${VLLM_BIN:-$HOME/envs/vllm/bin/vllm}"
PYTHON="${PYTHON:-$HOME/envs/nlp-routing/bin/python}"
export GPU_UTIL="${GPU_UTIL:-0.90}"  # the card is not shared with a desktop session here

echo "job $SLURM_JOB_ID on $(hostname), model $MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# server in the background, stopped when the job ends
VLLM_BIN="$VLLM_BIN" scripts/serve_vllm.sh "$MODEL" > "logs/vllm_${MODEL}_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

# wait up to 20 minutes for the model to load
for _ in $(seq 240); do
  if curl -sf "http://127.0.0.1:8000/v1/models" > /dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "vLLM exited, see logs/vllm_${MODEL}_${SLURM_JOB_ID}.log" >&2; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:8000/v1/models" > /dev/null || { echo "vLLM did not start in time" >&2; exit 1; }

for ROLE in pilot calibration; do
  "$PYTHON" -m routing.run "configs/${MODEL}.yaml" --source semeval_pl_binary --role "$ROLE" --prompt p1
  "$PYTHON" -m routing.analyze "outputs/runs/${MODEL}_semeval_pl_binary_${ROLE}_p1"
done
