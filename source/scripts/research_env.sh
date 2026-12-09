#!/usr/bin/env bash
# Source for the independently versioned token-repair research run.
source /home/MAA/scripts/maa_env.sh
export MAA_RESEARCH_STORAGE=/root/autodl-tmp/maa_answer_utility_repair
export MAA_RESEARCH_ENV="$MAA_RESEARCH_STORAGE/envs/research"
export TMPDIR="$MAA_RESEARCH_STORAGE/tmp"
export PYTHONPATH="/home/MAA${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$MAA_RESEARCH_ENV/bin:$PATH"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
