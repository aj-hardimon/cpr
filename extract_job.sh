#!/bin/bash -l
# Build the pose/flow caches on 3 GPUs at once (an SGE array job: 3 tasks).
#   cd /projectnb/cs541/students/$USER/cpr
#   qsub extract_job.sh train          # first: only the 1,008 training videos (needs ~minutes to an hour)
#   qsub extract_job.sh test           # later, only if you want to submit a fused model to Kaggle
# Output: logs in cpr_extract.o<job id>.<task id>. Finished videos are skipped, so you can re-submit after a failure.
#
#$ -P cs541
#$ -o logs/
#$ -N cpr_extract
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=06:00:00
#$ -t 1-3              # 3 tasks. NSHARDS below must be the same number.
#$ -cwd
#$ -j y

NSHARDS=3
SPLIT=${1:-train}

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt
export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export SEA_RAFT_DIR=/projectnb/cs541/students/$USER/SEA-RAFT
export PYTHONUNBUFFERED=1

echo "task $SGE_TASK_ID of $NSHARDS | split $SPLIT | node $(hostname)"
python extract_cache.py --split $SPLIT --what pose flow \
    --cache_dir /projectnb/cs541/students/$USER/cpr_cache \
    --shard $((SGE_TASK_ID - 1)) --n_shards $NSHARDS

