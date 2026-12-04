#!/bin/bash -l
# SCC batch job for the CS541 CPR challenge. Use it for runs longer than your interactive session.
#
#   Submit from the folder that holds train.py:
#       cd /projectnb/cs541/students/$USER/cpr
#       qsub train_job.sh --run_name head_only --epochs 15           # flags after the script go to train.py
#   Check:   qstat -u $USER        (qw = waiting, r = running)
#   Output:  cpr_train.o<job id> in this folder (live, because of PYTHONUNBUFFERED)
#   Cancel:  qdel <job id>
#   If your qsub does not pass the flags on, edit the last python line instead.
#
# "#$" lines are requests to the scheduler:
#$ -o logs/            # set logs to folder
#$ -P cs541            # charge the course project
#$ -N cpr_train        # job name
#$ -l gpus=1           # one GPU
#$ -l gpu_c=7.5        # compute capability 7.5 or newer (the course PyTorch cannot use older GPUs)
#$ -pe omp 8           # 4 CPU cores. They decode video for the DataLoader.
#$ -l h_rt=04:00:00    # time limit. The job stops when it ends. Maximum 48 h.
#$ -cwd                # run in the folder you submitted from
#$ -j y                # errors go into the same output file

echo "=========================================================="
echo "Start date : $(date)"
echo "Job ID     : $JOB_ID | Node: $(hostname) | Cores: $NSLOTS"
echo "Arguments  : $@"
echo "=========================================================="

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

# Keep downloaded models out of your 10 GB home folder
export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export PYTHONUNBUFFERED=1

python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# --num_workers comes first, so a --num_workers flag in "$@" overrides it.
python train.py --num_workers 4 "$@"

echo "End date   : $(date)"

