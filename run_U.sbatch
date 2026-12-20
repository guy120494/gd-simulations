#!/bin/bash
### Unsticking test: push stuck-on neurons off and continue GD (run_unstick.py). Submit from the repository folder:
###   sbatch run_U.sbatch results_F_gd_s0.1:0.5,0.9 results_W_k3_gd:0.5
### Every finished run is saved; resubmitting (or a requeue after preemption) continues from there.
#SBATCH --partition cpu
#SBATCH --time 1-00:00:00
#SBATCH --job-name run_U
#SBATCH --output run_U-%J.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --gpus=0
#SBATCH --tasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=24G
module load anaconda
source activate robustnetworks
export PYTHONUNBUFFERED=TRUE OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python run_unstick.py "$@" --workers "$SLURM_CPUS_PER_TASK"
