#!/bin/bash
### Two neurons, one property of the data changed at a time (run_factors.py). Submit from the repository folder:
###   sbatch run_factors.sbatch sym1d asym1d sym5d
### Every finished case and radius is saved; a requeue continues from there.
#SBATCH --partition cpu
#SBATCH --time 1-00:00:00
#SBATCH --job-name run_T
#SBATCH --output run_T-%J.out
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
python run_factors.py "$@" --workers "$SLURM_CPUS_PER_TASK"
