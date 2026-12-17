#!/bin/bash
### Run F: run E for a wide network (k=10) on disk data in R^5 (n=20) with first coordinate +-r; 100 runs (50 seeds x 2 modes) per r.
### Submit from the repository folder:  sbatch run_F.sbatch [arguments for run_wide.py F]
### sbatch config parameters must start with #SBATCH and must precede any other command. To ignore one, add another # (##SBATCH).
#SBATCH --partition cpu                  ### CPU partition (7-day limit)
#SBATCH --time 2-00:00:00                ### time limit, D-H:MM:SS. GD trains 600 runs of 1e9 steps in ~4.5 h, Adam in ~9 h; margins ~1 h
#SBATCH --job-name run_F                 ### job name
#SBATCH --output run_F-%J.out            ### log file, %J is the job number
#SBATCH --gpus=0                         ### no GPU: the experiment runs in double precision on CPU cores
#SBATCH --tasks=1                        ### one process; it runs its own thread and process pools
#SBATCH --cpus-per-task=64               ### cores for that process, passed to --workers below
#SBATCH --mem=16G                        ### RAM; the measurement step starts one Python process per core

### Print some data to the output file ###
echo "SLURM_JOBID=$SLURM_JOBID SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST CPUS=$SLURM_CPUS_PER_TASK"

### Start your code below ####
module load anaconda                     ### load anaconda module
source activate robustnetworks           ### conda environment with numpy, scipy and the C++ compiler (sets CXX)

# Disable Python output buffering
export PYTHONUNBUFFERED=TRUE
# One BLAS thread per process: the margins run in 64 processes of their own
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
# Arguments after the script name go to run_wide.py, for example:
#   sbatch run_F.sbatch --optimizer adam0 --radii 0.5 1 2
# With no arguments: GD, --radii 0.5 1 2, results in results_F_gd/. --spread s scales the other coordinates (results_F_<opt>_s<s>/).
# Resubmitting the same command continues from trained.npz / measured.npz in the output folder.
ARGS=("$@")
if [ ${#ARGS[@]} -eq 0 ]; then ARGS=(--radii 0.5 1 2); fi
python run_wide.py F "${ARGS[@]}" --workers "$SLURM_CPUS_PER_TASK"
