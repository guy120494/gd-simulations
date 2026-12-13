#!/bin/bash
### Run E: rate experiment with data (-r,-1), (r,1); 464 runs of 1e9 GD steps per value of r.
### Submit from the repository folder:  sbatch run_E.sbatch [arguments for run_experiment.py E]
### sbatch config parameters must start with #SBATCH and must precede any other command. To ignore one, add another # (##SBATCH).
#SBATCH --partition cpu                  ### CPU partition (7-day limit)
#SBATCH --time 0-12:00:00                ### time limit, D-H:MM:SS. Expected run time is about 1 hour on 64 cores
#SBATCH --job-name run_E                 ### job name
#SBATCH --output run_E-%J.out            ### log file, %J is the job number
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

cd "$SLURM_SUBMIT_DIR"
# Arguments after the script name go to run_experiment.py, for example:
#   sbatch run_E.sbatch --radii 0.9 0.95 1.05 --out results_E_near1
# With no arguments: --radii 0.5 2, results in results_E/.
ARGS=("$@")
if [ ${#ARGS[@]} -eq 0 ]; then ARGS=(--radii 0.5 2); fi
python run_experiment.py E "${ARGS[@]}" --workers "$SLURM_CPUS_PER_TASK"
