#!/bin/bash

#SBATCH --time=01:00:00   # walltime
#SBATCH -J "cf_evaluation"   # job name
#SBATCH --array=0-8   # one task per (cloud model, cfSite) pair
#SBATCH --mem-per-cpu=16G
#SBATCH --cpus-per-task=1  # CPUs per task
#SBATCH --output=cf_evaluation_%a.out

module purge
module load julia/1.13.3

# keep in sync with experiment_config.yml
cloud_models=(grid_scale default mlcloud)
cfsite_numbers=(17 23 33)

julia --project=../../../../.buildkite run_evaluation.jl \
    ${cloud_models[$((SLURM_ARRAY_TASK_ID % 3))]} \
    ${cfsite_numbers[$((SLURM_ARRAY_TASK_ID / 3))]}

echo finished
