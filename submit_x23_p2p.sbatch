#!/bin/bash
# All-frequency CamCASP responses of the 23 molecules on a Slurm cluster, one array task per molecule.
# Submit from this folder, with CAMCASP set:
#   mkdir -p slurm_logs && sbatch submit_x23_p2p.sbatch
# Fill in for your cluster: the account (-A), the queue (-q), and the lines that activate an environment
# with Psi4. Larger molecules need more than 8 h and 64 GB (see README): raise -t, --mem
# and CAMCASP_MEMORY_GB (4 GB below --mem) and pick their tasks with --array.
#SBATCH -A <account>
#SBATCH -q <queue>
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J x23p2p
#SBATCH --array=0-22
#SBATCH -o slurm_logs/%x_%A_%a.out
set -eo pipefail

# Activate an environment with Psi4 here, for example:
#   module load <module that provides conda>
#   source "$(conda info --base)/etc/profile.d/conda.sh"
#   conda activate <environment>

export CAMCASP=${CAMCASP:?set CAMCASP to the CamCASP folder before sbatch}
export PATH="$CAMCASP/bin:$PATH"
export ARCH=x86-64
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CAMCASP_MEMORY_GB=60

cd "$SLURM_SUBMIT_DIR"
MOLS=($(python -c 'import p2p_responses_allfreq as m; print(" ".join(m.ALL23))'))
MOL=${MOLS[$SLURM_ARRAY_TASK_ID]}

echo "=== $MOL  host=$(hostname)  cpus=$SLURM_CPUS_PER_TASK  start=$(date) ==="
python p2p_responses_allfreq.py "$MOL"
echo "=== $MOL  done=$(date) ==="
