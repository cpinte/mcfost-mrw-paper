#!/bin/bash -l
# Exit law alone with anisotropic scattering (paper Sect. 2.3): test_exit_slab.py, one case per
# array task (0-7: g, albedo = (0, 0.79), (0.58, 0.79), (0.95, 0.79), (0.95, 0.95), gamma 2 and 5).
# Serial numpy, 1 core per task. Output: results/exit_slab_case<k>.txt
#   sbatch [--partition=<partition>] --array=0-7 exit_slab.sbatch
#
#SBATCH --job-name=mrw-exit-slab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH --time=12:00:00
#SBATCH --output=logs/exit_slab_%A_%a.log

# module load <python / numpy modules>   # site specific
# or a virtual environment with numpy (default ~/venv-mrw, created once with:
#   python3 -m venv ~/venv-mrw && ~/venv-mrw/bin/pip install numpy)
VENV=${VENV:-$HOME/venv-mrw}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
python3 -c "import numpy" || { echo "numpy not found: load a python module or create $VENV"; exit 1; }

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}/../.."   # repository root
echo "$(date) $(hostname) case $SLURM_ARRAY_TASK_ID"
python3 test_exit_slab.py ${NPKT:-200000} --case "$SLURM_ARRAY_TASK_ID"
echo "$(date) done"
