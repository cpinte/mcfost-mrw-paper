#!/bin/bash -l
# Slurm array job for the paper (07/11/2026): (1) more seeds for the tau = 1e9 observables (study
# Sect. 4.10: temperature + SED, then images at 1, 10 and 1300 um), (2) grid resolution test at tau 1e6
# and 1e9 (half and double resolution). One MCFOST run per array task, run list in runs_paper.txt
# (label, tau label, seed, binary, images, options); other run list: RUNLIST=<file>. See README.md.
#   sbatch [--partition=<partition>] --array=1-50 paper.sbatch
# Account, partition and modules are site specific: give them on the command line or below.
#
#SBATCH --job-name=mcfost-mrw-paper
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2g
#SBATCH --time=06:00:00
#SBATCH --output=logs/paper_%A_%a.log

# module load <compiler / cfitsio / hdf5 modules used to build mcfost>   # site specific

ulimit -s unlimited 2>/dev/null || ulimit -s hard
export MCFOST_UTILS=${MCFOST_UTILS:-$HOME/mcfost/utils}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_STACKSIZE=1024m
MCFOST=${MCFOST:-$HOME/mcfost/src/mcfost}               # v2026.12.0
MCFOST_OLD=${MCFOST_OLD:-$HOME/mcfost_old/src/mcfost}   # clean build of 0bde51cc (MRW before the correction)
MCFOST_OLD30=${MCFOST_OLD30:-$HOME/mcfost_old30/src/mcfost}   # 0bde51cc with n_min_interactions_MRW = 30 (MRW.f90)

cd "${SLURM_SUBMIT_DIR:-.}"
line=$(grep -v '^#' "${RUNLIST:-runs_paper.txt}" | sed -n "${SLURM_ARRAY_TASK_ID}p")
[ -n "$line" ] || { echo "no run for array index $SLURM_ARRAY_TASK_ID"; exit 1; }
read -r label tau seed which img opts <<< "$line"
case $which in
  new) bin=$MCFOST ;;
  old) bin=$MCFOST_OLD ;;
  old30) bin=$MCFOST_OLD30 ;;
  *) echo "unknown binary $which"; exit 1 ;;
esac
[ -f "$bin" ] && [ -x "$bin" ] || { echo "binary $bin not found or not executable"; exit 1; }
echo "$(date) $(hostname) task $SLURM_ARRAY_TASK_ID: $label tau $tau seed $seed $which $opts, $OMP_NUM_THREADS threads, $bin"
"$bin" -version 2>&1 | head -3
# run.sh (one directory up) writes ../runs/<label>_t<tau>_s<seed> and its .log
../run.sh "$label" "$bin" "$tau" "$seed" $opts || { echo "run.sh failed"; exit 1; }
if [ "$img" = 1 ]; then   # images from the temperature of this run, as run_obs.sh
  cd ..
  name=runs/${label}_t${tau}_s$seed
  for wl in 1.0 10 1300; do
    "$bin" p$tau.para -star_bb -root_dir $name -seed $seed -img $wl $opts >> $name.img.log 2>&1
  done
  echo "$name: images done"
fi
echo "$(date) done"
