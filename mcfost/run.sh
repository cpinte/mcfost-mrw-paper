#!/bin/bash
# Temperature runs of the Pinte et al. 2009 disc, standard Monte Carlo or MRW.
#
# Usage: ./run.sh <label> <mcfost_binary> <tau> <seed> [mcfost options...]
#   output directory: runs/<label>_t<tau>_s<seed> (temperatures in seed=<seed>/data_th),
#   log in runs/<label>_t<tau>_s<seed>.log
# Examples:
#   ./run.sh std   $MCFOST 1e6 1 -no_mrw                  # reference, seeds 1 and 2
#   ./run.sh g5new $MCFOST 1e6 1 -mrw 5                   # corrected MRW (v2026.12.0)
#   ./run.sh g5old $MCFOST_OLD 1e6 1 -mrw 5               # MRW before the correction
#   ./run.sh dstd  $MCFOST 1e6 1 -no_mrw -diff_approx     # with the diffusion approximation (2D PDA)
# MCFOST_OLD: build commit 0bde51cc (mrw before the correction), e.g.
#   git worktree add /tmp/mrw_old 0bde51cc && make -C /tmp/mrw_old/src
# Threads: OMP_NUM_THREADS (default 8).
set -e
label=$1; bin=$2; tau=$3; seed=$4; shift 4
cd "$(dirname "$0")"
mkdir -p runs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
name=runs/${label}_t${tau}_s${seed}
rm -rf $name
$bin p$tau.para -star_bb -root_dir $name -seed $seed "$@" > $name.log 2>&1
grep -q 'Temperature calculation complete in' $name.log || { echo "$name: failed (see $name.log)"; tail -5 $name.log; exit 1; }
echo "$name: $(grep -o 'Temperature calculation complete in.*' $name.log | head -1)"
