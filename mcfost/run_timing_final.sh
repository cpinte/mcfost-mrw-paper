#!/bin/bash
# Run times of the temperature step for the paper table of run times, all rows in one session (07/12/2026,
# after the second review): standard MC, original MRW (MCFOST_OLD, 0bde51cc) at gamma 2, 5 and 10, original
# MRW at gamma 10 started after 30 interactions (MCFOST_OLD30), walk after any interaction, final scheme without
# cutoff, frequency cutoff (gamma 5 and 10); tau 1e5, 1e6, 1e9; seeds 1-3, schemes interleaved. One machine,
# nothing else running, on AC power. Labels tf_*; times in the logs (python3 timing_final.py).
# Usage: MCFOST=<v2026.12.0> MCFOST_OLD=<0bde51cc> MCFOST_OLD30=<0bde51cc, n_min_interactions_MRW = 30> \
#          [TZ=5000] ./run_timing_final.sh
# TZ: dark-zone threshold (-tau_dark_zone_eq_th), labels tf<TZ suffix>_* (TZ=5000: tfZ5_*); default 1500, labels tf_*
set -e
cd "$(dirname "$0")"
MCFOST=${MCFOST:-${MCFOST_DIR:-$HOME/mcfost}/src/mcfost}
[ -x "$MCFOST_OLD" ] && [ -x "$MCFOST_OLD30" ] || { echo "set MCFOST_OLD and MCFOST_OLD30"; exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
TF=tf; TZOPT=""
if [ -n "$TZ" ]; then TF=tfZ${TZ:0:1}; TZOPT="-tau_dark_zone_eq_th $TZ"; fi
for s in 1 2 3; do
  for tau in 1e5 1e6 1e9; do
    ./run.sh ${TF}_std $MCFOST $tau $s -no_mrw $TZOPT
    for g in 2 5; do
      ./run.sh ${TF}_g${g}old $MCFOST_OLD $tau $s -mrw $g $TZOPT
      ./run.sh ${TF}_g${g}any $MCFOST $tau $s -mrw $g -mrw_no_cutoff -mrw_after_scatt $TZOPT
      ./run.sh ${TF}_g${g}fin $MCFOST $tau $s -mrw $g -mrw_no_cutoff $TZOPT
    done
    ./run.sh ${TF}_g10old $MCFOST_OLD $tau $s -mrw 10 $TZOPT
    ./run.sh ${TF}_g10old30 $MCFOST_OLD30 $tau $s -mrw 10 $TZOPT
    ./run.sh ${TF}_c5 $MCFOST $tau $s -mrw 5 $TZOPT
    ./run.sh ${TF}_c10 $MCFOST $tau $s -mrw 10 $TZOPT
  done
done
echo all done
