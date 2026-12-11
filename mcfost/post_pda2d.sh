#!/bin/bash
# Apply the 2D PDA (mcfost -only_diff_approx, v2026.12.0 or later) to the Monte Carlo temperatures of existing
# runs made with a dark zone. The PDA is a post-processing of the Monte Carlo temperatures, so the result is that
# of a full run with the 2D PDA. Output: runs/<label>P2_t<tau>_s<seed> (Temperature.fits.gz copied from the
# original run, Temperature_DA.fits.gz from the 2D PDA); the original runs are not touched.
# The dark-zone threshold must be that of the original run (TZ, default 5000 as in the paper).
# Usage: ./post_pda2d.sh                 all the paper runs (Fig. maps and Sect. 5.5)
#        ./post_pda2d.sh <label> <tau>
set -e
cd "$(dirname "$0")"
MCFOST_PDA=${MCFOST_PDA:-${MCFOST_DIR:-$HOME/mcfost}/src/mcfost}   # v2026.12.0 or later (2D PDA)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
TZ=${TZ:-5000}
post() {   # label tau
  for d in runs/$1_t$2_s[0-9]*; do
    [ -d "$d" ] || continue
    seed=${d##*_s}
    out=runs/$1P2_t$2_s$seed
    [ -f $out/seed=$seed/data_th/Temperature_DA.fits.gz ] && { echo "skip $out"; continue; }
    mkdir -p $out/seed=$seed/data_th
    \cp -f $d/seed=$seed/data_th/Temperature.fits.gz $out/seed=$seed/data_th/
    $MCFOST_PDA p$2.para -star_bb -root_dir $out -seed $seed -only_diff_approx -tau_dark_zone_eq_th $TZ \
      -Tfile $PWD/$d/seed=$seed/data_th/Temperature.fits.gz > $out.log 2>&1
    # since 7b8f2db5+ (pda-2d), the PDA temperature is written to Temperature.fits.gz: keep the layout of the
    # study (Monte Carlo in Temperature.fits.gz, PDA in Temperature_DA.fits.gz)
    if [ ! -f $out/seed=$seed/data_th/Temperature_DA.fits.gz ]; then
      mv $out/seed=$seed/data_th/Temperature.fits.gz $out/seed=$seed/data_th/Temperature_DA.fits.gz
      \cp -f $d/seed=$seed/data_th/Temperature.fits.gz $out/seed=$seed/data_th/
    fi
    echo "$out: $(grep -o 'Temperature computed with 2D.*' $out.log)"
  done
}
if [ $# -eq 2 ]; then post $1 $2; exit 0; fi
# Fig. maps, middle and bottom rows (1.28e8 packets)
for t in 1e6_n8 1e9_n8; do for l in dstdZ5 dg2oldZ5 dg2scattEZ5 dg2absEZ5 dc5absZ5; do post $l $t; done; done
# Sect. 5.5, gamma 5 at 1.28e7 packets
for l in dstdZ5 dg5oldZ5 dc5absZ5; do post $l 1e6; done
