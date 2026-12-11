#!/bin/bash
# Parameter files for the MCFOST tests, from the Pinte et al. (2009) benchmark files:
# temperature only (no SED), 1.28e7 packets for the temperature.
#   p1e3.para ... p1e6.para: benchmark tau = 1e3 ... 1e6
#   p1e9.para: tau = 1e9 variant (dust mass 3e-2 Msun instead of 3e-5)
#   p<tau>_mrn (tau 1e3-1e6, 1e9): astrosilicate 0.03 um - 1 mm, power index 3.5 (100 sizes);
#   p<tau>_small: 0.1 um astrosilicate. Dust mass scaled by kext(0.81 um) of the
#   benchmark / of the dust (12.21 and 1.305, from data*/kappa.fits.gz) for the same tau
#   (runs.sh tau label 1e5_mrn etc.); dust_mrn.para, dust_small.para: for -dust_prop
#   p1e5_sed, p1e6_sed (and p1e9_sed): temperature and SED (1.28e5 packets per wavelength), for the
#   observables comparison (slurm/obs.sbatch)
# Usage: ./make_para.sh [mcfost checkout]   (default: $MCFOST_DIR, else ~/mcfost). The para files are already in the repository.
set -e
REPO=${1:-${MCFOST_DIR:-$HOME/mcfost}}
B=$REPO/test_suite/benchmarks/Pinte2009
cd "$(dirname "$0")"
for t in 1e3 1e4 1e5 1e6; do
  sed -e '4s/^ *[0-9.e]* /  1.28e7 /' -e '10s/T T F/T F F/' $B/Pinte2009_tau=$t.para > p$t.para
done
sed -e '45s/3.e-5 /3.e-2 /' p1e6.para > p1e9.para
sed -e '56s/.*/  0.03  1000.0 3.5 100 	  amin, amax [mum], aexp, n_grains (log distribution)/' p1e5.para > dust_mrn.para
sed -e '56s/.*/  0.1  0.1 3.5 1 	  amin, amax [mum], aexp, n_grains (log distribution)/' p1e5.para > dust_small.para
for t in 1e3 1e4 1e5 1e6 1e9; do
  m=$(sed -n 45p p$t.para | awk '{print $1}')
  sed -e "45s/^ *[0-9.e+-]* /  $(python3 -c "print(f'{float(\"$m\") * 12.21:.4e}')") /" -e '56s/.*/  0.03  1000.0 3.5 100 	  amin, amax [mum], aexp, n_grains (log distribution)/' p$t.para > p${t}_mrn.para
  sed -e "45s/^ *[0-9.e+-]* /  $(python3 -c "print(f'{float(\"$m\") * 1.305:.4e}')") /" -e '56s/.*/  0.1  0.1 3.5 1 	  amin, amax [mum], aexp, n_grains (log distribution)/' p$t.para > p${t}_small.para
done
for f in p1e*.para; do echo "$f: $(sed -n 4p $f | awk '{print $1}') packets, $(sed -n 10p $f | awk '{print $1,$2,$3}'), dust mass $(sed -n 45p $f | awk '{print $1}')"; done
for t in 1e5 1e6 1e9; do
  sed -e '5s/^ *[0-9.e]*[[:space:]]*/  1.28e5                  /' -e '10s/T F F/T T F/' p$t.para > p${t}_sed.para
done
# grid resolution test (paper, slurm/paper.sbatch): half and double the radial and vertical cells
#   p<tau>_r05: 50 x 35 cells, inner-rim refinement unchanged (n_rad_in 20: with 10 the first cell is
#   in the diffusion zone at tau 1e9 and MCFOST stops), p<tau>_r2: 200 x 140 cells (n_rad_in 40)
for t in 1e6 1e9; do
  sed -e '16s/^ *100 70 1 20 /  50 35 1 20   /' p$t.para > p${t}_r05.para
  sed -e '16s/^ *100 70 1 20 /  200 140 1 40 /' p$t.para > p${t}_r2.para
done
for f in p1e*_r*.para; do echo "$f: grid $(sed -n 16p $f | awk '{print $1,$2,$3,$4}')"; done
