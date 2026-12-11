"""Grey slab: effect of each correction on its own, without chaining (Table tab:grey of the MRW paper).

The rows of results/slab_hybrid.txt change z0 and the exit law together. Here, with the same code
(test_slab_hybrid.run), slab, reference (4 x n packets, seed 7) and seed 11, unchained steps:
  z0 0     + Lambert                  original kernel without chaining (repeats the table row)
  z0 0     + mu (1 + 1.5 mu)          exit law alone
  z0 0.71  + Lambert                  extrapolated boundary alone
  z0 0.71  + mu (1 + 1.5 mu)          both (repeats the table row)
  z0 0.71  + Eq. (exit), gamma-dependent law of the final scheme
Each variant is also run with seed 12 to give the seed-to-seed difference.

Usage: python3 test_slab_grey_isolate.py [n_packets]   (default 1e5, as the table; writes
results/slab_grey_isolate.txt)
"""
import os
import sys
from test_slab_hybrid import run, NCELL, DZ, N_MIN
from exact_walk import Z0_HOPF

n_pkt = int(sys.argv[1]) if len(sys.argv) > 1 else 100000

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = open("results/slab_grey_isolate.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    log(f"# Slab of {NCELL} cells of {DZ:g} mfp, isotropic source at the centre, {n_pkt} packets, n_min = {N_MIN},"
        " no chaining")
    ref, _, _ = run(None, n=4 * n_pkt, seed=7)
    log(f"# exact transport (4 x {n_pkt}, seed 7): path per packet {ref.sum():.1f} mfp")
    log("# absorbed energy (path) relative to exact transport - 1 [%], total; seed 11, seed 12, mean")
    variants = [
        ("z0 0, Lambert", dict(z0=0.0, exit="lambert")),
        ("z0 0, mu(1+1.5mu)", dict(z0=0.0, exit="eddington")),
        ("z0 0.7104, Lambert", dict(z0=Z0_HOPF, exit="lambert")),
        ("z0 0.7104, mu(1+1.5mu)", dict(z0=Z0_HOPF, exit="eddington")),
        ("z0 0.7104, Eq. exit (final)", dict(z0=Z0_HOPF, exit="fit")),
    ]
    for gamma in (2.0, 3.0, 5.0):
        log()
        log(f"gamma = {gamma:g}")
        log(f"{'variant':>30} {'seed 11':>8} {'seed 12':>8} {'mean':>7}")
        for lab, kw in variants:
            r = [100 * (run(gamma, **kw, chain=False, n=n_pkt, seed=s)[0].sum() / ref.sum() - 1) for s in (11, 12)]
            log(f"{lab:>30} {r[0]:+8.2f} {r[1]:+8.2f} {(r[0] + r[1]) / 2:+7.2f}")
    out.close()
