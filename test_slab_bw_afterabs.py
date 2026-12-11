"""Bjorkman & Wood slab (test_slab_bw.py, live and final temperatures) with the walk started only
immediately after an absorption (study Sect. 3.7), compared with the current trigger.
Usage: python3 test_slab_bw_afterabs.py [n_total] [n_seeds]   (writes results/slab_bw_afterabs.txt)
"""
import os
import sys
import numpy as np
import test_slab_bw as bw

if __name__ == "__main__":
    n_tot = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    n_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs("results", exist_ok=True)
    out = open("results/slab_bw_afterabs.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    C = 1.0
    for _ in range(3):
        T, e, _, _ = bw.run(None, C=C, n_tot=20000, seed=99)
        C *= (np.interp(1250.0, bw.T_GRID, bw.Q_T) - bw.Q_T[0]) / (np.interp(T[bw.NCELL // 2], bw.T_GRID, bw.Q_T) - bw.Q_T[0])
    log(f"# Bjorkman & Wood slab ({bw.NCELL} cells of {bw.DZ:g} Rosseland mfp at 1250 K, irradiated), {n_tot} packets,"
        f" {n_seed} seeds, C = {C:.4e}; walk after an absorption vs current trigger")
    log("# T differences to the mean exact T [%] (centre, middle, surface cells), mean +- error over the seeds;"
        " dE/E of the centre cell; walks and transport interactions per packet")
    ex = [bw.run(None, C=C, n_tot=n_tot, seed=s) for s in range(1, n_seed + 1)]
    Tex = np.mean([bw.sym(r[0]) for r in ex], axis=0)
    T_final = np.mean([r[0] for r in ex], axis=0)
    Eex = np.mean([r[1][bw.NCELL // 2] for r in ex])
    log(f"exact transport: T = {Tex[0]:.1f}, {Tex[1]:.1f}, {Tex[2]:.1f} K, {ex[0][3]:.0f} interactions per packet")
    log(f"{'variant':>40} {'centre':>14} {'middle':>14} {'surface':>14} {'dE/E centre':>12} {'walks':>7} {'n_int':>7}")
    for gamma in (2.0, 5.0):
        for lab, kw in ((f"gamma {gamma:g}, live T", {}),
                        (f"gamma {gamma:g}, live T, after abs", {"after_abs": True}),
                        (f"gamma {gamma:g}, live T, after abs, n_min 0", {"after_abs": True, "n_min": 0}),
                        (f"gamma {gamma:g}, final T, after abs", {"after_abs": True, "T_fixed": T_final})):
            rr = [bw.run(gamma, C=C, n_tot=n_tot, seed=10 + s, **kw) for s in range(n_seed)]
            d = np.array([100 * (bw.sym(r[0]) / Tex - 1) for r in rr])
            m, er = d.mean(0), d.std(0, ddof=1) / np.sqrt(n_seed)
            dE = 100 * (np.mean([r[1][bw.NCELL // 2] for r in rr]) / Eex - 1)
            log(f"{lab:>40} " + " ".join(f"{a:+6.2f} +-{b:5.2f}" for a, b in zip(m, er))
                + f" {dE:+11.2f}% {np.mean([r[2] for r in rr]):7.1f} {np.mean([r[3] for r in rr]):7.0f}")
    out.close()
