"""Identity check of the hybrid slab (test_slab_bw.run, fixed T = 1087 K, gamma = 2): each walk is
replaced by exact transport inside the sphere ("clone"), from the actual packet state or with the
start state assumed by the tabulated kernel (isotropic direction "clone_dir", wavelength redrawn
from kappa_abs dB/dT "clone_lam"). The clone must reproduce exact transport; the start-state
variants show how much of the error of the tabulated joint kernel (results/kernel_joint.txt) comes
from the assumed start state.
Usage: python3 test_kernel_clone.py   (writes results/kernel_clone.txt)
"""
import os
import numpy as np
import test_slab_bw as bw

T_FIX = 1087.1
bw.temperature = lambda e, C, n: np.full(np.shape(e), T_FIX) if np.ndim(e) else T_FIX
N = {"surface": 60000, "centre": 10000}
VARIANTS = (("clone", ("clone",)),
            ("clone, isotropic start", ("clone", "clone_dir")),
            ("clone, redrawn start lambda", ("clone", "clone_lam")),
            ("clone, both", ("clone", "clone_dir", "clone_lam")))

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = open("results/kernel_clone.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    log(f"# dE/E [%] vs exact transport (5 cells of 20 Rosseland mfp at 1250 K, fixed T = {T_FIX} K), gamma 2,"
        " mean +- error over 3 seeds")
    for source in ("surface", "centre"):
        ex = [bw.run(None, n_tot=N[source], seed=s, source=source)[1] for s in (1, 2, 3, 4)]
        exm = np.mean(ex, 0)
        sd = np.std([100 * (x.sum() / exm.sum() - 1) for x in ex], ddof=1)
        log(f"source {source:7s} exact, seed scatter of the total {sd:.2f}%")
        for na in (0, 1):
            for lab, fix in VARIANTS:
                r = [bw.run(2.0, n_tot=N[source], seed=s, source=source, fix=fix, n_abs_min=na)[1]
                     for s in (11, 12, 13)]
                d = [100 * (x.sum() / exm.sum() - 1) for x in r]
                rm = np.mean(r, 0)
                log(f"source {source:7s} n_abs_min {na} {lab:28s} total {np.mean(d):+6.2f} +- "
                    f"{np.std(d, ddof=1) / np.sqrt(len(d)):4.2f}  cells "
                    + " ".join(f"{x:+.1f}" for x in 100 * (rm / exm - 1)))
    out.close()
