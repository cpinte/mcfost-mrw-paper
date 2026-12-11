"""Walk after an absorption and the tabulated non-grey kernel for dust variants with the same kext
and albedo as the benchmark dust but another phase function (study Sect. 3.7, step 6), selected by
the environment: MRW_ISOTROPIC=1 (g = 0) or MRW_HG_G=<g> (Henyey-Greenstein, e.g. 0.95); or another
dust, MRW_DUST=mrn / small (data_<name>, from mcfost/dust_<name>.para -dust_prop).
  - Bjorkman & Wood slab with live temperatures: old trigger vs walk after an absorption (skipped
    with --kernel-only);
  - slabs at fixed T (exact mid-plane T of a pilot run): old trigger, walk after an absorption with
    the MCFOST kernel and with the tabulated kernel (A + joint exit, nongrey_kernel.py).
Usage: MRW_HG_G=0.95 python3 test_dust_variants.py [--kernel-only]
       MRW_DUST=mrn python3 test_dust_variants.py --no-kernel   (without the tabulated kernel)
   (writes results/dust_variant<tag>.txt, kernel tables in results/kernel<tag>_*.npz)
"""
import os
import sys
import numpy as np
import test_slab_bw as bw
import test_slab_nongrey as ng
from nongrey_kernel import Kernel, G_KER

N = {"centre": 10000, "surface": 60000}

if __name__ == "__main__":
    if not ng.DUST_TAG:
        sys.exit("set MRW_ISOTROPIC=1, MRW_HG_G=<g> or MRW_DUST=<name>")
    kernel_only = "--kernel-only" in sys.argv
    use_kernel = "--no-kernel" not in sys.argv
    os.makedirs("results", exist_ok=True)
    out = open(f"results/dust_variant{ng.DUST_TAG}.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    C = 1.0
    for _ in range(3):
        T, e, _, _ = bw.run(None, C=C, n_tot=20000, seed=99)
        C *= (np.interp(1250.0, bw.T_GRID, bw.Q_T) - bw.Q_T[0]) / (np.interp(T[bw.NCELL // 2], bw.T_GRID, bw.Q_T) - bw.Q_T[0])
    w = ng.wdb / ng.wdb.sum()
    log(f"# Dust variant {ng.DUST_TAG[1:]}: dB/dT means at 1250 K albedo {(w * ng.alb).sum():.3f}, g {(w * ng.g_lam).sum():.3f},"
        f" kappa_ref / chi_R {ng.KAPPA_REF:.3f} (lengths in Rosseland transport mfp of this dust)")
    if kernel_only:
        T_FIX = float(bw.run(None, C=C, n_tot=20000, seed=98)[0][bw.NCELL // 2])
    else:
        ex = [bw.run(None, C=C, n_tot=100000, seed=s) for s in (1, 2, 3)]
        Tex = np.mean([bw.sym(r[0]) for r in ex], axis=0)
        T_FIX = float(Tex[0])
        log("# Bjorkman & Wood slab, live T: T differences to exact [%] (centre, middle, surface cells),"
            " mean +- error over 3 seeds; walks, interactions per packet")
        log(f"exact transport: T = {Tex[0]:.1f}, {Tex[1]:.1f}, {Tex[2]:.1f} K, {ex[0][3]:.0f} interactions per packet")
        for g in (2.0, 5.0):
            for lab, kw in (("old trigger", {}), ("walk after an absorption", {"after_abs": True})):
                rr = [bw.run(g, C=C, n_tot=100000, seed=10 + s, **kw) for s in range(3)]
                d = np.array([100 * (bw.sym(r[0]) / Tex - 1) for r in rr])
                m, er = d.mean(0), d.std(0, ddof=1) / np.sqrt(3)
                log(f"gamma {g:g} {lab:26s} " + " ".join(f"{a:+6.2f} +-{b:5.2f}" for a, b in zip(m, er))
                    + f"  walks {np.mean([r[2] for r in rr]):.1f} n_int {np.mean([r[3] for r in rr]):.0f}")

    bw.temperature = lambda e, C, n: np.full(np.shape(e), T_FIX) if np.ndim(e) else T_FIX
    ker = Kernel([T_FIX], n_walk=40000) if use_kernel else None
    log(f"\n# Fixed T = {T_FIX:.1f} K" + (": kernel A(gamma) = " + ", ".join(f"{g:g}: {a:.3f}" for g, a in zip(G_KER, ker.A[0]))
                                           if use_kernel else ""))
    log("# dE/E [%] vs exact transport, mean +- error over 3 seeds")
    for source in ("surface", "centre"):
        exm = np.mean([bw.run(None, n_tot=N[source], seed=s, source=source)[1] for s in (1, 2, 3, 4)], 0)
        for g in (2.0, 5.0):
            for lab, kw in (("old trigger, MCFOST kernel", {}),
                            ("after abs, MCFOST kernel", {"after_abs": True}),
                            ("after abs, A + joint exit", {"after_abs": True, "fix": ("A", "joint")}))[:3 if use_kernel else 2]:
                rr = [bw.run(g, n_tot=N[source], seed=s, source=source, kernel=ker, **kw)[1] for s in (11, 12, 13)]
                d = [100 * (r.sum() / exm.sum() - 1) for r in rr]
                log(f"source {source:7s} gamma {g:g} {lab:26s} total {np.mean(d):+6.2f} +- "
                    f"{np.std(d, ddof=1) / np.sqrt(3):4.2f}  cells " + " ".join(f"{x:+.1f}" for x in 100 * (np.mean(rr, 0) / exm - 1)))
    out.close()
