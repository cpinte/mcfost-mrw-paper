"""Control of the walk-start mechanism (study Sect. 3.7): same dust (kext, albedo) with isotropic
scattering (g = 0, environment variable MRW_ISOTROPIC read by test_slab_nongrey.py; lengths in
Rosseland transport mfp of this dust). If the error of the old trigger comes from the memory of the
incoming direction after a forward scattering, the old trigger (walk also after a scattering) and
the new one (walk only after an absorption) should agree here.
Bjorkman & Wood slab with live temperatures (as test_slab_bw_afterabs.py) and slabs at fixed T.
Usage: python3 test_isotropic_control.py   (writes results/isotropic_control.txt)
"""
import os
os.environ["MRW_ISOTROPIC"] = "1"
import numpy as np                       # noqa: E402
import test_slab_bw as bw                # noqa: E402

N = {"centre": 10000, "surface": 60000}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = open("results/isotropic_control.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    C = 1.0
    for _ in range(3):
        T, e, _, _ = bw.run(None, C=C, n_tot=20000, seed=99)
        C *= (np.interp(1250.0, bw.T_GRID, bw.Q_T) - bw.Q_T[0]) / (np.interp(T[bw.NCELL // 2], bw.T_GRID, bw.Q_T) - bw.Q_T[0])
    ex = [bw.run(None, C=C, n_tot=100000, seed=s) for s in (1, 2, 3)]
    Tex = np.mean([bw.sym(r[0]) for r in ex], axis=0)
    log("# Isotropic scattering (g = 0), same kext and albedo. Bjorkman & Wood slab, live T: T differences to"
        " exact [%] (centre, middle, surface cells), mean +- error over 3 seeds; walks, interactions per packet")
    log(f"exact transport: T = {Tex[0]:.1f}, {Tex[1]:.1f}, {Tex[2]:.1f} K, {ex[0][3]:.0f} interactions per packet")
    for g in (2.0, 5.0):
        for lab, kw in (("old trigger", {}), ("walk after an absorption", {"after_abs": True})):
            rr = [bw.run(g, C=C, n_tot=100000, seed=10 + s, **kw) for s in range(3)]
            d = np.array([100 * (bw.sym(r[0]) / Tex - 1) for r in rr])
            m, er = d.mean(0), d.std(0, ddof=1) / np.sqrt(3)
            log(f"gamma {g:g} {lab:26s} " + " ".join(f"{a:+6.2f} +-{b:5.2f}" for a, b in zip(m, er))
                + f"  walks {np.mean([r[2] for r in rr]):.1f} n_int {np.mean([r[3] for r in rr]):.0f}")

    T_FIX = float(Tex[0])
    bw.temperature = lambda e, C, n: np.full(np.shape(e), T_FIX) if np.ndim(e) else T_FIX
    log(f"\n# Fixed T = {T_FIX:.1f} K (exact mid-plane T above): dE/E [%] vs exact transport, mean +- error over 3 seeds")
    for source in ("surface", "centre"):
        exm = np.mean([bw.run(None, n_tot=N[source], seed=s, source=source)[1] for s in (1, 2, 3, 4)], 0)
        for g in (2.0, 5.0):
            for lab, kw in (("old trigger", {}), ("walk after an absorption", {"after_abs": True})):
                rr = [bw.run(g, n_tot=N[source], seed=s, source=source, **kw)[1] for s in (11, 12, 13)]
                d = [100 * (r.sum() / exm.sum() - 1) for r in rr]
                log(f"source {source:7s} gamma {g:g} {lab:26s} total {np.mean(d):+6.2f} +- "
                    f"{np.std(d, ddof=1) / np.sqrt(3):4.2f}  cells " + " ".join(f"{x:+.1f}" for x in 100 * (np.mean(rr, 0) / exm - 1)))
    out.close()
