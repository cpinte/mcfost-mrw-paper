"""Non-grey slab at fixed temperature down to 10 K: does z0 = 0.7104 still hold, and would a larger
z0 (the extrapolation length of the non-grey walk, test_z0_nongrey.py) improve the absorbed energy?

Same slab and exact transport as test_slab_nongrey.py (3 cells of 20 Rosseland transport mfp,
isothermal, thermal source kappa_abs dB/dT at the mid-plane), with the MRW of the current MCFOST:
walk only immediately after an absorption (lmrw_after_abs) and at least 3 interactions in the cell,
not chained, exact exit law (MRW_exit_table.f90), energy kappa_ref * ct. Variants: z0 = 0.7104, 1.5
and 2.5. One process per (dust, temperature).
Usage: python3 test_slab_cold.py [n_packets] [n_proc]   (default 20000, 12; writes results/slab_cold.txt)
"""
import os
import re
import sys
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
DUSTS = ("small", "pinte", "mrn")
TEMPS = (1250.0, 100.0, 30.0, 20.0, 10.0)
Z0S = (0.7104, 1.5, 2.5)
GAMMAS = (2.0, 5.0)


def exit_table():
    """mu_exit_table of MRW_exit_table.f90 (n_gam x n_u) and its grid."""
    txt = open(os.path.join(os.environ.get("MCFOST_DIR", os.path.expanduser("~/mcfost")), "src", "MRW_exit_table.f90")).read()
    n_u = int(re.search(r"n_u_exit = (\d+)", txt).group(1))
    n_g = int(re.search(r"n_gam_exit = (\d+)", txt).group(1))
    vals = [float(v) for v in re.findall(r"([0-9.]+)_dp", txt.split("data mu_exit_table", 1)[1])]
    return np.array(vals).reshape(n_g, n_u), 2.0, 100.0


def exit_cosine(T, gmin, gmax, gam, xi):
    """Bilinear interpolation as exit_cosine in MRW.f90 (vectorised)."""
    n_g, n_u = T.shape
    t = np.log(np.clip(gam, gmin, gmax) / gmin) / np.log(gmax / gmin) * (n_g - 1)
    j = np.minimum(t.astype(int), n_g - 2); w = t - j
    u = 2.0 / np.pi * np.arcsin(np.sqrt(np.clip(xi, 0, 1))) * (n_u - 1)
    i = np.minimum(u.astype(int), n_u - 2); a = u - i
    row = lambda k: (1 - a) * T[k, i] + a * T[k, i + 1]
    return np.clip((1 - w) * row(j) + w * row(j + 1), 0.0, 1.0)


def job(args):
    dust, temp, n = args
    if dust != "pinte":
        os.environ["MRW_DUST"] = dust
    os.environ["MRW_T"] = str(temp)
    sys.path.insert(0, HERE)
    import test_slab_nongrey as ng
    tab, gmin, gmax = exit_table()

    def run(gamma=None, z0=0.7104, n=n, seed=1):
        rng = np.random.default_rng(seed)
        z = np.zeros(n); w = 2.0 * rng.random(n) - 1.0
        il = ng.draw_lambda(ng.cdf_reem, n, rng)
        nint = np.zeros(n, dtype=int); last_abs = np.ones(n, dtype=bool)   # thermal emission = absorption
        dep = np.zeros(ng.NCELL); n_mrw = 0
        alive = np.arange(n)
        while alive.size:
            mrw = np.zeros(alive.size, dtype=bool)
            if gamma is not None:
                d = ng.dist_wall(z[alive])
                mrw = (nint[alive] >= 3) & last_abs[alive] & (d > gamma)
            if mrw.any():
                im = alive[mrw]
                R = (1.0 - ng.SAFETY) * d[mrw]
                np.add.at(dep, ng.cell_of(z[im]), ng.KAPPA_REF * ng.sample_ct(R, np.full(im.size, z0), rng))
                n_mrw += im.size
                wn = 2.0 * rng.random(im.size) - 1.0
                z[im] += R * wn
                mu = np.where(rng.random(im.size) < np.exp(-R), 1.0, exit_cosine(tab, gmin, gmax, R, rng.random(im.size)))
                w[im] = ng.new_dir(wn, mu, rng)
                il[im] = ng.draw_lambda(ng.cdf_reem, im.size, rng)
                nint[im] = 0
                last_abs[im] = True
            it = alive[~mrw]
            if it.size:
                z_new = z[it] + w[it] * rng.exponential(1.0, it.size) / ng.CHI[il[it]]
                esc = np.abs(z_new) >= ng.HALF
                ic = it[~esc]; zn = z_new[~esc]
                changed = ng.cell_of(zn) != ng.cell_of(z[ic])
                nint[ic] = np.where(changed, 0, nint[ic]) + 1
                z[ic] = zn
                sc = rng.random(ic.size) < ng.alb[il[ic]]
                isc, iab = ic[sc], ic[~sc]
                last_abs[isc] = False
                if isc.size:
                    w[isc] = ng.new_dir(w[isc], ng.scatter_cos(il[isc], rng), rng)
                if iab.size:
                    np.add.at(dep, ng.cell_of(z[iab]), 1.0)
                    last_abs[iab] = True
                    w[iab] = 2.0 * rng.random(iab.size) - 1.0
                    il[iab] = ng.draw_lambda(ng.cdf_reem, iab.size, rng)
                if esc.any():
                    keep = np.ones(n, dtype=bool); keep[it[esc]] = False
                    alive = alive[keep[alive]]
        return dep / n, n_mrw / n

    ref, _ = run(None, n=4 * n, seed=7)
    ref2, _ = run(None, n=n, seed=8)
    rows = []
    for gamma in GAMMAS:
        for z0 in Z0S:
            dep, nm = run(gamma, z0=z0, seed=11)
            rows.append((gamma, z0, 100 * (dep.sum() / ref.sum() - 1), 100 * (dep[1] / ref[1] - 1), nm))
    assert ng.T_DUST == temp and ng.DUST_TAG == ("" if dust == "pinte" else f"_{dust}"), (dust, temp)
    info = (ng.KAPPA_REF, (ng.wdb * ng.alb).sum(), ref.sum(), 100 * (ref2.sum() / ref.sum() - 1))
    return dust, temp, info, rows


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    tasks = [(d, t, n) for d in DUSTS for t in TEMPS]
    # one task per process: the dust and temperature are fixed when test_slab_nongrey is imported
    with Pool(n_proc, maxtasksperchild=1) as pool:
        res = pool.map(job, tasks, chunksize=1)
    out = open(os.path.join(HERE, "results", "slab_cold.txt"), "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")

    log(f"# Non-grey slab at fixed T, thermal source, {n} packets per MRW variant (exact: {4 * n}); MRW after an")
    log("# absorption, exact exit law, unchained. Absorbed energy relative to exact transport - 1 [%]:")
    log("# total and centre cell; seed noise: second exact run (independent seed) vs reference")
    for dust, temp, (kref, alb, nabs, noise), rows in res:
        log()
        log(f"{dust} T = {temp:g} K: kappa_ref/chi_R {kref:.3f}, <albedo> {alb:.3f}, {nabs:.1f} absorptions per"
            f" packet, seed noise {noise:+.2f}%")
        log(f"  {'gamma':>5} {'z0':>6} {'total':>7} {'centre':>7} {'walks':>6}")
        for gamma, z0, tot, cen, nm in rows:
            log(f"  {gamma:5g} {z0:6.2f} {tot:+7.2f} {cen:+7.2f} {nm:6.1f}")
