"""MRW with a frequency cutoff (mrw_cutoff.py) against exact transport, in the two slabs where the
MRW without cutoff fails for cold dust with beta ~ 2:

  fixed  : isothermal slab, thermal source at the mid-plane (as test_slab_cold.py), absorbed energy
  live   : Bjorkman & Wood slab with live temperatures, irradiated by 4000 K (as test_slab_bw_cold.py),
           final mid-plane T = T_target, cell temperatures

MRW as the current MCFOST (walk only after an absorption, >= 3 interactions in the cell, exact exit
law, z0 = 0.7104, unchained). Variants: no cutoff (current), cutoff with gamma_cut = 1, 2, 5
(lambda thick if chi_tr(lambda) R >= gamma_cut). One process per (mode, dust, T).
Usage: python3 test_slab_cutoff.py [mode] [n] [n_seeds] [n_proc]
       (mode fixed: n packets per variant, default 20000; live: n_total, default 200000, 4 seeds)
       MRW_TEMPS (fixed: default 1250,100,30,20,10; live: 100,30,20,10), MRW_GCUTS, MRW_DUSTS, MRW_TAG
       writes results/slab_cutoff_<mode>.txt
"""
import os
import sys
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
DUSTS = ("small", "pinte", "mrn")
GAMMAS = (2.0, 5.0)
GCUTS = tuple(None if g == "none" else float(g) for g in os.environ.get("MRW_GCUTS", "none,1,2,5").split(","))
DUSTS = tuple(os.environ.get("MRW_DUSTS", ",".join(DUSTS)).split(","))
Z0 = 0.7104


def setup(dust, temp, tmin=None):
    if dust != "pinte":
        os.environ["MRW_DUST"] = dust
    os.environ["MRW_T"] = str(temp)
    if tmin is not None:
        os.environ["MRW_TMIN"] = str(tmin)
    sys.path.insert(0, HERE)
    import test_slab_nongrey as ng
    assert ng.T_DUST == temp and ng.DUST_TAG == ("" if dust == "pinte" else f"_{dust}"), (dust, temp)
    return ng


def exit_law():
    from test_slab_cold import exit_table, exit_cosine
    tab, gmin, gmax = exit_table()

    def exit_mu(gam, rng, law=None):
        mu = exit_cosine(tab, gmin, gmax, gam, rng.random(gam.size))
        return np.where(rng.random(gam.size) < np.exp(-gam), 1.0, mu)
    return exit_mu


def iso_dz(r, rng):
    """z displacement of a point at distance r in an isotropic direction."""
    return r * (2.0 * rng.random(r.size) - 1.0)


# ------------------------------------------------------------------------------------------------
def job_fixed(args):
    dust, temp, n = args
    ng = setup(dust, temp)
    import mrw_cutoff as mc
    exit_mu = exit_law()
    kabs_n, ktr_n = ng.kabs / ng.CHI_R, ng.ktr / ng.CHI_R
    wdb = ng.wdb

    def run(gamma=None, gcut=None, n=n, seed=1):
        rng = np.random.default_rng(seed)
        z = np.zeros(n); w = 2.0 * rng.random(n) - 1.0
        il = ng.draw_lambda(ng.cdf_reem, n, rng)
        nint = np.zeros(n, dtype=int); last_abs = np.ones(n, dtype=bool)
        dep = np.zeros(ng.NCELL); n_mrw = n_leak = n_int = 0
        alive = np.arange(n)
        while alive.size:
            mrw = np.zeros(alive.size, dtype=bool)
            if gamma is not None:
                d = ng.dist_wall(z[alive])
                cand = (nint[alive] >= 3) & last_abs[alive] & (d > gamma)
                if gcut is not None:
                    cand &= ktr_n[il[alive]] * d >= gcut     # current wavelength in the thick band
                mrw = cand
            if mrw.any():
                im = alive[mrw]
                R = (1.0 - ng.SAFETY) * d[mrw]
                cell = ng.cell_of(z[im])
                if gcut is None:
                    t = ng.sample_ct(R, np.full(im.size, Z0), rng)
                    np.add.at(dep, cell, ng.KAPPA_REF * t)
                    leak = np.zeros(im.size, dtype=bool)
                else:
                    W = np.broadcast_to(wdb, (im.size, wdb.size))
                    M, chi, kref, p_thin = mc.bands(W, R, kabs_n, ktr_n, gcut)
                    ok = R * chi > gamma
                    t, leak, r = mc.walk(R, np.where(ok, chi, 1.0), kref, p_thin, Z0, ng.sample_ct, rng)
                    # walks not triggered (thick band not opaque enough): explicit step below
                    t, leak, r, M = t[ok], leak[ok], r[ok], M[ok]
                    mrw[np.flatnonzero(mrw)[~ok]] = False
                    im, R, cell = im[ok], R[ok], cell[ok]
                    np.add.at(dep, cell, kref[ok] * t)
                n_mrw += im.size
                n_leak += leak.sum()
                esc = ~leak
                ie = im[esc]
                wn = 2.0 * rng.random(ie.size) - 1.0
                z[ie] += R[esc] * wn
                w[ie] = ng.new_dir(wn, exit_mu(R[esc] if gcut is None else R[esc] * chi[ok][esc], rng), rng)
                if gcut is None:
                    il[ie] = ng.draw_lambda(ng.cdf_reem, ie.size, rng)
                else:
                    il[ie] = mc.draw_band(np.broadcast_to(wdb, (ie.size, wdb.size)), kabs_n, M[esc], rng)
                    il_ = im[leak]
                    z[il_] += iso_dz(r[leak], rng)
                    w[il_] = 2.0 * rng.random(il_.size) - 1.0
                    il[il_] = mc.draw_band(np.broadcast_to(wdb, (il_.size, wdb.size)), kabs_n, ~M[leak], rng)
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
                n_int += ic.size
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
        return dep / n, n_mrw / n, n_leak / max(n_mrw, 1), n_int / n

    ref, _, _, ni_ex = run(None, n=4 * n, seed=7)
    ref2, _, _, _ = run(None, n=n, seed=8)
    rows = []
    for gamma in GAMMAS:
        for gcut in GCUTS:
            dep, nm, fl, ni = run(gamma, gcut, seed=11)
            rows.append((gamma, gcut, 100 * (dep.sum() / ref.sum() - 1), 100 * (dep[1] / ref[1] - 1), nm, fl, ni))
    return dust, temp, 100 * (ref2.sum() / ref.sum() - 1), ni_ex, rows


# ------------------------------------------------------------------------------------------------
def job_live(args):
    dust, temp, n_tot, n_seed = args
    ng = setup(dust, temp, tmin=3.0)
    import test_slab_bw as bw
    import mrw_cutoff as mc
    exit_mu = exit_law()
    kabs_n, ktr_n = ng.kabs / bw.CHI_R0, ng.ktr / bw.CHI_R0

    def run(gamma=None, gcut=None, C=1.0, seed=1):
        """test_slab_bw.run (after_abs, live T) with the cutoff walk."""
        rng = np.random.default_rng(seed)
        e = np.zeros(bw.NCELL)
        n_mrw = n_leak = 0
        nb = n_tot // bw.N_BATCH
        for _ in range(bw.N_BATCH):
            side = np.where(rng.random(nb) < 0.5, 1.0, -1.0)
            z = side * bw.HALF * (1.0 - 1e-12)
            w = -side * np.sqrt(rng.random(nb))
            il = ng.draw_lambda(ng.cdf_star, nb, rng)
            nint = np.zeros(nb, dtype=int)
            last_abs = np.zeros(nb, dtype=bool)
            alive = np.arange(nb)
            while alive.size:
                mrw = np.zeros(alive.size, dtype=bool)
                if gamma is not None:
                    c_a = bw.cell_of(z[alive])
                    T_w = bw.temperature(e[c_a], C, n_tot)
                    d = bw.dist_wall(z[alive])
                    mrw = (nint[alive] >= bw.N_MIN) & last_abs[alive]
                    if gcut is None:
                        chi_r = np.interp(T_w, bw.T_GRID, bw.CHI_R_T)
                        mrw &= d * chi_r > gamma
                    else:
                        mrw &= ktr_n[il[alive]] * d >= gcut
                if mrw.any():
                    idx = np.flatnonzero(mrw)
                    R = (1.0 - bw.SAFETY) * d[idx]
                    Tm = T_w[idx]
                    if gcut is None:
                        chi = chi_r[idx]
                        kref = np.interp(Tm, bw.T_GRID, bw.KREF_T)
                        t = ng.sample_ct(R * chi, np.full(R.size, Z0), rng) / chi
                        leak = np.zeros(R.size, dtype=bool)
                    else:
                        W = bw._db[bw.it_of(Tm)]
                        M, chi, kref, p_thin = mc.bands(W, R, kabs_n, ktr_n, gcut)
                        ok = R * chi > gamma
                        mrw[idx[~ok]] = False
                        idx, R, M, chi, kref, p_thin = idx[ok], R[ok], M[ok], chi[ok], kref[ok], p_thin[ok]
                        t, leak, r = mc.walk(R, chi, kref, p_thin, Z0, ng.sample_ct, rng)
                    im = alive[idx]
                    cm = c_a[idx]
                    np.add.at(e, cm, kref * t)
                    n_mrw += im.size
                    n_leak += leak.sum()
                    T_new = bw.temperature(e[cm], C, n_tot)
                    esc = ~leak
                    ie = im[esc]
                    wn = 2.0 * rng.random(ie.size) - 1.0
                    z[ie] += R[esc] * wn
                    w[ie] = ng.new_dir(wn, exit_mu(R[esc] * chi[esc], rng), rng)
                    if gcut is None:
                        il[ie] = bw.draw_reem(T_new[esc], rng)
                    else:
                        Wn = bw._db[bw.it_of(T_new)]
                        il[ie] = mc.draw_band(Wn[esc], kabs_n, M[esc], rng)
                        ik = im[leak]
                        z[ik] += iso_dz(r[leak], rng)
                        w[ik] = 2.0 * rng.random(ik.size) - 1.0
                        il[ik] = mc.draw_band(Wn[leak], kabs_n, ~M[leak], rng)
                    nint[im] = 0
                    last_abs[im] = True
                it = alive[~mrw]
                if it.size:
                    z_new = z[it] + w[it] * rng.exponential(1.0, it.size) / ng.CHI[il[it]]
                    esc = np.abs(z_new) >= bw.HALF
                    ic = it[~esc]
                    zn = z_new[~esc]
                    changed = bw.cell_of(zn) != bw.cell_of(z[ic])
                    nint[ic] = np.where(changed, 0, nint[ic]) + 1
                    z[ic] = zn
                    sc = rng.random(ic.size) < ng.alb[il[ic]]
                    isc, iab = ic[sc], ic[~sc]
                    last_abs[isc] = False
                    last_abs[iab] = True
                    if isc.size:
                        w[isc] = ng.new_dir(w[isc], ng.scatter_cos(il[isc], rng), rng)
                    if iab.size:
                        ca = bw.cell_of(z[iab])
                        np.add.at(e, ca, 1.0)
                        w[iab] = 2.0 * rng.random(iab.size) - 1.0
                        il[iab] = bw.draw_reem(bw.temperature(e[ca], C, n_tot), rng)
                    if esc.any():
                        keep = np.ones(nb, dtype=bool)
                        keep[it[esc]] = False
                        alive = alive[keep[alive]]
        return bw.temperature(e, C, n_tot), e / n_tot, n_mrw / n_tot, n_leak / max(n_mrw, 1)

    dQ = np.interp(temp, bw.T_GRID, bw.Q_T) - bw.Q_T[0]
    C = dQ / 10.0
    for k in range(4):
        _, e, _, _ = bw.run(None, C=C, n_tot=20000, seed=99 + k)
        C = np.sqrt(C * dQ / e[bw.NCELL // 2])
    ex = [run(None, C=C, seed=s) for s in range(1, n_seed + 1)]
    Tex = np.mean([bw.sym(r[0]) for r in ex], axis=0)
    noise = np.array([100 * (bw.sym(r[0]) / Tex - 1) for r in ex]).std(0, ddof=1) / np.sqrt(n_seed)
    rows = []
    for gamma in GAMMAS:
        for gcut in GCUTS:
            rr = [run(gamma, gcut, C=C, seed=10 + s) for s in range(n_seed)]
            d = np.array([100 * (bw.sym(r[0]) / Tex - 1) for r in rr])
            rows.append((gamma, gcut, d.mean(0), d.std(0, ddof=1) / np.sqrt(n_seed),
                         np.mean([r[2] for r in rr]), np.mean([r[3] for r in rr])))
    return dust, temp, Tex, noise, rows


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fixed"
    n_proc = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    lab = lambda g: "none" if g is None else f"{g:g}"
    out = open(os.path.join(HERE, "results", f"slab_cutoff_{mode}{os.environ.get('MRW_TAG', '')}.txt"), "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")

    if mode == "fixed":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
        temps = tuple(float(t) for t in os.environ.get("MRW_TEMPS", "1250,100,30,20,10").split(","))
        tasks = [(d, t, n) for d in DUSTS for t in temps]
        with Pool(n_proc, maxtasksperchild=1) as pool:
            res = pool.map(job_fixed, tasks, chunksize=1)
        log(f"# Fixed-T slab, thermal source, {n} packets per variant (exact {4 * n}); MRW after absorption,"
            " exact exit law, z0 = 0.7104. Absorbed energy vs exact - 1 [%]: total, centre cell;"
            " walks per packet; leak fraction of the walks")
        for dust, temp, noise, ni_ex, rows in res:
            log()
            log(f"{dust} T = {temp:g} K (seed noise {noise:+.2f}%, exact: {ni_ex:.0f} interactions per packet)")
            log(f"  {'gamma':>5} {'g_cut':>5} {'total':>7} {'centre':>7} {'walks':>6} {'leak':>6} {'n_int':>6}")
            for gamma, gcut, tot, cen, nm, fl, ni in rows:
                log(f"  {gamma:5g} {lab(gcut):>5} {tot:+7.2f} {cen:+7.2f} {nm:6.2f} {fl:6.3f} {ni:6.0f}")
    else:
        n_tot = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
        n_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        temps = tuple(float(t) for t in os.environ.get("MRW_TEMPS", "100,30,20,10").split(","))
        tasks = [(d, t, n_tot, n_seed) for d in DUSTS for t in temps]
        with Pool(n_proc, maxtasksperchild=1) as pool:
            res = pool.map(job_live, tasks, chunksize=1)
        log(f"# Bjorkman & Wood slab, live T, {n_tot} packets, {n_seed} seeds; T vs exact - 1 [%]"
            " (centre, middle, surface cells); walks per packet; leak fraction")
        for dust, temp, Tex, noise, rows in res:
            log()
            log(f"{dust} T_target = {temp:g} K: exact T = {Tex[0]:.1f}, {Tex[1]:.1f}, {Tex[2]:.1f} K,"
                f" seed error (centre) {noise[0]:.2f}%")
            for gamma, gcut, m, er, nm, fl in rows:
                log(f"  gamma {gamma:g} g_cut {lab(gcut):>4}: " + " ".join(f"{a:+6.2f} +-{b:5.2f}" for a, b in zip(m, er))
                    + f"   walks {nm:.2f} leak {fl:.3f}")
