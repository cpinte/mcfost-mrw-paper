"""Bjorkman & Wood temperature calculation in an irradiated slab with real dust: exact
transport vs MRW, with the live cell temperatures of a one-pass run.

Unlike test_slab_nongrey.py (fixed temperature), the cell temperatures rise during the run as
in MCFOST: after each absorption (or walk) the temperature of the cell is recomputed from the
energy absorbed so far, normalised to the full run (Temp_LTE), and the packet is re-emitted
with kappa_abs dB/dT at that temperature. The walk opacities (Rosseland transport extinction and
kappa_ref, dB/dT weighted) are evaluated at the live temperature (MCFOST default) or at a fixed
temperature profile (the final exact one, as the MRW_TREF test of Sect. 4.7).

Geometry: plane-parallel slab of NCELL cells of DZ (in Rosseland transport mfp at 1250 K),
symmetric about the mid-plane, the central cell spanning the mid-plane (as row 1 of a 2D
cylindrical MCFOST grid). Irradiated on both faces by a 4000 K Planck spectrum (incident
intensity isotropic, mu distribution 2 mu). Packets are processed in N_BATCH = 20 successive
batches (a batch is run to completion before the next is launched, 5 % of the packets in flight
at a time), so that the temperatures rise during the run as in a sequential Monte Carlo
calculation.

Energy estimator: number of absorptions per cell (expected kappa_ref * ct for a walk); the
temperature solves Q(T) - Q(T_min) = C * n_abs / N_total with Q(T) = sum kappa_abs B(T) dlambda;
C is fixed so that the final mid-plane temperature is about 1250 K.

Usage: python3 test_slab_bw.py [n_total] [n_seeds]   (writes results/slab_bw.txt)
"""
import os
import sys
import numpy as np
from exact_walk import Z0_HOPF
import test_slab_nongrey as ng
import test_sphere_nongrey as sph

DZ, NCELL = 20.0, 5
HALF = 0.5 * DZ * NCELL
SAFETY = 1.0e-5
N_MIN = 3
T_MIN = float(os.environ.get("MRW_TMIN", 10.0))   # MRW_TMIN: lower end of the temperature grid
T_GRID = np.exp(np.linspace(np.log(T_MIN), np.log(3000.0), 600))
N_BATCH = 20

lam, dlam, kabs, ktr, CHI, alb = ng.lam, ng.dlam, ng.kabs, ng.ktr, ng.CHI, ng.alb
CHI_R0 = ng.CHI_R
# tables on the temperature grid (lengths in Rosseland transport mfp at 1250 K)
_db = np.array([ng.dplanck_dT(T) * dlam for T in T_GRID])          # (nT, nl)
_B = np.array([ng.planck(T) * dlam for T in T_GRID])
CHI_R_T = np.array([1.0 / ((w / w.sum()) / ktr).sum() for w in _db]) / CHI_R0
KREF_T = np.array([((w / w.sum()) * kabs).sum() for w in _db]) / CHI_R0
Q_T = (_B * kabs).sum(1) / CHI_R0
CDF_T = np.cumsum(_db * kabs, axis=1)
CDF_T /= CDF_T[:, -1:]
CDF_DB_T = np.cumsum(_db, axis=1)          # dB/dT alone (exit spectrum of Robitaille 2010)
CDF_DB_T /= CDF_DB_T[:, -1:]


def cell_of(z):
    return np.clip(((z + HALF) // DZ).astype(int), 0, NCELL - 1)


def dist_wall(z):
    zc = z + HALF - cell_of(z) * DZ
    return np.minimum(zc, DZ - zc)


def temperature(e, C, n_tot):
    """Cell temperature for absorbed energy e (absorptions so far), normalised to n_tot."""
    q = Q_T[0] + C * e / n_tot
    return np.interp(np.log(q), np.log(Q_T), T_GRID)


def it_of(T):
    return np.clip(np.searchsorted(T_GRID, T), 0, T_GRID.size - 1)


def draw_reem(T, rng):
    c = CDF_T[it_of(T)]
    return np.minimum((c < rng.random(T.size)[:, None]).sum(1), lam.size - 1)


def run(gamma=None, C=1.0, n_tot=100000, seed=1, T_fixed=None, z0=Z0_HOPF, n_min=N_MIN, n_abs_min=0,
        source="surface", kernel=None, fix=(), after_abs=False):
    """gamma None: exact transport. T_fixed: temperature per cell for the walk opacities
    (None: live temperature). n_min interactions and n_abs_min absorptions in the cell before a
    walk (3 and 0 in MCFOST). source "surface" (irradiation) or "centre" (thermal packets emitted
    at the mid-plane, as test_slab_nongrey.py). Non-grey kernel corrections (nongrey_kernel.Kernel):
    fix contains "A" (absorbed energy times A(T, gamma)), "exit" (exit wavelength from the exact
    exit spectrum), "exit_dbdt" (from dB/dT, Robitaille 2010), "exit_ross" (from dB/dT / chi_tr) or "joint" (exit wavelength and direction
    drawn together from the exact walks) or "clone" (identity check: exact transport inside the
    sphere from the actual packet state; with "clone_dir" and / or "clone_lam" the start direction is
    isotropic and / or the start wavelength redrawn from kappa_abs dB/dT, as assumed by the kernel).
    after_abs: a walk starts only immediately after an absorption (isotropic direction, re-emission
    wavelength), in addition to the n_min and n_abs_min conditions. Returns (final T per cell, absorptions per cell, walks, interactions)."""
    rng = np.random.default_rng(seed)
    e = np.zeros(NCELL)
    n_mrw = n_int = 0
    nb = n_tot // N_BATCH
    for _ in range(N_BATCH):
        if source == "surface":
            side = np.where(rng.random(nb) < 0.5, 1.0, -1.0)
            z = side * HALF * (1.0 - 1e-12)
            w = -side * np.sqrt(rng.random(nb))
            il = ng.draw_lambda(ng.cdf_star, nb, rng)
        else:
            z = np.zeros(nb)
            w = 2.0 * rng.random(nb) - 1.0
            il = draw_reem(temperature(np.zeros(nb), C, n_tot), rng)
        nint = np.zeros(nb, dtype=int)
        nabs = np.zeros(nb, dtype=int)
        last_abs = np.zeros(nb, dtype=bool)
        alive = np.arange(nb)
        while alive.size:
            mrw = np.zeros(alive.size, dtype=bool)
            if gamma is not None:
                c_a = cell_of(z[alive])
                T_w = T_fixed[c_a] if T_fixed is not None else temperature(e[c_a], C, n_tot)
                chi_r = np.interp(T_w, T_GRID, CHI_R_T)
                d = dist_wall(z[alive])
                mrw = (nint[alive] >= n_min) & (nabs[alive] >= n_abs_min) & (d * chi_r > gamma)
                if after_abs:
                    mrw &= last_abs[alive]
            if mrw.any():
                im = alive[mrw]
                cm = c_a[mrw]
                chi_m = chi_r[mrw]
                kref = np.interp(T_w[mrw], T_GRID, KREF_T)
                R = (1.0 - SAFETY) * d[mrw]
                if "clone" in fix:
                    # identity check: exact transport inside the sphere from the actual packet state
                    # (slab symmetry: direction (sqrt(1 - w^2), 0, w))
                    d0 = np.stack([np.sqrt(np.maximum(0.0, 1.0 - w[im] ** 2)), np.zeros(im.size), w[im]], axis=1)
                    il0 = il[im]
                    if "clone_dir" in fix:   # isotropic start direction
                        d0 = rng.standard_normal((im.size, 3))
                        d0 /= np.linalg.norm(d0, axis=1)[:, None]
                    if "clone_lam" in fix:   # start wavelength redrawn from kappa_abs dB/dT
                        il0 = draw_reem(T_w[mrw], rng)
                    na, il_x, p_x, d_x = sph.exact_sphere_from(R * chi_m, float(T_w[mrw][0]), il0, d0, rng)
                    np.add.at(e, cm, na)
                    n_mrw += im.size
                    z[im] += R * p_x[:, 2]
                    w[im] = d_x[:, 2]
                    il[im] = il_x
                    nint[im] = 0
                    nabs[im] = 0
                    last_abs[im] = False
                    mrw = np.zeros(alive.size, dtype=bool)
                    im = im[:0]
            if mrw.any():
                im = alive[mrw]
                cm = c_a[mrw]
                chi_m = chi_r[mrw]
                kref = np.interp(T_w[mrw], T_GRID, KREF_T)
                R = (1.0 - SAFETY) * d[mrw]
                ct = ng.sample_ct(R * chi_m, np.full(im.size, z0), rng) / chi_m   # length
                if "A" in fix:
                    ct = ct * kernel.factor(T_w[mrw], R * chi_m)
                np.add.at(e, cm, kref * ct)
                n_mrw += im.size
                wn = 2.0 * rng.random(im.size) - 1.0
                z[im] += R * wn
                T_new = temperature(e[cm], C, n_tot)
                if "joint" in fix:
                    il_x, mu_x = kernel.draw_joint(T_new, R * chi_m, rng)
                else:
                    mu_x = ng.exit_mu(R * chi_m, rng)
                w[im] = ng.new_dir(wn, mu_x, rng)
                if "joint" in fix:
                    il[im] = il_x
                elif "exit" in fix:
                    il[im] = kernel.draw_exit(T_new, R * chi_m, rng)
                elif "exit_dbdt" in fix:
                    c = CDF_DB_T[it_of(np.atleast_1d(T_new))]
                    il[im] = np.minimum((c < rng.random(im.size)[:, None]).sum(1), lam.size - 1)
                elif "exit_ross" in fix:
                    il[im] = kernel.draw_exit(T_new, R * chi_m, rng, analytic=True)
                else:
                    il[im] = draw_reem(T_new, rng)
                nint[im] = 0
                nabs[im] = 0
                last_abs[im] = False
            it = alive[~mrw]
            if it.size:
                z_new = z[it] + w[it] * rng.exponential(1.0, it.size) / CHI[il[it]]
                esc = np.abs(z_new) >= HALF
                ic = it[~esc]
                zn = z_new[~esc]
                changed = cell_of(zn) != cell_of(z[ic])
                nint[ic] = np.where(changed, 0, nint[ic]) + 1
                nabs[ic] = np.where(changed, 0, nabs[ic])
                z[ic] = zn
                n_int += ic.size
                sc = rng.random(ic.size) < alb[il[ic]]
                isc, iab = ic[sc], ic[~sc]
                last_abs[isc] = False
                last_abs[iab] = True
                if isc.size:
                    w[isc] = ng.new_dir(w[isc], ng.scatter_cos(il[isc], rng), rng)
                if iab.size:
                    ca = cell_of(z[iab])
                    np.add.at(e, ca, 1.0)
                    nabs[iab] += 1
                    w[iab] = 2.0 * rng.random(iab.size) - 1.0
                    il[iab] = draw_reem(temperature(e[ca], C, n_tot), rng)
                if esc.any():
                    keep = np.ones(nb, dtype=bool)
                    keep[it[esc]] = False
                    alive = alive[keep[alive]]
    return temperature(e, C, n_tot), e / n_tot, n_mrw / n_tot, n_int / n_tot


def sym(T):
    """Average of the cells symmetric about the mid-plane: centre, middle, surface."""
    return np.array([T[NCELL // 2], 0.5 * (T[1] + T[3]), 0.5 * (T[0] + T[4])])


if __name__ == "__main__":
    n_tot = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    n_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    os.makedirs("results", exist_ok=True)
    out = open("results/slab_bw.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    # normalisation: final mid-plane temperature about 1250 K (pilot exact runs)
    C = 1.0
    for _ in range(3):
        T, e, _, _ = run(None, C=C, n_tot=20000, seed=99)
        C *= (np.interp(1250.0, T_GRID, Q_T) - Q_T[0]) / (np.interp(T[NCELL // 2], T_GRID, Q_T) - Q_T[0])
    log(f"# Bjorkman & Wood slab: {NCELL} cells of {DZ:g} Rosseland transport mfp (1250 K), irradiated by"
        f" 4000 K on both faces, {n_tot} packets in {N_BATCH} batches, {n_seed} seeds, C = {C:.4e}")
    log("# T: centre (mid-plane) cell, middle cells, surface cells; differences to the mean exact T [%],"
        " mean +- error over the seeds; dE/E (absorbed energy) of the centre cell")
    ex = [run(None, C=C, n_tot=n_tot, seed=s) for s in range(1, n_seed + 1)]
    Tex = np.mean([sym(r[0]) for r in ex], axis=0)
    log(f"exact transport: T = {Tex[0]:.1f}, {Tex[1]:.1f}, {Tex[2]:.1f} K, {ex[0][3]:.0f} interactions per packet")
    dTs = np.array([100 * (sym(r[0]) / Tex - 1) for r in ex])
    log("  exact, seed to mean: " + ", ".join(f"{x:+.2f}" for x in dTs[:, 0]) + " % (centre)")
    T_final = np.mean([r[0] for r in ex], axis=0)
    Eex = np.mean([r[1][NCELL // 2] for r in ex])
    log(f"{'variant':>34} {'centre':>14} {'middle':>14} {'surface':>14} {'dE/E centre':>12} {'walks':>7} {'n_int':>7}")
    for gamma in (2.0, 5.0):
        for lab, kw in ((f"gamma {gamma:g}, live T", {}), (f"gamma {gamma:g}, final T", {"T_fixed": T_final})):
            rr = [run(gamma, C=C, n_tot=n_tot, seed=10 + s, **kw) for s in range(n_seed)]
            d = np.array([100 * (sym(r[0]) / Tex - 1) for r in rr])
            m, er = d.mean(0), d.std(0, ddof=1) / np.sqrt(n_seed)
            dE = 100 * (np.mean([r[1][NCELL // 2] for r in rr]) / Eex - 1)
            log(f"{lab:>34} " + " ".join(f"{a:+6.2f} +-{b:5.2f}" for a, b in zip(m, er))
                + f" {dE:+11.2f}% {np.mean([r[2] for r in rr]):7.1f} {np.mean([r[3] for r in rr]):7.0f}")
    out.close()
