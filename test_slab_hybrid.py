"""Hybrid transport + MRW in a slab of optically thick cells, against exact transport.

Isolates the error of the MRW scheme itself in a homogeneous grey medium (no opacity or
temperature effect), with the MCFOST logic of dust_transfer.f90:
  - the walk is tried before each free flight once the packet has had n_min interactions in
    the current cell (counter reset when the packet enters a cell and after a walk);
  - sphere radius d = distance to the closest cell wall (times 1 - 1e-5), walk if d > gamma;
  - steps are chained while d > gamma; the energy ct of each step goes to the starting cell;
  - after the walk, exact transport resumes from the exit point with the exit direction.

Geometry: plane-parallel slab, n_cell cells of thickness dz [mean free paths], isotropic
conservative scattering (chi = chi_tr = 1), isotropic source in the mid-plane. Tally: path
length per cell (collision estimator in the transport part, ct in the walk), proportional to
the absorbed energy. Only z and the direction cosine w are needed.

Variants:
  z0        0 (Min et al. 2009) or 0.7104 (extrapolation length)
  exit      lambert (2 mu), eddington (mu (1 + 1.5 mu)), exact (tabulated from the exact
            sphere walk at the local d * chi), iso (isotropic, outward)
  chain     True: chained steps as in MCFOST; False: n_min interactions between two steps
  z0_first  z0 only on the first step of a chain

Usage: python3 test_slab_hybrid.py [n_packets]   (writes results/slab_hybrid.txt)
       python3 test_slab_hybrid.py [n_packets] --irradiated   (writes results/slab_hybrid_irradiated.txt)
  --irradiated: slab irradiated on both faces instead of the mid-plane source, chained and unchained
  steps with z0 = 0.7104 and the Eddington exit, mean of seeds 11 and 12: the sign of the chaining error
  follows the direction of the net flux (paper Sect. 5.2).
"""
import os
import sys
import numpy as np
from exact_walk import exact_walk, mrw_path, Z0_HOPF, _P, _y

_args = [a for a in sys.argv[1:] if not a.startswith("--")]
n_pkt = int(_args[0]) if _args else 40000
DZ, NCELL = 20.0, 5          # cell thickness [mfp], number of cells (odd: source at cell centre)
HALF = 0.5 * DZ * NCELL
N_MIN = 3
SAFETY = 1.0e-5

# ---- exit-direction laws ----------------------------------------------------------------
G_TAB = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0])
_mu_q = None


def build_exact_exit_table(n=40000, nq=2001):
    """Quantile function of the exact exit mu, from the centre of spheres of radius G_TAB."""
    global _mu_q
    q = np.linspace(0.0, 1.0, nq)
    _mu_q = np.array([np.quantile(exact_walk(g, n_walk=n, seed=100 + i)[1], q)
                      for i, g in enumerate(G_TAB)])


def sample_mu(law, gam_loc, rng):
    n = gam_loc.size
    xi = rng.random(n)
    if law == "lambert":
        return np.sqrt(xi)
    if law == "iso":
        return xi
    if law in ("eddington", "ball_edd", "fit"):   # CDF (mu^2 + mu^3) / 2 = xi, Newton from above
        mu = np.minimum(np.sqrt(2.0 * xi), 1.0)
        for _ in range(30):
            mu = mu - (mu * mu * (1.0 + mu) - 2.0 * xi) / np.maximum(mu * (2.0 + 3.0 * mu), 1e-30)
        mu = np.clip(mu, 0.0, 1.0)
        if law == "eddington":
            return mu
        # ballistic escape without interaction (probability exp(-gamma), mu = 1); "fit": the
        # rest is mu (1 + 1.5 mu) mixed with 9 mu^8 in proportion
        # f = 1.063 gamma / (gamma^2 - 1.284 gamma + 2.702), fitted to <mu> of the exact walk
        # (gamma 2-20, within 0.0015; <mu^2> within 0.005), as exit_peak_fraction in MRW.f90
        u = rng.random(n)
        if law == "fit":
            f = np.minimum(1.063 * gam_loc / (gam_loc ** 2 - 1.284 * gam_loc + 2.702), 1.0)
            peak = rng.random(n) < f
            mu[peak] = rng.random(peak.sum()) ** (1.0 / 9.0)
        mu[u < np.exp(-gam_loc)] = 1.0
        return mu
    if law == "exact":       # nearest tabulated sphere size
        ig = np.abs(np.log(gam_loc[:, None] / G_TAB[None, :])).argmin(axis=1)
        k = np.minimum((xi * (_mu_q.shape[1] - 1)).astype(int), _mu_q.shape[1] - 1)
        return np.clip(_mu_q[ig, k], 0.0, 1.0)
    raise ValueError(law)


def sample_ct(R, z0, rng):
    y = np.interp(rng.random(R.size), _P, _y)
    return -np.log(y) * 3.0 / np.pi ** 2 * (R + z0) ** 2


# ---- transport ----------------------------------------------------------------------------
def cell_of(z):
    return np.clip(((z + HALF) // DZ).astype(int), 0, NCELL - 1)


def dist_wall(z):
    zc = z + HALF - cell_of(z) * DZ
    return np.minimum(zc, DZ - zc)


def run(gamma=None, z0=0.0, exit="eddington", chain=True, z0_first=False, n=n_pkt, seed=1, source="centre"):
    """gamma None: exact transport. source "centre" (isotropic, mid-plane) or "surface" (incident
    on both faces, intensity isotropic: mu from 2 mu). Returns (path per cell / n, MRW steps / n, collisions / n)."""
    rng = np.random.default_rng(seed)
    if source == "surface":
        side = np.where(rng.random(n) < 0.5, 1.0, -1.0)
        z = side * HALF * (1.0 - 1e-12)
        w = -side * np.sqrt(rng.random(n))
    else:
        z = np.zeros(n)
        w = 2.0 * rng.random(n) - 1.0
    nint = np.zeros(n, dtype=int)
    in_chain = np.zeros(n, dtype=bool)
    dep = np.zeros(NCELL)
    n_mrw = n_col = 0
    alive = np.arange(n)
    while alive.size:
        zi, wi, ni = z[alive], w[alive], nint[alive]
        mrw = np.zeros(alive.size, dtype=bool)
        if gamma is not None:
            d = dist_wall(zi)
            mrw = (ni >= N_MIN) & (d > gamma)
        # ---- MRW step
        if mrw.any():
            im = alive[mrw]
            R = (1.0 - SAFETY) * d[mrw]
            zz = np.where(in_chain[im], 0.0, z0) if z0_first else np.full(im.size, z0)
            ct = sample_ct(R, zz, rng)
            np.add.at(dep, cell_of(z[im]), ct)
            n_mrw += im.size
            wn = 2.0 * rng.random(im.size) - 1.0
            z[im] += R * wn
            mu = sample_mu(exit, R, rng)
            phi = 2.0 * np.pi * rng.random(im.size)
            w[im] = mu * wn + np.sqrt(1.0 - mu * mu) * np.sqrt(1.0 - wn * wn) * np.cos(phi)
            again = chain & (dist_wall(z[im]) > gamma) if gamma is not None else False
            nint[im] = np.where(again, N_MIN, 0)
            in_chain[im] = again
        # ---- transport: one free flight and one interaction
        it = alive[~mrw]
        if it.size:
            in_chain[it] = False
            z_new = z[it] + w[it] * rng.exponential(1.0, it.size)
            esc = np.abs(z_new) >= HALF
            stay = ~esc
            ic = it[stay]
            zn = z_new[stay]
            changed = cell_of(zn) != cell_of(z[ic])
            nint[ic] = np.where(changed, 0, nint[ic]) + 1
            z[ic] = zn
            np.add.at(dep, cell_of(zn), 1.0)
            n_col += ic.size
            w[ic] = 2.0 * rng.random(ic.size) - 1.0
            dead = it[esc]
            if dead.size:
                keep = np.ones(n, dtype=bool)
                keep[dead] = False
                alive = alive[keep[alive]]
    return dep / n, n_mrw / n, n_col / n


def irradiated():
    """Chained vs unchained steps (z0 = 0.7104, Eddington exit) with the mid-plane source and in the slab
    irradiated on both faces: path ratio to exact transport, mean of seeds 11 and 12."""
    os.makedirs("results", exist_ok=True)
    with open("results/slab_hybrid_irradiated.txt", "w") as out:
        def log(s=""):
            print(s, flush=True)
            out.write(s + "\n")
        log(f"# Slab of {NCELL} cells of {DZ:g} mfp, {n_pkt} packets per seed, seeds 11 and 12, n_min = {N_MIN};"
            " z0 = 0.7104, Eddington exit")
        log("# path ratio to exact transport (same seeds) - 1 [%]: total, centre cell, edge cell")
        log(f"{'source':>8} {'gamma':>5} {'chain':>6} {'total':>7} {'centre':>7} {'edge':>7}")
        for src in ("centre", "surface"):
            ref = np.mean([run(None, n=n_pkt, seed=s, source=src)[0] for s in (11, 12)], axis=0)
            for gamma in (2.0, 5.0):
                for chain in (True, False):
                    dep = np.mean([run(gamma, z0=Z0_HOPF, exit="eddington", chain=chain, n=n_pkt, seed=s,
                                       source=src)[0] for s in (11, 12)], axis=0)
                    log(f"{src:>8} {gamma:5g} {str(chain):>6} {100 * (dep.sum() / ref.sum() - 1):+7.2f} "
                        f"{100 * (dep[NCELL // 2] / ref[NCELL // 2] - 1):+7.2f} {100 * (dep[0] / ref[0] - 1):+7.2f}")


if __name__ == "__main__" and "--irradiated" in sys.argv:
    irradiated()
elif __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = open("results/slab_hybrid.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    build_exact_exit_table()
    log(f"# Slab of {NCELL} cells of {DZ:g} mfp, isotropic source at the centre, {n_pkt} packets,"
        f" n_min = {N_MIN}")
    log("# exact exit law: <mu> from the table " + ", ".join(
        f"{g:g}: {_mu_q[i].mean():.3f}" for i, g in enumerate(G_TAB)))
    ref, _, ncol = run(None, n=4 * n_pkt, seed=7)
    ref2, _, _ = run(None, n=n_pkt, seed=8)
    log(f"# exact transport: path per packet {ref.sum():.1f} mfp (cells: "
        + ", ".join(f"{x:.1f}" for x in ref) + ")")
    log(f"# exact transport, independent seed / reference - 1: total {100 * (ref2.sum() / ref.sum() - 1):+.2f} %,"
        " cells: " + ", ".join(f"{100 * (a / b - 1):+.2f}" for a, b in zip(ref2, ref)) + " %")
    log("# columns: path ratio to exact transport - 1 [%] (total, centre cell, edge cell), MRW steps"
        " and collisions per packet; a path error dE/E gives dT/T ~ dE/E / 5.5")
    variants = [
        ("Min 2009: z0 0, Lambert, chain", dict(z0=0.0, exit="lambert")),
        ("z0 0, Eddington, chain", dict(z0=0.0, exit="eddington")),
        ("z0 0.71, Lambert, chain", dict(z0=Z0_HOPF, exit="lambert")),
        ("z0 0.71, Eddington, chain (MCFOST)", dict(z0=Z0_HOPF, exit="eddington")),
        ("z0 0.71, exact exit, chain", dict(z0=Z0_HOPF, exit="exact")),
        ("z0 0.71 1st step, Eddington, chain", dict(z0=Z0_HOPF, exit="eddington", z0_first=True)),
        ("z0 0.71 1st step, exact, chain", dict(z0=Z0_HOPF, exit="exact", z0_first=True)),
        ("z0 0.71, Eddington, no chain", dict(z0=Z0_HOPF, exit="eddington", chain=False)),
        ("z0 0.71, exact exit, no chain", dict(z0=Z0_HOPF, exit="exact", chain=False)),
        ("z0 0, Lambert, no chain", dict(z0=0.0, exit="lambert", chain=False)),
    ]
    for gamma in (2.0, 3.0, 5.0):
        log()
        log(f"gamma = {gamma:g}")
        log(f"{'variant':>38} {'total':>7} {'centre':>7} {'edge':>7} {'n_MRW':>7} {'n_col':>7}")
        for lab, kw in variants:
            dep, nm, nc = run(gamma, **kw, seed=11)
            log(f"{lab:>38} {100 * (dep.sum() / ref.sum() - 1):+7.2f} "
                f"{100 * (dep[NCELL // 2] / ref[NCELL // 2] - 1):+7.2f} {100 * (dep[0] / ref[0] - 1):+7.2f} "
                f"{nm:7.1f} {nc:7.1f}")
    out.close()
