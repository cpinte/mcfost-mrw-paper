"""Effect of the exit-direction law alone with anisotropic scattering: hybrid transport + MRW in a slab,
final scheme (walk only immediately after an absorption, one step, z0 = 0.7104), with the exit direction
drawn from Eq. 4 of the paper (fitted to isotropic scattering) or from the exact walks of the same
(g, albedo) (quantiles tabulated vs gamma). Both variants share every other approximation, so their
difference is the error of Eq. 4. The exact transport reference is also run when cheap enough.

Geometry as test_slab_hybrid.py, in transport mean free paths: 5 cells of 20 transport m.f.p.,
isotropic source in the mid-plane. Henyey-Greenstein scattering (g), albedo omega, absorption followed by
isotropic re-emission (conservative overall). Tally: collisions + walk path per cell, in extinction m.f.p.
(proportional to the absorbed energy).

Usage: python3 test_exit_slab.py [n_packets] [--exact] [--case k]
  --case k: only case k (0-7, (g, albedo, gamma) in CASES order), written to results/exit_slab_case<k>.txt;
  otherwise all cases to results/exit_slab.txt. On a cluster: mcfost/slurm/exit_slab.sbatch (array 0-7).
"""
import os
import sys
import numpy as np
from exact_walk import exact_walk, Z0_HOPF, _P, _y, _hg_cos

args = [a for a in sys.argv[1:] if not a.startswith("--")]
n_pkt = int(args[0]) if args else 40000
with_exact = "--exact" in sys.argv
case = int(sys.argv[sys.argv.index("--case") + 1]) if "--case" in sys.argv else None
if case is not None:
    args = [a for a in args if a != str(case)]
    n_pkt = int(args[0]) if args else 40000
CASES = [(g, a, G) for g, a in ((0.0, 0.79), (0.58, 0.79), (0.95, 0.79), (0.95, 0.95)) for G in (2.0, 5.0)]
DZ_TR, NCELL = 20.0, 5
G_TAB = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0])


def exit_table(g, albedo, n=40000, nq=2001):
    q = np.linspace(0.0, 1.0, nq)
    return np.array([np.quantile(exact_walk(G, g=g, albedo=albedo, n_walk=n, seed=300 + i)[1], q)
                     for i, G in enumerate(G_TAB)])


def sample_mu(law, gam, rng, table=None):
    n = gam.size
    xi = rng.random(n)
    if law == "exact":
        ig = np.abs(np.log(gam[:, None] / G_TAB[None, :])).argmin(axis=1)
        k = np.minimum((xi * (table.shape[1] - 1)).astype(int), table.shape[1] - 1)
        return np.clip(table[ig, k], 0.0, 1.0)
    # Eq. 4: ballistic exp(-gamma), 9 mu^8 with fraction f, otherwise mu (1 + 1.5 mu)
    mu = np.minimum(np.sqrt(2.0 * xi), 1.0)
    for _ in range(30):
        mu = mu - (mu * mu * (1.0 + mu) - 2.0 * xi) / np.maximum(mu * (2.0 + 3.0 * mu), 1e-30)
    mu = np.clip(mu, 0.0, 1.0)
    f = np.minimum(1.063 * gam / (gam ** 2 - 1.284 * gam + 2.702), 1.0)
    peak = rng.random(n) < f
    mu[peak] = rng.random(peak.sum()) ** (1.0 / 9.0)
    mu[rng.random(n) < np.exp(-gam)] = 1.0
    return mu


def run(g, albedo, gamma=None, law="eq4", table=None, n=n_pkt, seed=1):
    """gamma None: exact transport. Lengths in extinction m.f.p.; chi_tr = 1 - albedo g."""
    rng = np.random.default_rng(seed)
    chi_tr = 1.0 - albedo * g
    dz = DZ_TR / chi_tr
    half = 0.5 * dz * NCELL

    def cell_of(z):
        return np.clip(((z + half) // dz).astype(int), 0, NCELL - 1)

    def dist_wall(z):
        zc = z + half - cell_of(z) * dz
        return np.minimum(zc, dz - zc)

    z = np.zeros(n)
    w = 2.0 * rng.random(n) - 1.0
    just_abs = np.ones(n, dtype=bool)   # emission = re-emission after an absorption
    dep = np.zeros(NCELL)
    alive = np.arange(n)
    n_walk = 0
    while alive.size:
        mrw = np.zeros(alive.size, dtype=bool)
        if gamma is not None:
            d = dist_wall(z[alive])
            mrw = just_abs[alive] & (d * chi_tr > gamma)
        if mrw.any():
            im = alive[mrw]
            R = (1.0 - 1e-5) * d[mrw]
            y = np.interp(rng.random(im.size), _P, _y)
            ct = -np.log(y) * 3.0 / np.pi ** 2 * chi_tr * (R + Z0_HOPF / chi_tr) ** 2
            np.add.at(dep, cell_of(z[im]), ct)
            n_walk += im.size
            wn = 2.0 * rng.random(im.size) - 1.0
            z[im] += R * wn
            mu = sample_mu(law, R * chi_tr, rng, table)
            phi = 2.0 * np.pi * rng.random(im.size)
            w[im] = mu * wn + np.sqrt(1.0 - mu * mu) * np.sqrt(1.0 - wn * wn) * np.cos(phi)
            just_abs[im] = False
        it = alive[~mrw]
        if it.size:
            zn = z[it] + w[it] * rng.exponential(1.0, it.size)
            esc = np.abs(zn) >= half
            ic, zc = it[~esc], zn[~esc]
            z[ic] = zc
            np.add.at(dep, cell_of(zc), 1.0)
            absorb = rng.random(ic.size) >= albedo
            ia, isc = ic[absorb], ic[~absorb]
            w[ia] = 2.0 * rng.random(ia.size) - 1.0
            just_abs[ia] = True
            just_abs[isc] = False
            if isc.size:   # Henyey-Greenstein deflection of the direction cosine
                ct_ = _hg_cos(g, isc.size, rng)
                st = np.sqrt(np.maximum(1.0 - ct_ * ct_, 0.0))
                ws = w[isc]
                w[isc] = np.clip(ws * ct_ + np.sqrt(np.maximum(1.0 - ws * ws, 0.0)) * st
                                 * np.cos(2.0 * np.pi * rng.random(isc.size)), -1.0, 1.0)
            if esc.any():
                keep = np.ones(n, dtype=bool)
                keep[it[esc]] = False
                alive = alive[keep[alive]]
    return dep / n, n_walk / n


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = open("results/exit_slab.txt" if case is None else f"results/exit_slab_case{case}.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    if case in (None, 0):
        log(f"# Exit law alone, final scheme, slab of {NCELL} cells of {DZ_TR:g} transport m.f.p., {n_pkt} packets x 3 seeds")
        log("# dE/E [%]: Eq. 4 relative to the exact exit law (same scheme otherwise); total, then per cell (centre first)")
    tables, refs = {}, {}
    for k, (g, albedo, gamma) in enumerate(CASES):
        if case is not None and k != case:
            continue
        if (g, albedo) not in tables:
            tables[g, albedo] = exit_table(g, albedo)
            if with_exact:
                refs[g, albedo] = np.mean([run(g, albedo, None, seed=s)[0] for s in (21, 22)], axis=0)
        tab, ref = tables[g, albedo], refs.get((g, albedo))
        e4 = [run(g, albedo, gamma, "eq4", seed=s) for s in (1, 2, 3)]
        ex = [run(g, albedo, gamma, "exact", tab, seed=s) for s in (4, 5, 6)]
        r = [100 * (a[0].sum() / b[0].sum() - 1) for a, b in zip(e4, ex)]
        m4, mx = np.mean([a[0] for a in e4], axis=0), np.mean([b[0] for b in ex], axis=0)
        c = 100 * (m4 / mx - 1)
        e_r = np.sqrt(np.var([a[0].sum() for a in e4], ddof=1) / 3 / m4.sum() ** 2
                      + np.var([b[0].sum() for b in ex], ddof=1) / 3 / mx.sum() ** 2) * 100
        line = (f"g {g:4.2f} albedo {albedo:4.2f} gamma {gamma:3.0f}: Eq.4 vs exact exit {np.mean(r):+6.2f} +- "
                f"{e_r:.2f}%  cells " + " ".join(f"{x:+5.1f}" for x in c[NCELL // 2:])
                + f"  walks/packet {np.mean([a[1] for a in e4]):.1f}")
        if ref is not None:
            line += (f" | vs exact transport: Eq.4 {100 * (m4.sum() / ref.sum() - 1):+5.2f}%,"
                     f" exact exit {100 * (mx.sum() / ref.sum() - 1):+5.2f}%")
        log(line)
    out.close()
