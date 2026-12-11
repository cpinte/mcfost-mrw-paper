"""Non-grey MRW kernel: exact walk out of a sphere with the Pinte 2009 dust at fixed temperature
vs the MRW step, for a packet starting at the centre just after a re-emission (wavelength from
kappa_abs dB/dT, isotropic direction).

Compares, for a sphere of radius gamma Rosseland transport mfp (dB/dT Rosseland mean of
kappa_abs + (1 - g) kappa_sca at T):
  - the absorbed energy: exact number of absorptions vs kappa_ref <ct>, kappa_ref the dB/dT mean
    of kappa_abs (MCFOST);
  - the exit wavelength: exact distribution vs kappa_abs dB/dT (MCFOST redraws it), with the mean
    absorption and transport opacities of the exiting packets;
  - the exit direction <mu>.
Usage: python3 test_sphere_nongrey.py [n_walk]   (writes results/sphere_nongrey.txt)
"""
import os
import sys
import numpy as np
import test_slab_nongrey as ng
from exact_walk import Z0_HOPF


def tables(T):
    w = ng.dplanck_dT(T) * ng.dlam
    w /= w.sum()
    chi_r = 1.0 / (w / ng.ktr).sum()
    cdf = np.cumsum(ng.kabs * ng.dplanck_dT(T) * ng.dlam)
    return chi_r, (w * ng.kabs).sum() / chi_r, cdf / cdf[-1], w


def exact_sphere(gamma, T, n, seed):
    """Lengths in Rosseland transport mfp at T. Returns absorptions, exit lambda index, exit mu."""
    rng = np.random.default_rng(seed)
    chi_r, _, cdf, _ = tables(T)
    chi = ng.kext / chi_r
    pos = np.zeros((n, 3))
    d = rng.standard_normal((n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    il = np.minimum(np.searchsorted(cdf, rng.random(n)), ng.lam.size - 1)
    nabs = np.zeros(n)
    mu = np.zeros(n)
    alive = np.arange(n)
    while alive.size:
        p, di = pos[alive], d[alive]
        l = rng.exponential(1.0, alive.size) / chi[il[alive]]
        b = np.einsum("ij,ij->i", p, di)
        c = np.einsum("ij,ij->i", p, p) - gamma * gamma
        s = -b + np.sqrt(np.maximum(b * b - c, 0.0))
        out = l >= s
        p = p + np.where(out, s, l)[:, None] * di
        pos[alive] = p
        io = alive[out]
        mu[io] = np.einsum("ij,ij->i", p[out] / gamma, di[out])
        ii = alive[~out]
        if ii.size:
            sc = rng.random(ii.size) < ng.alb[il[ii]]
            isc, iab = ii[sc], ii[~sc]
            if isc.size:
                cos_t = ng.scatter_cos(il[isc], rng)
                d[isc] = _rotate(d[isc], cos_t, rng)
            if iab.size:
                nabs[iab] += 1
                v = rng.standard_normal((iab.size, 3))
                d[iab] = v / np.linalg.norm(v, axis=1)[:, None]
                il[iab] = np.minimum(np.searchsorted(cdf, rng.random(iab.size)), ng.lam.size - 1)
        alive = alive[~out]
    return nabs, il, mu


def exact_sphere_from(gamma, T, il0, d0, rng):
    """Exact walk from the centre of a sphere of radius gamma (Rosseland transport mfp at T) for
    packets with wavelength indices il0 and directions d0 (n, 3). Returns absorptions, exit
    wavelength index, exit position / gamma (n, 3), exit direction (n, 3)."""
    chi_r, _, cdf, _ = tables(T)
    chi = ng.kext / chi_r
    n = il0.size
    pos = np.zeros((n, 3))
    d = d0.copy()
    il = il0.copy()
    nabs = np.zeros(n)
    alive = np.arange(n)
    gam = np.broadcast_to(np.asarray(gamma, dtype=float), (n,)).copy()
    while alive.size:
        p, di = pos[alive], d[alive]
        l = rng.exponential(1.0, alive.size) / chi[il[alive]]
        b = np.einsum("ij,ij->i", p, di)
        c = np.einsum("ij,ij->i", p, p) - gam[alive] ** 2
        s = -b + np.sqrt(np.maximum(b * b - c, 0.0))
        out = l >= s
        p = p + np.where(out, s, l)[:, None] * di
        pos[alive] = p
        ii = alive[~out]
        if ii.size:
            sc = rng.random(ii.size) < ng.alb[il[ii]]
            isc, iab = ii[sc], ii[~sc]
            if isc.size:
                d[isc] = _rotate(d[isc], ng.scatter_cos(il[isc], rng), rng)
            if iab.size:
                nabs[iab] += 1
                v = rng.standard_normal((iab.size, 3))
                d[iab] = v / np.linalg.norm(v, axis=1)[:, None]
                il[iab] = np.minimum(np.searchsorted(cdf, rng.random(iab.size)), ng.lam.size - 1)
        alive = alive[~out]
    return nabs, il, pos / gam[:, None], d


def _rotate(d, cos_t, rng):
    n = d.shape[0]
    phi = 2.0 * np.pi * rng.random(n)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
    a = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(d, e1)
    o = cos_t[:, None] * d + (sin_t * np.cos(phi))[:, None] * e1 + (sin_t * np.sin(phi))[:, None] * e2
    return o / np.linalg.norm(o, axis=1)[:, None]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    os.makedirs("results", exist_ok=True)
    out = open("results/sphere_nongrey.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    log(f"# Non-grey sphere walk (Pinte 2009 dust), start at the centre after a re-emission, {n} walks")
    log("# absorptions: exact vs MRW kappa_ref (gamma + z0)^2 / 2; exit spectrum: mean kappa_abs and"
        " 1/chi_tr of the exiting packets relative to the kappa_abs dB/dT redraw of MCFOST")
    for T in (1087.0, 1250.0):
        chi_r, kref, cdf, w = tables(T)
        pe = np.diff(np.concatenate([[0.0], cdf]))
        kabs_r, ktr_r = ng.kabs / chi_r, ng.ktr / chi_r
        log(f"T = {T:g} K: kappa_ref / chi_R = {kref:.3f}, redraw spectrum <kabs>/chi_R = {(pe * kabs_r).sum():.3f}")
        log(f"{'gamma':>6} {'abs exact':>10} {'abs MRW':>8} {'ratio':>7} {'<kabs> exit/redraw':>19} "
            f"{'<1/ktr> exit/redraw':>20} {'<mu> exact':>11} {'<mu> MRW':>9}")
        for gamma in (2.0, 3.0, 5.0, 10.0):
            na, il, mu = exact_sphere(gamma, T, n if gamma < 10 else n // 4, seed=int(gamma * 7))
            mrw = kref * (gamma + Z0_HOPF) ** 2 / 2.0
            mu_m = ng.exit_mu(np.full(200000, gamma), np.random.default_rng(3)).mean()
            log(f"{gamma:6.1f} {na.mean():10.3f} {mrw:8.3f} {mrw / na.mean():7.3f} "
                f"{kabs_r[il].mean() / (pe * kabs_r).sum():19.3f} {(1 / ktr_r[il]).mean() / (pe / ktr_r).sum():20.3f} "
                f"{mu.mean():11.3f} {mu_m:9.3f}")
    out.close()
