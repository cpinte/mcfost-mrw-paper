"""Hybrid transport + MRW in a slab of thick cells with real (non-grey) dust, against exact
multi-wavelength transport.

Dust: Pinte et al. 2009 benchmark grains (1 micron, Draine silicate), properties written by
MCFOST (`mcfost p1e5.para -dust_prop`, files in data/): extinction kappa_lambda, albedo,
tabulated phase function (50 wavelengths). Isothermal medium at T = 1250 K, the temperature of
the band of cells where the MRW bias is measured in the disc (Sect. 4 of the study).

Exact transport, as MCFOST in Bjorkman & Wood mode at fixed temperature: free flight with
chi_lambda, scattering (probability albedo, tabulated phase function, wavelength kept) or
absorption followed by isotropic re-emission at a wavelength drawn from kappa_abs dB/dT.

MRW, as dust_transfer.f90 + thermal_emission.f90: walk once the packet has had n_min
interactions (scattering or absorption) in the cell, sphere radius d = distance to the
closest wall, d chi_R > gamma, with chi_R the dB/dT-weighted Rosseland mean of the transport
extinction kappa_abs + (1 - g) kappa_sca; ct with the extrapolation length; energy
kappa_ref * ct with kappa_ref the dB/dT-weighted mean of kappa_abs; exit wavelength drawn from
kappa_abs dB/dT; exit direction from the gamma-dependent law (MRW.f90).

Tally: absorbed energy per cell (number of absorptions in the exact transport, kappa_ref * ct in
the walk), proportional to the energy used for the temperature. Lengths in Rosseland transport
mean free paths (chi_R = 1). A deposition error dE/E gives dT/T ~ dE/E / 5.5.

Sources at the mid-plane: "thermal" (kappa_abs dB/dT, the re-emission spectrum), "star"
(Planck at 4000 K, the stellar photons reaching the band in the disc).

Usage: python3 test_slab_nongrey.py [n_packets]   (writes results/slab_nongrey.txt)
"""
import os
import sys
import numpy as np
from astropy.io import fits
from exact_walk import Z0_HOPF, _P, _y

T_DUST = float(os.environ.get("MRW_T", 1250.0))   # MRW_T: other temperature of the isothermal slab
T_STAR = 4000.0
DZ, NCELL = 20.0, 3          # cell thickness [Rosseland transport mfp], number of cells
HALF = 0.5 * DZ * NCELL
SAFETY = 1.0e-5
HC_K = 14387.77              # h c / k [micron K]

# ---- dust ------------------------------------------------------------------------------
# MRW_DUST = mrn / small: dust of data_mrn / data_small (mcfost/dust_<name>.para -dust_prop)
_d = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "data" + (f"_{os.environ['MRW_DUST']}" if os.environ.get("MRW_DUST") else ""))
lam = fits.getdata(os.path.join(_d, "lambda.fits.gz")).astype(float)
kext = fits.getdata(os.path.join(_d, "kappa.fits.gz")).astype(float)
alb = fits.getdata(os.path.join(_d, "albedo.fits.gz")).astype(float)
phase = fits.getdata(os.path.join(_d, "phase_function.fits.gz")).astype(float)  # (181, n_lambda)
# Controls with the same kext and albedo: MRW_ISOTROPIC (g = 0) or MRW_HG_G = g (Henyey-Greenstein
# phase function with this g at all wavelengths, sampled analytically). DUST_TAG labels the variant.
HG_G = float(os.environ["MRW_HG_G"]) if os.environ.get("MRW_HG_G") else None
if os.environ.get("MRW_ISOTROPIC"):
    HG_G = 0.0
DUST_TAG = ("" if HG_G is None else f"_hg{HG_G:g}") + (f"_{os.environ['MRW_DUST']}" if os.environ.get("MRW_DUST") else "")
if HG_G is not None:
    _ct = np.cos(np.radians(np.arange(181.0)))
    phase = np.repeat(((1.0 - HG_G ** 2) / (1.0 + HG_G ** 2 - 2.0 * HG_G * _ct) ** 1.5)[:, None], lam.size, axis=1)
theta = np.radians(np.arange(181.0))
_s = np.sin(theta)
g_lam = (phase * (np.cos(theta) * _s)[:, None]).sum(0) / (phase * _s[:, None]).sum(0)
if HG_G is not None:
    g_lam = np.full(lam.size, HG_G)
# CDF of cos(theta) per wavelength (trapezoid in theta, weight sin theta)
_pw = phase * _s[:, None]
_cdf = np.vstack([np.zeros(lam.size), np.cumsum(0.5 * (_pw[1:] + _pw[:-1]), axis=0)])
_cdf /= _cdf[-1]
_cdf = _cdf.T                 # (n_lambda, 181)
dlam = np.gradient(lam)


def planck(T):
    x = HC_K / (lam * T)
    ex = np.exp(-x)
    return ex / (lam ** 5 * (-np.expm1(-x)))


def dplanck_dT(T):
    x = HC_K / (lam * T)
    return planck(T) * x / (-np.expm1(-x)) / T


kabs = kext * (1.0 - alb)
ksca = kext * alb
ktr = kabs + (1.0 - g_lam) * ksca
wdb = dplanck_dT(T_DUST) * dlam
wdb /= wdb.sum()
CHI_R = 1.0 / (wdb / ktr).sum()
KAPPA_REF = (wdb * kabs).sum() / CHI_R     # [per Rosseland transport mfp]
CHI = kext / CHI_R                          # extinction per Rosseland transport mfp
cdf_reem = np.cumsum(kabs * dplanck_dT(T_DUST) * dlam)
cdf_reem /= cdf_reem[-1]
cdf_star = np.cumsum(planck(T_STAR) * dlam)
cdf_star /= cdf_star[-1]


def draw_lambda(cdf, n, rng):
    return np.minimum(np.searchsorted(cdf, rng.random(n)), lam.size - 1)


def scatter_cos(il, rng):
    xi = rng.random(il.size)
    if HG_G is not None:
        if HG_G == 0.0:
            return 2.0 * xi - 1.0
        g = HG_G
        return (1.0 + g * g - ((1.0 - g * g) / (1.0 - g + 2.0 * g * xi)) ** 2) / (2.0 * g)
    c = _cdf[il]
    k = np.clip((c < xi[:, None]).sum(1), 1, 180)
    f = (xi - c[np.arange(il.size), k - 1]) / np.maximum(c[np.arange(il.size), k] - c[np.arange(il.size), k - 1], 1e-300)
    return np.cos(theta[k - 1] + f * (theta[k] - theta[k - 1]))


# ---- MRW pieces (as MRW.f90) ---------------------------------------------------------------
def exit_mu(gam, rng, law="fit"):
    n = gam.size
    xi = rng.random(n)
    mu = np.minimum(np.sqrt(2.0 * xi), 1.0)
    for _ in range(30):
        mu = mu - (mu * mu * (1.0 + mu) - 2.0 * xi) / np.maximum(mu * (2.0 + 3.0 * mu), 1e-30)
    mu = np.clip(mu, 0.0, 1.0)
    if law == "lambert":
        return np.sqrt(xi)
    u = rng.random(n)
    f = np.minimum(1.063 * gam / (gam ** 2 - 1.284 * gam + 2.702), 1.0)
    peak = rng.random(n) < f
    mu[peak] = rng.random(peak.sum()) ** (1.0 / 9.0)
    mu[u < np.exp(-gam)] = 1.0
    return mu


def sample_ct(R, z0, rng):
    y = np.interp(rng.random(R.size), _P, _y)
    return -np.log(y) * 3.0 / np.pi ** 2 * (R + z0) ** 2


def cell_of(z):
    return np.clip(((z + HALF) // DZ).astype(int), 0, NCELL - 1)


def dist_wall(z):
    zc = z + HALF - cell_of(z) * DZ
    return np.minimum(zc, DZ - zc)


def new_dir(w, cos_t, rng):
    phi = 2.0 * np.pi * rng.random(w.size)
    return np.clip(w * cos_t + np.sqrt(np.maximum(0.0, 1.0 - w * w)) * np.sqrt(np.maximum(0.0, 1.0 - cos_t ** 2))
                   * np.cos(phi), -1.0, 1.0)


def run(gamma=None, z0=Z0_HOPF, exit="fit", chain=False, n_min=3, n_abs_min=0, source="thermal",
        n=20000, seed=1):
    """gamma None: exact transport. n_abs_min: absorptions required in the cell before a walk
    (0 as in MCFOST). Returns (absorbed energy per cell / n, walks / n, interactions / n)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n)
    w = 2.0 * rng.random(n) - 1.0
    il = draw_lambda(cdf_reem if source == "thermal" else cdf_star, n, rng)
    nint = np.zeros(n, dtype=int)
    nabs = np.zeros(n, dtype=int)
    dep = np.zeros(NCELL)
    n_mrw = n_int = 0
    alive = np.arange(n)
    while alive.size:
        mrw = np.zeros(alive.size, dtype=bool)
        if gamma is not None:
            d = dist_wall(z[alive])
            mrw = (nint[alive] >= n_min) & (nabs[alive] >= n_abs_min) & (d > gamma)
        if mrw.any():
            im = alive[mrw]
            R = (1.0 - SAFETY) * d[mrw]
            np.add.at(dep, cell_of(z[im]), KAPPA_REF * sample_ct(R, np.full(im.size, z0), rng))
            n_mrw += im.size
            wn = 2.0 * rng.random(im.size) - 1.0
            z[im] += R * wn
            w[im] = new_dir(wn, exit_mu(R, rng, exit), rng)
            il[im] = draw_lambda(cdf_reem, im.size, rng)
            again = chain & (dist_wall(z[im]) > gamma)
            nint[im] = np.where(again, n_min, 0)
            nabs[im] = np.where(again, n_abs_min, 0)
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
            if isc.size:
                w[isc] = new_dir(w[isc], scatter_cos(il[isc], rng), rng)
            if iab.size:
                np.add.at(dep, cell_of(z[iab]), 1.0)
                nabs[iab] += 1
                w[iab] = 2.0 * rng.random(iab.size) - 1.0
                il[iab] = draw_lambda(cdf_reem, iab.size, rng)
            if esc.any():
                keep = np.ones(n, dtype=bool)
                keep[it[esc]] = False
                alive = alive[keep[alive]]
    return dep / n, n_mrw / n, n_int / n


if __name__ == "__main__":
    n_pkt = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    os.makedirs("results", exist_ok=True)
    out = open("results/slab_nongrey.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")
        out.flush()

    log(f"# Non-grey slab: {NCELL} cells of {DZ:g} Rosseland transport mfp, T = {T_DUST:g} K, "
        f"{n_pkt} packets per variant")
    log(f"# chi_R (dB/dT Rosseland, transport) = {CHI_R:.1f}, kappa_ref / chi_R = {KAPPA_REF:.3f}, "
        f"<g> (dB/dT) = {(wdb * g_lam).sum():.3f}, <albedo> (dB/dT) = {(wdb * alb).sum():.3f}")
    log("# columns: absorbed energy relative to exact transport - 1 [%] (total, centre, edge cell), walks"
        " and interactions per packet")
    for source in ("thermal", "star"):
        ref, _, ni = run(None, source=source, n=4 * n_pkt, seed=7)
        ref2, _, _ = run(None, source=source, n=n_pkt, seed=8)
        log()
        log(f"source {source}: exact transport {ref.sum():.1f} absorptions per packet, {ni:.0f} interactions;"
            f" independent seed: {100 * (ref2.sum() / ref.sum() - 1):+.2f} %")
        variants = [
            ("Min 2009 (z0 0, Lambert, chained)", dict(z0=0.0, exit="lambert", chain=True)),
            ("chained, z0 every step", dict(chain=True)),
            ("not chained (MCFOST default)", dict()),
            ("not chained, n_min 30", dict(n_min=30)),
            ("not chained, 1 absorption in cell", dict(n_abs_min=1)),
            ("not chained, 3 absorptions in cell", dict(n_abs_min=3)),
        ]
        for gamma in (2.0, 5.0):
            log(f"gamma = {gamma:g}")
            log(f"{'variant':>38} {'total':>7} {'centre':>7} {'edge':>7} {'walks':>7} {'n_int':>8}")
            for lab, kw in variants:
                dep, nm, nc = run(gamma, source=source, n=n_pkt, seed=11, **kw)
                log(f"{lab:>38} {100 * (dep.sum() / ref.sum() - 1):+7.2f} "
                    f"{100 * (dep[NCELL // 2] / ref[NCELL // 2] - 1):+7.2f} {100 * (dep[0] / ref[0] - 1):+7.2f} "
                    f"{nm:7.1f} {nc:8.0f}")
    out.close()
