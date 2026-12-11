"""Extrapolation length z0 of the non-grey walk with and without the frequency cutoff of the MRW
(mcfost lmrw_cutoff, gamma_cut = 5), for steep opacity laws: power laws kappa ~ nu^beta (no
scattering), the law of Giorla & Sentis (1987), and the three dust models at 10 to 1250 K.

Exact walk from the centre of a sphere of radius R, isotropic scattering at chi = kappa + (1-g) sigma
(frequency kept), absorption -> re-emission from kappa w (w = dB/dT; Planck for Giorla & Sentis).
The sphere is the same for both kernels: R = gamma / chi_D, chi_D the w-weighted harmonic mean of chi
over the whole spectrum.
- No cutoff: the walk represents the whole spectrum; the packet starts with nu from kappa w and walks
  until it leaves the sphere.
- Cutoff: thick band chi(nu) R >= gamma_cut, gamma_b = R chi_D,band (the radius seen by the mcfost
  trigger, >= gamma_cut); the packet
  starts with nu from kappa w in the band, and the walk ends at the exit or at the first re-emission
  in the thin band (leak). The cutoff kernel draws the exit time with an absorbing boundary at
  R + z0 / chi_D,band and a leak time ~ Exp(sigma), sigma = kappa_ref,band p_thin, and deposits
  kappa_ref,band ct: E[ct] = 2 sum_j (-1)^(j+1) / (j^2 pi^2 lambda_D / (3 R_e^2) + sigma).
z0_eff [band diffusion mfp] is the z0 for which the kernel reproduces the exact mean path (with sigma = 0 without cutoff,
z0 = sqrt(2 <L> chi_D) - gamma). E_ex / E_mrw: exact absorbed energy during the walk,
sum kappa(nu) ds, over that of the kernel with z0 = 0.7104. p_thin: thin share of kappa w.
Usage: python3 test_z0_cutoff.py [n_walks]   (default 20000; writes results/z0_cutoff.txt)
"""
import os, sys, numpy as np
from astropy.io import fits
from scipy.optimize import brentq

HC_K = 14387.77
GCUT = 5.0
Z0 = 0.7104
rng = np.random.default_rng(2)
HERE = os.path.dirname(os.path.abspath(__file__))


def dust(name, T):
    d = os.path.join(HERE, "data" + ("" if name == "pinte" else "_" + name))
    lam = fits.getdata(d + "/lambda.fits.gz").astype(float)
    kext = fits.getdata(d + "/kappa.fits.gz").astype(float)
    alb = fits.getdata(d + "/albedo.fits.gz").astype(float)
    ph = fits.getdata(d + "/phase_function.fits.gz").astype(float)
    th = np.radians(np.arange(181.0)); s = np.sin(th)
    g = (ph * (np.cos(th) * s)[:, None]).sum(0) / (ph * s[:, None]).sum(0)
    kabs = kext * (1 - alb); chi = kabs + (1 - g) * kext * alb
    x = HC_K / (lam * T)
    w = np.exp(-x) / (lam**6 * (-np.expm1(-x))**2) * x * np.gradient(lam)   # dB/dT dlambda
    return kabs, chi, w


def powerlaw(beta, xmin=1e-2, xmax=40.0, n=600):
    x = np.geomspace(xmin, xmax, n)
    k = x ** beta
    w = x ** 4 * np.exp(x) / np.expm1(x) ** 2 * np.gradient(x)     # dB_nu/dT dnu
    return k, k.copy(), w


def giorla(n=400, xmin=0.05, xmax=40.0):
    x = np.geomspace(xmin, xmax, n)
    k = -np.expm1(-x) / x**3
    return k, k.copy(), x**3 / np.expm1(x) * np.gradient(x)


def band_props(kabs, chi, w, R, cut):
    b = chi * R >= GCUT if cut else np.ones(chi.size, bool)
    lamD = (w[b] / chi[b]).sum() / w[b].sum()
    kref = (kabs[b] * w[b]).sum() / w[b].sum()
    p_thin = 1.0 - (kabs[b] * w[b]).sum() / (kabs * w).sum()
    return b, lamD, kref, p_thin




def mean_kernel(R, lamD, sigma, z0):
    Re = R + z0 * lamD
    j = np.arange(1, 4001)
    return 2 * np.sum((-1.0) ** (j + 1) / (j**2 * np.pi**2 * lamD / (3 * Re**2) + sigma))


def walk(kabs, chi, w, R, band, n, maxstep=5_000_000):
    e_all = kabs * w; cdf_all = np.cumsum(e_all) / e_all.sum()
    e_b = np.where(band, e_all, 0.0); cdf_b = np.cumsum(e_b) / e_b.sum()
    pa = kabs / chi
    nu = np.minimum(np.searchsorted(cdf_b, rng.random(n)), chi.size - 1)
    pos = np.zeros((n, 3)); L = np.zeros(n); E = np.zeros(n); alive = np.ones(n, bool)
    for _ in range(maxstep):
        i = np.flatnonzero(alive)
        if i.size == 0: break
        d = rng.normal(size=(i.size, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
        s = rng.exponential(size=i.size) / chi[nu[i]]
        p0 = pos[i]
        bq = (p0 * d).sum(1); cq = (p0 * p0).sum(1) - R * R
        smax = -bq + np.sqrt(bq * bq - cq)
        ds = np.minimum(s, smax)
        L[i] += ds; E[i] += kabs[nu[i]] * ds
        pos[i] = p0 + d * ds[:, None]
        alive[i[s >= smax]] = False
        j = i[s < smax]
        ab = rng.random(j.size) < pa[nu[j]]
        ja = j[ab]
        nu[ja] = np.minimum(np.searchsorted(cdf_all, rng.random(ja.size)), chi.size - 1)
        alive[ja[~band[nu[ja]]]] = False          # leak (never with band = all)
    return L, E


def case(kabs, chi, w, gam, cut, n):
    R = gam * (w / chi).sum() / w.sum()
    if cut and chi.max() * R < GCUT:
        return np.nan, np.nan, np.nan, 1.0, np.nan
    band, lamD, kref, p_thin = band_props(kabs, chi, w, R, cut)
    sigma = kref * p_thin
    L, E = walk(kabs, chi, w, R, band, n)
    Lm, Le = L.mean(), L.std() / np.sqrt(n)
    f = lambda z: mean_kernel(R, lamD, sigma, z) - Lm
    try:
        z = brentq(f, -0.99 * R / lamD, 50.0)
        dz = Le / (mean_kernel(R, lamD, sigma, z + 0.01) - mean_kernel(R, lamD, sigma, z)) * 0.01
    except ValueError:
        z, dz = np.nan, np.nan
    Em = kref * mean_kernel(R, lamD, sigma, Z0)
    return z, dz, E.mean() / Em, p_thin, R / lamD


n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
cases = [("grey", (np.ones(1), np.ones(1), np.ones(1)))]
cases += [(f"kappa ~ nu^{b:g}", powerlaw(b)) for b in (1, 1.5, 2, 2.5)]
cases += [("Giorla & Sentis", giorla())]
for name in ("small", "pinte", "mrn"):
    for T in (10.0, 20.0, 100.0, 1250.0):
        cases.append((f"{name} T={T:.0f}", dust(name, T)))
gams = (5.0, 10.0, 20.0)
out = open(os.path.join(HERE, "results", "z0_cutoff.txt"), "w")


def log(t):
    print(t, flush=True); out.write(t + "\n")


log(f"# z0_eff [diffusion mfp of the walk], E_ex/E_mrw (z0 = 0.7104) and p_thin; {n} walks; gamma_cut = {GCUT}")
log(f"{'case':18s} {'cutoff':6s} " + " ".join(f"{'g=%g: g_b':>9s} {'z0_eff':>13s} {'E_ex/E':>6s} {'p_thin':>6s}" % g for g in gams))
for name, (ka, ch, w) in cases:
    for cut in (False, True):
        r = [case(ka, ch, w, g, cut, n) for g in gams]
        log(f"{name:18s} {'yes' if cut else 'no':6s} " +
            " ".join(f"{gb:9.1f} {z:6.2f} +- {e:4.2f} {q:6.3f} {p:6.3f}" for z, e, q, p, gb in r))
