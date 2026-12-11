"""Position of the leaked packets of the MRW frequency cutoff (paper Eq. leak) against exact transport.

Exact non-grey walks from the centre of a sphere of radius R (as test_z0_cutoff.py: isotropic scattering at
chi = kappa + (1-g) sigma, re-emission from kappa dB/dT, thick band chi R >= gamma_cut = 5); the walk ends at
the exit or at the first re-emission in the thin band (leak), whose distance to the centre r is recorded.
Kernel (mcfost make_MRW_step_cutoff): exit time with an absorbing boundary at R_e = R + z0 / chi_D,band,
leak time ~ Exp(sigma = kappa_ref p_thin), leak radius from Eq. leak (s = r / R_e in [0, 1]), then
(a) clamped at R (mcfost) or (b) the distribution truncated at R (conditioned on r <= R).
Reported: leak fraction, mean r / R, quantiles, and the fraction of kernel leaks with r > R.
Usage: python3 test_leak_position.py [n_walks]   (default 20000; writes results/leak_position.txt)
"""
import os, sys, numpy as np
from astropy.io import fits

HC_K = 14387.77
GCUT = 5.0
Z0 = 0.7104
rng = np.random.default_rng(3)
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
    w = np.exp(-x) / (lam**6 * (-np.expm1(-x))**2) * x * np.gradient(lam)
    return kabs, chi, w


def powerlaw(beta, xmin=1e-2, xmax=40.0, n=600):
    x = np.geomspace(xmin, xmax, n)
    k = x ** beta
    return k, k.copy(), x ** 4 * np.exp(x) / np.expm1(x) ** 2 * np.gradient(x)


def exact(kabs, chi, w, R, band, n, maxstep=5_000_000):
    e_all = kabs * w; cdf_all = np.cumsum(e_all) / e_all.sum()
    e_b = np.where(band, e_all, 0.0); cdf_b = np.cumsum(e_b) / e_b.sum()
    pa = kabs / chi
    nu = np.minimum(np.searchsorted(cdf_b, rng.random(n)), chi.size - 1)
    pos = np.zeros((n, 3)); alive = np.ones(n, bool); rleak = np.full(n, np.nan)
    for _ in range(maxstep):
        i = np.flatnonzero(alive)
        if i.size == 0: break
        d = rng.normal(size=(i.size, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
        s = rng.exponential(size=i.size) / chi[nu[i]]
        p0 = pos[i]
        bq = (p0 * d).sum(1); cq = (p0 * p0).sum(1) - R * R
        smax = -bq + np.sqrt(bq * bq - cq)
        ds = np.minimum(s, smax)
        pos[i] = p0 + d * ds[:, None]
        alive[i[s >= smax]] = False
        j = i[s < smax]
        ja = j[rng.random(j.size) < pa[nu[j]]]
        nu[ja] = np.minimum(np.searchsorted(cdf_all, rng.random(ja.size)), chi.size - 1)
        lk = ja[~band[nu[ja]]]
        alive[lk] = False
        rleak[lk] = np.linalg.norm(pos[lk], axis=1)
    return rleak


NJ = np.arange(1, 400)
SG = np.linspace(0, 1, 2001)


def kernel(R, lamD, sigma, n):
    """Leak radii [same units as R] of n kernel walks; nan for escapes. Returns r (unclamped, s R_e) and R_e."""
    Re = R + Z0 * lamD
    a = np.pi**2 * lamD / (3 * Re**2)               # decay rate of mode 1 per unit path
    # escape path: inverse of the survival 2 sum (-1)^(j+1) exp(-j^2 a ct) on a grid
    ctg = np.geomspace(1e-4, 40, 4000) / a
    surv = np.clip(2 * ((-1.0) ** (NJ[:, None] + 1) * np.exp(-NJ[:, None]**2 * a * ctg)).sum(0), 0, 1)
    surv[ctg * a < 0.05] = 1.0
    cte = np.interp(rng.random(n), surv[::-1], ctg[::-1])
    ctl = rng.exponential(size=n) / sigma if sigma > 0 else np.full(n, np.inf)
    leak = ctl < cte
    r = np.full(n, np.nan)
    for k in np.flatnonzero(leak):
        tau = lamD * ctl[k] / (3 * Re**2)            # D t / R_e^2
        p = SG * (NJ[:, None] * np.sin(NJ[:, None] * np.pi * SG) * np.exp(-NJ[:, None]**2 * np.pi**2 * tau)).sum(0)
        c = np.cumsum(np.clip(p, 0, None)); c /= c[-1]
        r[k] = np.interp(rng.random(), c, SG) * Re
    return r, Re


def describe(r, R):
    x = r[np.isfinite(r)] / R
    q = np.percentile(x, [10, 50, 90])
    return x, f"{x.size / r.size:6.3f} {x.mean():6.3f} {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f}"


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    cases = [(f"kappa ~ nu^{b:g}", powerlaw(b)) for b in (1.5, 2)]
    cases += [(f"{nm} T={T:.0f}", dust(nm, T)) for nm in ("small", "pinte") for T in (20.0, 100.0)]
    out = open(os.path.join(HERE, "results", "leak_position.txt"), "w")

    def log(t):
        print(t, flush=True); out.write(t + "\n")

    log(f"# leak position r / R (R: physical sphere), {n} walks per case; gamma_cut = {GCUT}, z0 = {Z0}")
    log("# columns: leak fraction, mean, 10/50/90 % quantiles of r / R among leaks; kernel: r > R fraction, "
        "clamped (mcfost) and truncated means; KS distance to exact")
    for name, (ka, ch, w) in cases:
        for gam in (5.0, 10.0, 20.0):
            R = gam * (w / ch).sum() / w.sum()
            band = ch * R >= GCUT
            if not band.any():
                continue
            lamD = (w[band] / ch[band]).sum() / w[band].sum()
            kref = (ka[band] * w[band]).sum() / w[band].sum()
            p_thin = 1.0 - (ka[band] * w[band]).sum() / (ka * w).sum()
            re = exact(ka, ch, w, R, band, n)
            rk, Re = kernel(R, lamD, kref * p_thin, n)
            xe, se = describe(re, R)
            xk, sk = describe(rk, R)
            out_frac = np.mean(xk > 1)
            xc = np.minimum(xk, 1); xt = xk[xk <= 1]
            g = np.linspace(0, 1, 201)
            ks = lambda y: np.abs(np.searchsorted(np.sort(xe), g) / xe.size - np.searchsorted(np.sort(y), g) / y.size).max()
            log(f"{name:16s} gamma {gam:4.0f} gamma_b {R / lamD:6.1f} R_e/R {Re / R:5.3f}")
            log(f"   exact  {se}")
            log(f"   kernel {sk}   r > R {out_frac:.3f}   clamped mean {xc.mean():.3f} KS {ks(xc):.3f}"
                f"   truncated mean {xt.mean():.3f} KS {ks(xt):.3f}")
