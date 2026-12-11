"""Frequency cutoff for the MRW (prototype of the MCFOST implementation).

The walk only represents the wavelengths at which the sphere is optically thick: lambda is
"thick" if chi_tr(lambda) * R >= gamma_cut, "thin" otherwise. In the walk the packet diffuses with
the dB/dT Rosseland transport mean of the thick band and is absorbed at the dB/dT mean of the
thick band (kappa_ref,thick). A re-emission into the thin band (probability p_thin, the thin share
of kappa_abs dB/dT) ends the walk inside the sphere: leak rate per unit path
sigma = kappa_ref,thick * p_thin, competing with the escape time of the walk. The leaked packet
starts at the position of the diffusing packet at the leak time (survival-conditioned diffusion
density in the sphere), in an isotropic direction, with a thin-band wavelength, and is then
transported explicitly. Without leak, the packet leaves the sphere as before, with a thick-band
wavelength. Energy deposited: kappa_ref,thick * (path in the walk).

Lengths in any unit consistent with the opacities (the slab scripts use Rosseland transport mfp).
Refs: Densmore et al. 2012 (frequency-dependent hybrid IMC-DDMC), Keady & Cleveland 2017.
"""
import numpy as np

# ---- position at time t of a packet diffusing from the centre of a sphere with an absorbing
# boundary at radius R_e, conditioned on not having escaped: radial density in s = r / R_e
#   p(s | tau) ~ s * sum_n n sin(n pi s) exp(-n^2 pi^2 tau),  tau = D t / R_e^2
# (eigenfunctions sin(n pi s) / s, survival 2 sum (-1)^(n+1) exp(-n^2 pi^2 tau) as in Min et al. 2009).
# For tau < TAU_MIN the boundary is irrelevant: free diffusion, s = sqrt(2 tau) |N(0, I_3)|.
TAU_MIN, TAU_MAX, N_TAU, N_Q = 0.01, 2.0, 161, 257


def _pos_table():
    tau = np.exp(np.linspace(np.log(TAU_MIN), np.log(TAU_MAX), N_TAU))
    s = np.linspace(0.0, 1.0, 4001)
    n = np.arange(1, 81)[:, None]
    q = np.linspace(0.0, 1.0, N_Q)
    Q = np.empty((N_TAU, N_Q))
    for k, t in enumerate(tau):
        p = np.maximum(s * (n * np.sin(n * np.pi * s[None, :]) * np.exp(-(n * np.pi) ** 2 * t)).sum(0), 0.0)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]))])
        Q[k] = np.interp(q, c / c[-1], s)
    return tau, Q


POS_TAU, POS_Q = _pos_table()


def sample_s(tau, rng):
    """r / R_e of the survival-conditioned diffusion at reduced time tau (bilinear in log tau, quantile)."""
    tau = np.asarray(tau, dtype=float)
    out = np.empty(tau.size)
    sm = tau < TAU_MIN
    if sm.any():
        out[sm] = np.sqrt(2.0 * tau[sm]) * np.linalg.norm(rng.standard_normal((sm.sum(), 3)), axis=1)
    lg = ~sm
    if lg.any():
        x = np.log(np.minimum(tau[lg], TAU_MAX) / TAU_MIN) / np.log(TAU_MAX / TAU_MIN) * (N_TAU - 1)
        j = np.minimum(x.astype(int), N_TAU - 2)
        a = x - j
        u = rng.random(lg.sum()) * (N_Q - 1)
        i = np.minimum(u.astype(int), N_Q - 2)
        b = u - i
        row = lambda k: (1 - b) * POS_Q[k, i] + b * POS_Q[k, i + 1]
        out[lg] = (1 - a) * row(j) + a * row(j + 1)
    return np.minimum(out, 1.0)


def bands(W, R, kabs, ktr, gamma_cut):
    """Band quantities for walks of radius R with dB/dT weights W (n_walk x n_lambda, any
    normalisation). Returns thick mask, chi_R thick, kappa_ref thick, p_thin."""
    M = ktr[None, :] * R[:, None] >= gamma_cut
    Wm = W * M
    sdb = Wm.sum(1)
    sinv = (Wm / ktr[None, :]).sum(1)
    skt = (Wm * kabs[None, :]).sum(1)
    ska = (W * kabs[None, :]).sum(1)
    ok = sdb > 0
    chi = np.where(ok, sdb / np.where(sinv > 0, sinv, 1.0), 0.0)
    kref = np.where(ok, skt / np.where(ok, sdb, 1.0), 0.0)
    p_thin = np.where(ska > 0, 1.0 - skt / np.where(ska > 0, ska, 1.0), 1.0)
    return M, chi, kref, np.clip(p_thin, 0.0, 1.0)


def draw_band(W, kabs, M, rng):
    """Wavelength index from kappa_abs dB/dT restricted to mask M (rows)."""
    c = np.cumsum(W * kabs[None, :] * M, axis=1)
    c /= np.where(c[:, -1:] > 0, c[:, -1:], 1.0)
    return np.minimum((c < rng.random(W.shape[0])[:, None]).sum(1), W.shape[1] - 1)


def walk(R, chi, kref, p_thin, z0, sample_ct, rng):
    """Path length t, leak flag and (for leaks) radial position r <= R of the walks."""
    gam = R * chi
    t_esc = sample_ct(gam, np.full(R.size, z0), rng) / chi
    sigma = kref * p_thin
    with np.errstate(divide="ignore"):
        t_leak = np.where(sigma > 0, rng.exponential(1.0, R.size) / np.where(sigma > 0, sigma, 1.0), np.inf)
    leak = t_leak < t_esc
    t = np.where(leak, t_leak, t_esc)
    r = np.zeros(R.size)
    if leak.any():
        Re = R[leak] + z0 / chi[leak]
        tau = t[leak] / (3.0 * chi[leak] * Re ** 2)
        r[leak] = np.minimum(sample_s(tau, rng) * Re, R[leak])
    return t, leak, r
