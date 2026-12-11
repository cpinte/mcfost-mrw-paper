"""Exact Monte Carlo walk out of a homogeneous sphere, and the MRW (diffusion) model of the
same walk.

Units: lengths in extinction mean free paths (chi = kappa + sigma = 1). The MRW uses the
transport extinction chi_tr = kappa + (1 - g) sigma = 1 - albedo * g, and the sphere size
gamma = R0 * chi_tr (as the MRW trigger in MCFOST, d * chi_trans > gamma).

At each interaction the packet scatters (probability albedo, Henyey-Greenstein phase
function with asymmetry g) or is absorbed and re-emitted isotropically (probability
1 - albedo), as in the Bjorkman & Wood scheme for a single wavelength. The path length to
the first crossing of the sphere surface is what sets the energy deposited during the walk.

MRW model (Fleck & Canfield 1984; Min et al. 2009, Eq. 7-8), with an absorbing boundary at
R0 + z0 / chi_tr (z0 = 0 in the original method, 0.7104 with the extrapolation length):
    ct = -ln(y) * 3 / pi^2 * chi_tr * (R0 + z0 / chi_tr)^2,
    P(y) = 2 sum_{j>=1} (-1)^(j+1) y^(j^2)  (cumulative distribution of y)
Mean: <ct> = (gamma + z0)^2 / (2 chi_tr) extinction mean free paths.
"""

import numpy as np

Z0_HOPF = 0.710446  # q(inf) of the Hopf function (Milne problem)


def _hg_cos(g, n, rng):
    """cos(theta) from the Henyey-Greenstein phase function."""
    if abs(g) < 1e-6:
        return 2.0 * rng.random(n) - 1.0
    xi = rng.random(n)
    s = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi)
    return (1.0 + g * g - s * s) / (2.0 * g)


def _rotate(d, cos_t, rng):
    """Rotate unit vectors d (n,3) by polar angle acos(cos_t) and a uniform azimuth."""
    n = d.shape[0]
    phi = 2.0 * np.pi * rng.random(n)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    # orthonormal basis (e1, e2) perpendicular to d
    a = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(d, e1)
    out = (cos_t[:, None] * d + (sin_t * np.cos(phi))[:, None] * e1
           + (sin_t * np.sin(phi))[:, None] * e2)
    return out / np.linalg.norm(out, axis=1)[:, None]


def _isotropic(n, rng):
    d = rng.standard_normal((n, 3))
    return d / np.linalg.norm(d, axis=1)[:, None]


def exact_walk(gamma, g=0.0, albedo=1.0, n_walk=100000, seed=1):
    """Exact walk from the centre of a sphere of radius R0 = gamma / chi_tr.

    Returns (path, mu_exit, n_interactions):
      path: path length to the first crossing of the surface [extinction mean free paths]
      mu_exit: cosine between the exit direction and the outward normal
      n_interactions: number of interactions before leaving
    """
    rng = np.random.default_rng(seed)
    chi_tr = 1.0 - albedo * g
    R0 = gamma / chi_tr
    pos = np.zeros((n_walk, 3))
    d = _isotropic(n_walk, rng)  # emission at the centre: isotropic
    path = np.zeros(n_walk)
    mu = np.zeros(n_walk)
    n_int = np.zeros(n_walk, dtype=np.int64)
    alive = np.ones(n_walk, dtype=bool)
    while alive.any():
        idx = np.nonzero(alive)[0]
        p, di = pos[idx], d[idx]
        l = rng.exponential(1.0, idx.size)
        b = np.einsum("ij,ij->i", p, di)
        c = np.einsum("ij,ij->i", p, p) - R0 * R0
        s_exit = -b + np.sqrt(np.maximum(b * b - c, 0.0))
        out = l >= s_exit
        step = np.where(out, s_exit, l)
        p = p + step[:, None] * di
        pos[idx] = p
        path[idx] += step
        io = idx[out]
        if io.size:
            mu[io] = np.einsum("ij,ij->i", p[out] / R0, di[out])
            alive[io] = False
        # interactions for the packets still inside
        ii = idx[~out]
        if ii.size:
            n_int[ii] += 1
            dn = d[ii]
            scat = rng.random(ii.size) < albedo
            new = np.empty_like(dn)
            if scat.any():
                new[scat] = _rotate(dn[scat], _hg_cos(g, scat.sum(), rng), rng)
            if (~scat).any():
                new[~scat] = _isotropic((~scat).sum(), rng)
            d[ii] = new
    return path, mu, n_int


# ---- MRW model -------------------------------------------------------------------------

_y = np.linspace(1e-12, 1.0 - 1e-12, 400001)
_P = np.zeros_like(_y)
for _j in range(1, 80):
    _P += 2.0 * (-1) ** (_j + 1) * _y ** (_j * _j)
_P = np.clip(_P, 0.0, 1.0)


def mrw_path(gamma, z0=0.0, g=0.0, albedo=1.0, n=400000, seed=2):
    """Path length sampled by the MRW step for a sphere of size gamma [extinction m.f.p.]."""
    rng = np.random.default_rng(seed)
    chi_tr = 1.0 - albedo * g
    R0 = gamma / chi_tr
    y = np.interp(rng.random(n), _P, _y)
    return -np.log(y) * 3.0 / np.pi ** 2 * chi_tr * (R0 + z0 / chi_tr) ** 2


def mrw_mean_path(gamma, z0=0.0, g=0.0, albedo=1.0):
    """<ct> = (gamma + z0)^2 / (2 chi_tr) [extinction mean free paths]."""
    return (gamma + z0) ** 2 / (2.0 * (1.0 - albedo * g))


def fitted_z0(mean_path, gamma, g=0.0, albedo=1.0):
    """z0 such that the MRW mean path equals mean_path."""
    return np.sqrt(2.0 * (1.0 - albedo * g) * mean_path) - gamma


# ---- exit direction laws ----------------------------------------------------------------

def p_lambert(mu):
    return 2.0 * mu


def p_eddington(mu):
    """Emergent flux of a thick medium in the Eddington approximation: mu (1 + 1.5 mu)."""
    return mu * (1.0 + 1.5 * mu)
