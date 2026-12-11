"""Exact exit-direction law of a walk out of a sphere of radius R (mean free paths) from its centre,
conservative isotropic scattering: emergent intensity of a point source at the centre of the sphere.

Source function S = J (albedo 1), J = J_unc + J_c, J_unc = exp(-r) / (4 pi r^2) (luminosity 1).
With u = r J_c, the transport equation in spherical symmetry is the integral equation
  u(r) = 1/2 int_0^R [u_unc(r') + u(r')] [E1(|r - r'|) - E1(r + r')] dr',   u_unc = exp(-r) / (4 pi r).
Collocation at cell centres, u piecewise constant, kernel integrated exactly over each cell.
Emergent intensity at exit cosine mu: I(mu) = int_0^{2 R mu} S(r(s)) exp(-s) ds, r^2 = R^2 - 2 R mu s + s^2.
Packets that interacted at least once: p_s(mu) = mu I_c(mu) / int mu I_c dmu, where I_c excludes the
direct (uncollided) beam from the source (the e^{-R} delta(mu - 1) term) but includes the light
scattered once or more.
"""
import numpy as np
from scipy.special import expn
from scipy.integrate import quad


def _cells(R, n):
    # fine near the surface (Milne layer) and the centre
    x = np.linspace(0, 1, n + 1)
    e = R * (0.5 - 0.5 * np.cos(np.pi * x))
    return e


def _kernel_cell(r, a, b):
    """1/2 int_a^b [E1(|r - t|) - E1(r + t)] dt (antiderivative of E1 is -E2)."""
    def I1(lo, hi):   # int_lo^hi E1(|r - t|) dt
        tot = 0.0
        if hi <= r:      tot = expn(2, r - hi) - expn(2, r - lo)
        elif lo >= r:    tot = expn(2, lo - r) - expn(2, hi - r)
        else:            tot = (1.0 - expn(2, r - lo)) + (1.0 - expn(2, hi - r))
        return tot
    I2 = expn(2, r + a) - expn(2, r + b)
    return 0.5 * (I1(a, b) - I2)


def solve(R, n=600):
    e = _cells(R, n)
    c = 0.5 * (e[1:] + e[:-1])
    K = np.array([[_kernel_cell(ri, a, b) for a, b in zip(e[:-1], e[1:])] for ri in c])
    uunc = lambda t: np.exp(-t) / (4 * np.pi * t)
    # source term: 1/2 int u_unc(r') [E1(|r - r'|) - E1(r + r')] dr'
    def src(r):
        f = lambda t: uunc(t) * 0.5 * (expn(1, abs(r - t)) - expn(1, r + t)) if t > 0 else 0.0
        return quad(f, 0, R, points=[r], limit=400)[0]
    b = np.array([src(ri) for ri in c])
    u = np.linalg.solve(np.eye(n) - K, b)
    return c, u / c    # J_c at cell centres


class Sphere:
    def __init__(self, R, n=600):
        self.R = R
        self.c, self.Jc = solve(R, n)

    def S_c(self, r):
        return np.interp(r, self.c, self.Jc)

    def I(self, mu, collided_only=True):
        R = self.R
        def f(s):
            r = np.sqrt(max(R * R - 2 * R * mu * s + s * s, 1e-300))
            S = self.S_c(r) + np.exp(-r) / (4 * np.pi * r * r)   # J_unc scattered once along the ray
            return S * np.exp(-s)
        smax = 2 * R * mu
        pts = [R * mu] if 0 < R * mu < smax else None
        return quad(f, 0, smax, points=pts, limit=400, epsrel=1e-8)[0]

    def p_binned(self, edges, nsub=24):
        x, w = np.polynomial.legendre.leggauss(nsub)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            mu = 0.5 * (b - a) * x + 0.5 * (a + b)
            out.append(0.5 * (w * mu * np.array([self.I(m) for m in mu])).sum())
        out = np.array(out)
        flux = 2 * np.pi * (out * np.diff(edges)).sum() * 4 * np.pi * self.R ** 2   # escaping luminosity
        return out / (out * np.diff(edges)).sum(), flux
