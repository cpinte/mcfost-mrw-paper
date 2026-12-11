"""Chandrasekhar H-function for conservative isotropic scattering, and the exact Milne exit law."""
import numpy as np

_x, _w = np.polynomial.legendre.leggauss(400)
_mu = 0.5 * (_x + 1.0); _wt = 0.5 * _w


def _solve():
    H = np.ones_like(_mu)
    for _ in range(2000):
        # 1/H(mu) = 1/2 int_0^1 mu' H(mu') / (mu + mu') dmu'   (omega = 1)
        Hn = 1.0 / (0.5 * (_wt * _mu * H / (_mu[:, None] + _mu)).sum(axis=1))
        # the map sends c H to H / c: the geometric mean removes this oscillation of the scale
        Hn = np.sqrt(H * Hn)
        if np.max(abs(Hn - H)) < 1e-14:
            break
        H = Hn
    return Hn


_H = _solve()


def H(mu):
    """H(mu) at any mu in [0, 1] (from the integral equation, not interpolated)."""
    mu = np.atleast_1d(np.asarray(mu, float))
    return 1.0 / (0.5 * (_wt * _mu * _H / (mu[:, None] + _mu)).sum(axis=1))


alpha0 = (_wt * _H).sum()
alpha1 = (_wt * _mu * _H).sum()
alpha2 = (_wt * _mu ** 2 * _H).sum()


def p_milne(mu):
    """Exit direction of the Milne problem: mu H(mu) / alpha_1 (normalised on [0, 1])."""
    return np.asarray(mu) * H(mu) / alpha1


if __name__ == "__main__":
    print(f"H(0) {H(0.0)[0]:.6f}  H(1) {H(1.0)[0]:.6f} (2.9078)")
    print(f"alpha0 {alpha0:.6f} (2)  alpha1 {alpha1:.6f} (2/sqrt3 = {2/np.sqrt(3):.6f})")
    print(f"<mu> = alpha2/alpha1 = {alpha2/alpha1:.6f} (q_inf = 0.710446)")
    m = np.linspace(0, 1, 11)
    print("p_milne - mu(1+1.5mu):", np.round(p_milne(m) - m * (1 + 1.5 * m), 4))
