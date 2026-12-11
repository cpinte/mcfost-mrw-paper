"""Size/accuracy of a tabulated exit law, and accuracy of the three-term analytic law (option B)."""
import warnings, numpy as np
from exit_exact import Sphere
from hfunc import p_milne
warnings.filterwarnings("ignore")
mu = np.concatenate([np.linspace(0.0025, 0.9, 180), 1 - np.geomspace(0.1, 1e-6, 80)])
x = np.concatenate([[0], mu, [1.0]])

def exact_p(G):
    s = Sphere(G, 600 if G <= 30 else 900)
    return mu * np.array([s.I(m) for m in mu])

def cdf(p):
    pp = np.concatenate([[0], p, [p[-1]]])
    c = np.concatenate([[0], np.cumsum(0.5 * (pp[1:] + pp[:-1]) * np.diff(x))])
    return c / c[-1]

def table(G):   # inverse CDF in t = sqrt(1 - mu) (the tail is (1-mu)^{1/2}): mu at fixed xi
    c = cdf(exact_p(G)); t = np.sqrt(1 - x)
    return lambda xi: np.interp(xi, c, t)

# 1. table interpolation error: gamma grid in log, xi grid uniform; test at mid points
for ng, nx in ((12, 64), (20, 128), (30, 256)):
    gg = np.geomspace(2, 100, ng); xi = np.linspace(0, 1, nx)
    T = np.array([table(G)(xi) for G in gg])
    errs = []
    for G in np.sqrt(gg[1:] * gg[:-1])[[0, 1, 2, ng // 2, -1]]:
        tex = table(G)
        j = np.searchsorted(gg, G) - 1; w = np.log(G / gg[j]) / np.log(gg[j + 1] / gg[j])
        xs = np.linspace(0, 1, 4001)
        t_int = (1 - w) * np.interp(xs, xi, T[j]) + w * np.interp(xs, xi, T[j + 1])
        mu_int, mu_ex = 1 - t_int ** 2, 1 - tex(xs) ** 2
        errs.append(abs(mu_int - mu_ex).max())
    print(f"table {ng} gamma x {nx} xi = {ng*nx} values ({ng*nx*8/1024:.0f} kB in double): max |mu error| at off-grid gamma {max(errs):.1e}")

# 2. option B: Milne + phi1/gamma (phi1 by Richardson from gamma = 50, 100) + singular term, renormalised
p50, p100 = exact_p(50.0), exact_p(100.0)
nrm = lambda p: p / np.trapezoid(np.concatenate([[0], p, [p[-1]]]), x)
pm = p_milne(mu)
phi1 = 2 * 100 * (nrm(p100) - pm) - 50 * (nrm(p50) - pm)   # gamma r = phi1 + phi2/gamma
print("option B (Milne + phi1/gamma + (pi/2) g e^-g / ((1-e^-g) sqrt(1-mu^2)), renormalised): max CDF error vs exact")
for G in (2, 3, 5, 7, 10, 20, 50):
    pe = exact_p(float(G))
    pb = pm + phi1 / G + 0.5 * np.pi * G * np.exp(-G) / ((1 - np.exp(-G)) * np.sqrt(1 - mu ** 2))
    pb2 = pm + phi1 / G
    print(f"  gamma {G:3d}: B {abs(cdf(pe) - cdf(np.maximum(pb, 0))).max():.4f}   Milne + phi1/gamma only {abs(cdf(pe) - cdf(np.maximum(pb2, 0))).max():.4f}")
