"""Analysis of results/exit_residuals.npz: residual r_gamma(mu) = p_s(mu) - mu H(mu)/alpha_1."""
import numpy as np
from hfunc import p_milne, alpha1

d = np.load("results/exit_residuals.npz")
g, e, P, n = d["gammas"], d["edges"], d["p_s"], d["n"]
m = 0.5 * (e[1:] + e[:-1]); dm = np.diff(e)
# bin-averaged Milne law (no binning bias in the residual)
fine = np.linspace(0, 1, 50 * 200 + 1); pf = p_milne(fine)
pm = np.array([pf[i * 200:(i + 1) * 200 + 1].mean() for i in range(50)])
R = P - pm
sig = np.sqrt(P / (n[:, None] * dm))           # Poisson error of a density histogram
print("residual summary (max |r|, <mu>-q_inf, sigma of a bin):")
for k in range(len(g)):
    print(f"  gamma {g[k]:5.1f}: max|r| {abs(R[k]).max():.4f}  d<mu> {d['mu1'][k]-0.710446:+.4f}  "
          f"g*d<mu> {g[k]*(d['mu1'][k]-0.710446):.4f}  bin sigma {sig[k].mean():.4f}")
U, S, Vt = np.linalg.svd(R, full_matrices=False)
print("singular values:", np.round(S, 4), " fraction of variance:", np.round(S**2 / (S**2).sum(), 5))
np.savez("results/exit_residuals_svd.npz", m=m, R=R, sig=sig, U=U, S=S, Vt=Vt, g=g)
