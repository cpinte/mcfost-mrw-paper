"""Figures of the MRW paper, from the Python studies (results/) and the disc runs (mcfost/runs) of this repository.
  walk.pdf   exact sphere walk vs MRW: path distribution, exit law and its residual to the Milne law
  maps.pdf   disc temperature difference with standard MC, tau 1e6 and 1e9, gamma 2 (Sect. 4)
  gamma.pdf  band bias vs gamma, three dust models (Sect. 4.9)
  obs.pdf    SED and 1 um image flux at tau 1e9 (Sect. 4.10)
  galb.pdf   z0 = 0.7104 and exit law vs albedo x g, exact walks on a (g, albedo) grid (appendix)
Usage: python3 make_figures.py [walk maps gamma obs galb]   (default: all)
Needs the runs in ../mcfost/runs and an mcfost binary for the grid: $MCFOST, or $MCFOST_DIR/src/mcfost
(MCFOST_DIR: mcfost checkout, default ~/mcfost).
"""
import glob
import os
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)   # repository root
RUNS = f"{STUDY}/mcfost/runs"
MCFOST_DIR = os.environ.get("MCFOST_DIR", os.path.expanduser("~/mcfost"))
sys.path.insert(0, STUDY)

# categorical slots (validated, light surface): dust models, or schemes
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GREY = "0.6"
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "legend.frameon": False,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
COL1, COL2 = 3.46, 7.09   # A&A column and page widths [in]
R_IN = 0.1                # inner radius of the benchmark disc [au]


# ---- disc runs ------------------------------------------------------------------------------
def temperatures(label, tau, fname="Temperature.fits.gz"):
    """Temperatures of all seeds of runs/<label>_t<tau>_s<seed> (seed suffix: digits only); with the diffusion
    approximation, fname = Temperature_DA.fits.gz."""
    out = []
    for r in sorted(glob.glob(f"{RUNS}/{label}_t{tau}_s[0-9]*")):
        seed = r.rsplit("_s", 1)[1]
        if os.path.isdir(r) and seed.isdigit():
            out.append(fits.getdata(f"{r}/seed={seed}/data_th/{fname}").astype(float))
    return out


def reference(tau, ref_label="std"):
    ref_label += Z
    """Mean standard MC temperature, dark zone, band (as mcfost/analyse.py), noise."""
    refs = temperatures(ref_label, tau)
    ref = np.mean(refs, axis=0)
    dark = refs[0] <= 1.5
    ir0 = int(np.argmax(dark[0])) if dark.any() else 16
    band = np.zeros_like(dark)
    band[0:3, max(ir0 - 6, 0):ir0] = True
    band &= ~dark
    # noise of one run: band mean of one standard seed about the mean of the others (leave-one-out, as analyse.py)
    n = len(refs)
    loo = [100 * ((T - (ref * n - T) / (n - 1)) / ref)[band].mean() for T in refs] if n > 2 else []
    noise = np.std(loo, ddof=1) * (n - 1) / n if n > 2 else np.nan
    return ref, dark, band, noise


def band_bias(label, tau, ref, band):
    """Band mean of (T - ref) / ref [%] per seed: mean and error of the mean."""
    b = np.array([100 * ((T - ref) / ref)[band].mean() for T in temperatures(label, tau)])
    if len(b) == 0:
        return np.nan, np.nan
    return b.mean(), (b.std(ddof=1) / np.sqrt(len(b)) if len(b) > 1 else np.nan)


def grid():
    """Cell-centre r [au] and z [au] of the 100 x 70 grid (mcfost -disk_struct, cached)."""
    f = f"{HERE}/grid/data_disk/grid.fits.gz"
    if not os.path.exists(f):
        subprocess.run([os.environ.get("MCFOST", f"{MCFOST_DIR}/src/mcfost"), f"{STUDY}/mcfost/p1e6.para",
                        "-disk_struct", "-root_dir", f"{HERE}/grid"], check=True, capture_output=True)
    g = fits.getdata(f)
    return g[0, 0], g[1, 0]


# ---- figures -----------------------------------------------------------------------------------
# gamma is ordered: light (gamma 2) to dark (gamma 10), hue changes so that overlapping points stay distinct
RAMP = {2: "#e3a21a", 3: "#c2410c", 5: "#7e22ce", 10: "#1e3a8a"}   # ordered, distinct hues and lightness


def fig_walk():
    import exact_walk as ew
    from hfunc import p_milne
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.35))
    bins = np.logspace(np.log10(0.3), np.log10(300), 70)
    for gamma in (2, 5):
        c = RAMP[gamma]
        path, _, _ = ew.exact_walk(gamma, n_walk=100000, seed=1)
        h, e = np.histogram(path, bins=bins, density=True)
        x = np.sqrt(e[1:] * e[:-1])
        ax[0].step(x, h * x, where="mid", color=c, lw=1.6, alpha=0.45)
        for z0, ls in ((0.0, "--"), (0.7104, "-")):
            h, _ = np.histogram(ew.mrw_path(gamma, z0=z0), bins=bins, density=True)
            ax[0].plot(x, h * x, ls=ls, color=c, lw=0.9)
        ax[0].plot([], [], color=c, lw=2, label=f"$\\gamma = {gamma}$")
    from matplotlib.lines import Line2D
    style = [Line2D([], [], color="0.4", lw=1.6, alpha=0.45, label="exact"),
             Line2D([], [], color="0.4", lw=0.9, ls="--", label="MRW, $R_0$"),
             Line2D([], [], color="0.4", lw=0.9, label="MRW, $R_0 + z_0$")]
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.5, 200)
    ax[0].set_xlabel("path in the sphere [mean free paths]")
    ax[0].set_ylabel("$x\\,p(x)$")
    leg = ax[0].legend(fontsize=6.5, loc="upper right")
    ax[0].add_artist(leg)
    ax[0].legend(handles=style, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    ax[0].text(0.03, 0.95, "(a)", transform=ax[0].transAxes, va="top")

    # exit direction of the packets that interacted (ballistic escapes, fraction e^-gamma, removed):
    # exact walks (results/exit_residuals.npz, 1e6 walks per gamma) and exact law (exit_exact_grid.npz)
    W = np.load(f"{STUDY}/results/exit_residuals.npz")
    X = np.load(f"{STUDY}/results/exit_exact_grid.npz")
    e, mw = W["edges"], 0.5 * (W["edges"][1:] + W["edges"][:-1])
    mu, gx = X["mu"], list(X["gammas"])
    gw = list(W["gammas"])
    pm_bin = np.array([p_milne(np.linspace(a, b, 201)).mean() for a, b in zip(e[:-1], e[1:])])
    k50, k100 = gx.index(50), gx.index(100)
    phi1 = 2 * 100 * (X["p_s"][k100] - X["milne"]) - 50 * (X["p_s"][k50] - X["milne"])   # gamma r -> phi1 + phi2 / gamma
    mm = np.linspace(0, 1, 300)
    for gamma in (2, 5, 10):
        c, k, kw = RAMP[gamma], gx.index(gamma), gw.index(gamma)
        ax[1].plot(mu, X["p_s"][k], color=c, lw=0.9, label=f"$\\gamma = {gamma}$", zorder=2)
        ax[1].plot(mw[::3], W["p_s"][kw][::3], "o", ms=3.2, mfc="white", mec=c, mew=0.8, zorder=3)
    ax[1].plot(mm, p_milne(mm), color="k", lw=0.8, label="Milne, $\\mu H(\\mu)/\\alpha_1$")
    ax[1].plot(mm, 2 * mm, color="k", ls=":", lw=0.8, label="Lambert, $2\\mu$")
    ax[1].set_xlim(0, 1)
    ax[1].set_ylim(0, 4)
    ax[1].set_xlabel("$\\mu$ (exit direction)")
    ax[1].set_ylabel("$p_s(\\mu)$")
    ax[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.12, 1.0))
    ax[1].text(0.03, 0.95, "(b)", transform=ax[1].transAxes, va="top")
    ax[1].text(0.97, 0.03, "points: exact walks\nlines: exact law", transform=ax[1].transAxes, ha="right", fontsize=6.5)

    for gamma in (2, 3, 5, 10):
        c, k, kw = RAMP[gamma], gx.index(gamma), gw.index(gamma)
        ax[2].plot(mu, gamma * (X["p_s"][k] - X["milne"]), color=c, lw=1.1, label=f"$\\gamma = {gamma}$")
        sig = np.sqrt(W["p_s"][kw] / (W["n"][kw] * np.diff(e)))
        ax[2].errorbar(mw[::2], gamma * (W["p_s"][kw] - pm_bin)[::2], yerr=gamma * sig[::2], fmt="o", ms=2.2,
                       color=c, mew=0, elinewidth=0.6, capsize=0)
    ax[2].plot(mu, phi1, color="k", ls="--", lw=0.8, label="$\\gamma \\to \\infty$")
    ax[2].axhline(0, color="k", lw=0.4)
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(-1.2, 7)
    ax[2].set_xlabel("$\\mu$ (exit direction)")
    ax[2].set_ylabel("$\\gamma\\,[p_s(\\mu) - \\mu H(\\mu)/\\alpha_1]$")
    ax[2].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.12, 1.0))
    ax[2].text(0.03, 0.95, "(c)", transform=ax[2].transAxes, va="top")
    fig.tight_layout()
    fig.savefig(f"{HERE}/walk.pdf")


DA = "Temperature_DA.fits.gz"
ZR_MAX = {"1e6": 0.2, "1e9": 0.25}
EX = "E"         # no-cutoff runs with the exit law of Eq. exit (run_final_exit.sh); "" for the fitted exit law
PDA2 = "P2"      # 2D PDA applied to the Monte Carlo temperatures (post_pda2d.sh); "" for the PDA of the runs themselves
PDA_N = "_n8"   # PDA runs of Fig. maps with 1.28e8 packets (run_maps_pda_n8.sh); "" for 1.28e7
Z = os.environ.get("MRW_Z", "Z5")   # dark-zone threshold 5000 (slurm/runs_tz5000.txt); MRW_Z="" for 1500


NDC = "1e6_N1e9"   # runs without dark zone (1.28e9 packets, runs_nodark_c5.txt and runs_nodark_maps.txt on NT)


def fig_maps():
    """Temperature difference with standard MC. Top: tau 1e6 without dark zone (ndc_*, reference ndc_std); the
    former dark zone is outlined (dashed). Middle and bottom: tau 1e6 and 1e9 with the dark zone filled by the 2D
    PDA (d*P2, 1.28e8 packets, post_pda2d.sh); the edge of the diffusion region is outlined (solid). Band and dark
    zone means from the same runs as the maps."""
    r, z = grid()   # x axis: distance to the inner rim (the inner cells are refined down to 5e-9 au)
    titles = ["original MRW", "$z_0$, exit law, not chained", "walk after an absorption", "final: frequency cutoff"]
    rows = [("1e6", "nodark", ["ndc_g2min", "ndc_g2scattE", "ndc_g2absE", "ndc_c5abs"]),
            ("1e6", "pda", [l + Z for l in ("dg2old", "dg2scatt" + EX, "dg2abs" + EX, "dc5abs")]),
            ("1e9", "pda", [l + Z for l in ("dg2old", "dg2scatt" + EX, "dg2abs" + EX, "dc5abs")])]
    fig, ax = plt.subplots(3, 4, figsize=(COL2, 5.2), sharey="row")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.75")
    for i, (tau, kind, labels) in enumerate(rows):
        _, dark, band, _ = reference(tau)
        if kind == "nodark":
            refm = refd = np.mean(temperatures("ndc_std", NDC), axis=0)
            edge = dark
        else:
            refd = np.mean(temperatures("dstd" + Z + PDA2, tau + PDA_N, DA), axis=0)
            refm = np.mean(temperatures("dstd" + Z + PDA2, tau + PDA_N), axis=0)
            edge = temperatures("dstd" + Z + PDA2, tau + PDA_N, DA)[0] != temperatures("dstd" + Z + PDA2, tau + PDA_N)[0]
        for j, label in enumerate(labels):
            a = ax[i, j]
            if kind == "nodark":
                Tm = Td = temperatures(label, NDC)
            else:
                label = label + PDA2
                Tm, Td = temperatures(label, tau + PDA_N), temperatures(label, tau + PDA_N, DA)
            a.set_xscale("log")
            a.set_xlim(3e-9, 3)
            a.set_ylim(0, ZR_MAX[tau])
            if len(Td) == 0:
                a.text(0.5, 0.8, "runs pending", transform=a.transAxes, ha="center", va="center", fontsize=7)
            else:
                d = 100 * (np.mean(Td, axis=0) - refd) / refd
                im = a.pcolormesh(r - R_IN, z / r, d, cmap=cmap, vmin=-10, vmax=10, shading="nearest", rasterized=True)
                bm = np.mean([100 * ((t - refm) / refm)[band].mean() for t in Tm])
                dm = np.mean([100 * ((t - refd) / refd)[dark].mean() for t in Td])
                txt = f"band {round(bm, 1) + 0:+.1f}%\ndark zone {round(dm, 1) + 0:+.1f}%"
                pos = (0.97, 0.04, "right", "bottom") if tau == "1e9" else (0.03, 0.95, "left", "top")
                a.text(pos[0], pos[1], txt, transform=a.transAxes, fontsize=6.5, ha=pos[2], va=pos[3], linespacing=1.1)
            a.contour(r - R_IN, z / r, edge.astype(float), levels=[0.5], colors="k", linewidths=0.6,
                      linestyles="--" if kind == "nodark" else "-")
            if i == 0:
                a.set_title(titles[j], fontsize=7.5)
            if i == len(rows) - 1:
                a.set_xlabel("$r - r_\\mathrm{in}$ [au]")
        tlab = "10^6" if tau == "1e6" else "10^9"
        ax[i, 0].set_ylabel(f"$z/r$  ($\\tau = {tlab}$)" + ("\nno dark zone" if kind == "nodark" else "\n2D PDA"))
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cb = fig.colorbar(im, cax=fig.add_axes((0.93, 0.15, 0.012, 0.75)))
    cb.set_label("$\\Delta T / T$ [%]")
    fig.savefig(f"{HERE}/maps.pdf")


def fig_gamma():
    dusts = [("", "1 $\\mu$m (benchmark)", BLUE, "o"), ("_mrn", "0.03 $\\mu$m - 1 mm", ORANGE, "s"),
             ("_small", "0.1 $\\mu$m", AQUA, "^")]
    taus = [("1e5", "$\\tau = 10^5$"), ("1e6", "$\\tau = 10^6$"), ("1e9", "$\\tau = 10^9$")]
    gammas = [2, 3, 5, 10]
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.3), sharey=True)
    for k, (tau, title) in enumerate(taus):
        noises = []
        for n, (suf, name, c, mk) in enumerate(dusts):
            ref, _, band, noise = reference(tau + suf)
            noises.append(noise)
            x, y, e = [], [], []
            for g in gammas:
                m, s = band_bias(f"g{g}abs{EX}{Z}", tau + suf, ref, band)
                if np.isfinite(m):
                    x.append(g * (1 + 0.04 * (n - 1))); y.append(m); e.append(0 if np.isnan(s) else s)
            ax[k].errorbar(x, y, yerr=e, color=c, marker=mk, ms=4, lw=1, capsize=1.5, label=name)
            old = ("g2chain0" if (suf == "" and tau != "1e9") else "g2scatt") + EX + Z
            m, s = band_bias(old, tau + suf, ref, band)
            ax[k].errorbar([2 * (1 + 0.04 * (n - 1)) * 0.9], [m], yerr=[0 if np.isnan(s) else s], color=c,
                           marker=mk, mfc="white", ms=4, lw=0, elinewidth=1, capsize=1.5)
            # frequency cutoff: gamma <= gamma_cut = 5 gives the same walks (c5abs), then c10abs
            m5, s5 = band_bias("c5abs" + Z, tau + suf, ref, band)
            m10, s10 = band_bias("c10abs" + Z, tau + suf, ref, band)
            xc = np.array([2, 5, 10]) * (1 + 0.04 * (n - 1)) * 1.06
            ax[k].plot(xc[:2], [m5, m5], color=c, ls=":", lw=1)
            ax[k].plot(xc[1:], [m5, m10], color=c, ls=":", lw=1)
            ax[k].errorbar(xc[1:], [m5, m10], yerr=[0 if np.isnan(s5) else s5, 0 if np.isnan(s10) else s10],
                           color=c, marker="D", ms=3, mfc=c, mec="k", mew=0.5, lw=0, elinewidth=1, capsize=1.5)
        ax[k].axhspan(-max(noises), max(noises), color=GREY, alpha=0.25, lw=0)
        ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set_xscale("log")
        ax[k].set_xticks(gammas)
        ax[k].set_xticklabels([str(g) for g in gammas])
        ax[k].minorticks_off()
        ax[k].set_xlabel("$\\gamma_\\mathrm{min}$")
        ax[k].set_title(title, fontsize=7.5)
    ax[0].set_ylabel("band $\\Delta T / T$ [%]")
    ax[0].set_ylim(-6.3, 2.3)
    ax[2].legend(fontsize=6.5, loc="lower right")
    ax[0].text(0.97, 0.04, "open: walk after any event\ndiamonds, dotted: frequency cutoff", transform=ax[0].transAxes,
               fontsize=6.5, ha="right")
    fig.tight_layout()
    fig.savefig(f"{HERE}/gamma.pdf")


def fig_obs(i_sed=8):
    """Disc flux (total - direct star) of the ray-traced SEDs at tau 1e9 (the 251 px, 900 au images do not resolve
    the 0.1 au inner rim and overestimate its 1 um thermal emission by about 3.5). Seed means; reference = mean of
    the standard seeds; grey: +-1 sigma of one standard run."""
    TL = "1e9_fine"   # 19 inclinations, 0 to 90 deg in steps of 5 deg (run_final_exit.sh part C)

    def seeds(label):
        return sorted(int(d.rsplit("_s", 1)[1]) for d in glob.glob(f"{RUNS}/{label}_t{TL}_s[0-9]*") if os.path.isdir(d))

    def disc(label, seed):
        h = fits.open(f"{RUNS}/{label}_t{TL}_s{seed}/seed={seed}/data_th/sed_rt.fits.gz")
        return (h[0].data[0, 0] - h[0].data[1, 0]).astype(float), h[1].data.astype(float)   # [incl, lambda]

    i_all = np.linspace(0, 90, 19)
    lam = disc("obs_std" + Z, 1)[1]
    j2 = np.argmin(abs(lam - 2.2))
    sref = np.array([disc("obs_std" + Z, k)[0] for k in seeds("obs_std" + Z)])
    ref = sref.mean(axis=0)
    sig = 100 * (sref / ref).std(axis=0, ddof=1)
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.4))
    ax[0].fill_between(lam, -sig[i_sed], sig[i_sed], color=GREY, alpha=0.3, lw=0, step="mid")
    ax[1].fill_between(i_all, -sig[:, j2], sig[:, j2], color=GREY, alpha=0.3, lw=0)
    for label, c, ls, name in (("obs_g2old", ORANGE, "-", "original, $\\gamma_\\mathrm{min} = 2$"),
                               ("obs_g5old", ORANGE, "--", "original, $\\gamma_\\mathrm{min} = 5$"),
                               ("obs_g2new" + EX, BLUE, "-", "no cutoff, $\\gamma_\\mathrm{min} = 2$"),
                               ("obs_g5new" + EX, BLUE, "--", "no cutoff, $\\gamma_\\mathrm{min} = 5$"),
                               ("obs_c5", AQUA, "-", "final (cutoff)")):
        label += Z
        d = np.array([100 * (disc(label, k)[0] / ref - 1) for k in seeds(label)])
        m, e = d.mean(axis=0), d.std(axis=0, ddof=1) / np.sqrt(len(d))
        ax[0].plot(lam, m[i_sed], color=c, ls=ls, label=name)
        ax[1].errorbar(i_all, m[:, j2], yerr=e[:, j2], color=c, ls=ls, marker="o", ms=2, capsize=0, elinewidth=0.8)
    for a in ax:
        a.axhline(0, color="k", lw=0.5)
    ax[0].set_xscale("log")
    ax[0].set_xlim(0.5, 3000)
    ax[0].set_xlabel("$\\lambda$ [$\\mu$m]")
    ax[0].set_ylabel(f"disc flux difference [%], $i = {i_all[i_sed]:.0f}^\\circ$")
    ax[0].legend(fontsize=6.5, loc="lower right")
    ax[1].axvline(i_all[i_sed], color="k", lw=0.4, ls=":")
    ax[1].set_xlim(0, 90)
    ax[1].set_xlabel("inclination [deg]")
    ax[1].set_ylabel("2.2 $\\mu$m disc flux difference [%]")
    lo = min(a.get_ylim()[0] for a in ax)
    for a in ax:
        a.set_ylim(lo, 5)
    fig.tight_layout()
    fig.savefig(f"{HERE}/obs.pdf")


def fig_galb():
    """Mean-path error of the MRW with z0 = 0.7104 and exit cosine minus that of the exit law (Eq. exit, exact
    for isotropic scattering), against albedo x g, for all points of the grid g = 0-0.95, albedo = 0-1
    (steps 0.05) of test_grid_g_albedo.py."""
    d = np.load(f"{STUDY}/results/grid_g_albedo.npz")
    # <mu> of the exit law: ballistic escapes (mu = 1, e^-gamma) and the exact law of the others
    X = np.load(f"{STUDY}/results/exit_exact_grid.npz")
    gx, mx = list(X["gammas"]), np.concatenate([[0], X["mu"], [1.0]])
    def mu_law(gamma):
        p = X["p_s"][gx.index(gamma)]
        pp = np.concatenate([[0], p, [p[-1]]])
        m_s = np.trapezoid(mx * pp, mx) / np.trapezoid(pp, mx)
        return np.exp(-gamma) + (1 - np.exp(-gamma)) * m_s
    wg = (d["g"][:, None] * d["albedo"][None, :]).ravel()
    # gamma is ordered: one-hue ramp, light (gamma 2) to dark (gamma 10), value labelled on each curve
    ramp = RAMP
    bins = np.linspace(0.0, 0.95, 20)
    xc = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(2, 1, figsize=(COL1, 3.3), sharex=True)
    for k, gamma in enumerate(d["gamma"]):
        c = ramp[int(gamma)]
        for a, y in ((ax[0], 100 * d["err_071"][:, :, k].ravel()), (ax[1], (d["mu"][:, :, k] - mu_law(float(gamma))).ravel())):
            a.scatter(wg, y, s=3, color=c, alpha=0.6, lw=0, rasterized=True)
            ym = np.array([y[(wg >= lo) & (wg < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])])
            a.plot(xc, ym, color=c, lw=1.2)
            a.annotate(f"$\\gamma = {gamma:g}$", (xc[-1], ym[-1]), xytext=(3, 0), textcoords="offset points",
                       va="center", fontsize=6.5, color="k")
    for a in ax:
        a.axhline(0, color="k", lw=0.5)
        a.set_xlim(0, 1.08)
    ax[0].set_ylabel("mean path error [%]")
    ax[1].set_ylabel("$\\Delta \\langle\\mu\\rangle$")
    ax[1].set_xlabel("albedo $\\times\\ g$")
    fig.tight_layout()
    fig.savefig(f"{HERE}/galb.pdf", dpi=300)


# ---- slabs with temperature updates, 10 to 1250 K (Sect. 4.4) ----------------------------------
def read_slab_cutoff():
    """results/slab_cutoff_live*.txt -> {(dust, T, gamma, cut): (centre, err, surface, err)}."""
    import re
    d, key = {}, None
    for f in sorted(glob.glob(f"{STUDY}/results/slab_cutoff_live*.txt")):
        for line in open(f):
            m = re.match(r"(\w+) T_target = (\d+) K", line)
            if m:
                key = (m.group(1), int(m.group(2)))
                continue
            m = re.match(r"\s+gamma (\d+) g_cut\s+(\S+):\s+(\S+) \+- (\S+)\s+\S+ \+- \S+\s+(\S+) \+- (\S+)", line)
            if m and key:
                d[key + (int(m.group(1)), m.group(2))] = tuple(float(m.group(i)) for i in range(3, 7))
    return d


def fig_cutoff():
    d = read_slab_cutoff()
    dusts = [("pinte", "1 $\\mu$m (benchmark)"), ("small", "0.1 $\\mu$m"), ("mrn", "0.03 $\\mu$m - 1 mm")]
    schemes = [(2, "none", ORANGE, "-", "o", "no cutoff, $\\gamma_\\mathrm{min} = 2$"),
               (5, "none", ORANGE, "--", "s", "no cutoff, $\\gamma_\\mathrm{min} = 5$"),
               (2, "5", BLUE, "-", "D", "cutoff, $\\gamma_\\mathrm{min} \\leq 5$")]
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.1), sharey=True)
    for k, (dust, title) in enumerate(dusts):
        temps = sorted(t for (du, t, g, c) in d if du == dust and g == 2 and c == "none")
        for n, (g, cut, c, ls, mk, name) in enumerate(schemes):
            x = np.array(temps) * (1 + 0.06 * (n - 1))
            v = np.array([d[(dust, t, g, cut)] for t in temps])
            ax[k].errorbar(x, v[:, 0], yerr=v[:, 1], color=c, ls=ls, marker=mk, ms=3.5, lw=1, capsize=1.5,
                           label=name)
            ax[k].errorbar(x, v[:, 2], yerr=v[:, 3], color=c, ls="none", marker=mk, mfc="white", ms=3.5,
                           elinewidth=0.8, capsize=1.5)
        ax[k].axhspan(-1, 1, color=GREY, alpha=0.25, lw=0)
        ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set_xscale("log")
        ax[k].set_xticks([10, 30, 100, 300, 1000])
        ax[k].set_xticklabels(["10", "30", "100", "300", "1000"])
        ax[k].minorticks_off()
        ax[k].set_xlabel("slab temperature [K]")
        ax[k].set_title(title, fontsize=7.5)
    ax[0].set_ylabel("$\\Delta T / T$ [%]")
    ax[0].set_ylim(-6, 2.5)
    ax[2].legend(fontsize=6.5, loc="lower right")
    ax[0].text(0.03, 0.04, "filled: central cell, open: surface cell", transform=ax[0].transAxes, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{HERE}/cutoff.pdf")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["walk", "maps", "gamma", "obs", "galb", "cutoff"]
    for name in todo:
        globals()[f"fig_{name}"]()
        print(f"{name}.pdf done")
