"""Schematic of the test set-ups of the MRW paper (Sects. 2 and 3): (a) single sphere, (b) grey slab,
(c) non-grey slab with temperature updates. Writes setups.svg and setups.pdf.
Usage: python3 make_schematics.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, Arc

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"   # palette of make_figures.py
GREY, INK = "0.55", "0.15"
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "svg.fonttype": "none"})
COL2 = 7.09


def arrow(ax, p, q, color=INK, lw=1.0, style="-|>", ms=7, ls="-", z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))


def walk_2d(start, radius, rng, step=0.22, nmax=4000, box=None):
    """2D projection of an isotropic random walk until it leaves a circle (or a z-box)."""
    pts = [np.array(start, float)]
    for _ in range(nmax):
        mu = 2 * rng.random() - 1
        phi = 2 * np.pi * rng.random()
        d = np.array([np.sqrt(1 - mu * mu) * np.cos(phi), mu]) * rng.exponential(step)
        p = pts[-1] + d
        if radius is not None and np.hypot(*(p - start)) >= radius:
            u = d / np.linalg.norm(d)   # cut at the circle
            a, b = pts[-1] - start, u
            t = -a @ b + np.sqrt((a @ b) ** 2 - (a @ a - radius ** 2))
            pts.append(pts[-1] + t * b)
            break
        pts.append(p)
        if box is not None and not (box[0] < p[1] < box[1]):
            break
    return np.array(pts)


def panel_sphere(ax):
    rng = np.random.default_rng(5)
    R, z0 = 1.0, 0.71 / 2.0          # gamma = 2: z0 / R0 = 0.355
    ax.add_patch(Circle((0, 0), R + z0, fill=False, ls=(0, (3, 2)), lw=0.8, color=GREY))
    ax.add_patch(Circle((0, 0), R, fill=False, lw=1.0, color=INK))
    w = walk_2d((0, 0), R, rng, step=0.17)
    ax.plot(w[:, 0], w[:, 1], color=GREY, lw=0.5, zorder=1)
    ax.plot(w[1:-1, 0], w[1:-1, 1], "o", ms=1.4, color=GREY, zorder=1)
    ax.plot(*w[-1], "o", ms=2.5, mfc="white", mec=GREY, zorder=2)
    ax.plot(0, 0, "o", ms=3.5, color=INK, zorder=4)
    # MRW: jump to the sphere, exit direction about the normal
    th = np.radians(30)
    n = np.array([np.cos(th), np.sin(th)])
    arrow(ax, (0, 0), tuple(0.985 * R * n), color=BLUE, lw=1.4, ms=8)
    ax.plot(*(R * n), "o", ms=3, color=BLUE, zorder=4)
    arrow(ax, tuple(R * n), tuple((R + 0.7) * n), color=GREY, lw=0.6, style="-", ls=(0, (1, 1.5)))
    psi = np.radians(35)
    d = np.array([np.cos(th + psi), np.sin(th + psi)])
    arrow(ax, tuple(R * n), tuple(R * n + 0.75 * d), color=ORANGE, lw=1.3, ms=8)
    ax.add_patch(Arc(tuple(R * n), 0.8, 0.8, theta1=np.degrees(th), theta2=np.degrees(th + psi),
                     color=ORANGE, lw=0.7))
    m = R * n + 0.5 * np.array([np.cos(th + psi / 2), np.sin(th + psi / 2)])
    ax.text(*m, r"$\psi$", color=ORANGE, fontsize=7, va="center", ha="left")
    # labels
    ax.annotate(r"$R_0 = \gamma/\chi_\mathrm{R}$", xy=(-R * 0.7071, -R * 0.7071), xytext=(-1.85, -1.55),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
    ax.annotate(r"$R_0 + z_0/\chi_\mathrm{R}$", xy=((R + z0) * 0.5, -(R + z0) * 0.866), xytext=(0.6, -1.65),
                fontsize=7, color=GREY, arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
    ax.text(-0.5, -0.2, "MRW step:\n" r"path $ct$, Eq. (5)", color=BLUE, fontsize=6.5, ha="left", va="top")
    ax.text(1.05, 1.32, "exit direction:\n" r"$\mu = \cos\psi$, Eq. (6)", color=ORANGE, fontsize=6.5, ha="left")
    ax.annotate("exact walk", xy=tuple(w[-2]), xytext=(-1.95, 1.35), fontsize=6.5, color=GREY,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY))
    ax.set_xlim(-2.0, 2.4)
    ax.set_ylim(-1.85, 1.75)


def slab(ax, ncell=5, h=1.0, width=2.6, shade=None):
    for k in range(ncell):
        y0 = (k - ncell / 2) * h
        fc = shade[k] if shade is not None else "white"
        ax.add_patch(Rectangle((0, y0), width, h, fc=fc, ec=INK, lw=0.7, zorder=0))
    return ncell * h / 2


def history(ax, pts, last="o"):
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=GREY, lw=0.6, zorder=2)
    ax.plot(pts[1:-1, 0], pts[1:-1, 1], "o", ms=1.8, color=GREY, zorder=2)


def panel_grey(ax):
    half = slab(ax)
    W = 2.6
    src = (1.3, 0.0)
    c = np.array([1.05, 1.0])         # centre of the cell spanning 0.5-1.5: sphere radius < 0.5
    r = 0.45
    history(ax, [src, (1.6, 0.18), (1.35, 0.33), (1.7, 0.62), (1.4, 0.8), tuple(c)])
    ax.plot(*src, marker="*", ms=9, color=AQUA, zorder=5)
    ax.add_patch(Circle(tuple(c), r, fill=False, lw=0.9, color=BLUE, zorder=3))
    ax.plot(*c, "o", ms=2.5, color=INK, zorder=4)
    q = c + r * np.array([np.cos(2.2), np.sin(2.2)])
    arrow(ax, tuple(c), tuple(q), color=BLUE, lw=1.2, ms=7)
    e = q + 0.3 * np.array([np.cos(1.75), np.sin(1.75)])
    arrow(ax, tuple(q), tuple(e), color=ORANGE, lw=1.0, ms=6)
    pts = [tuple(e), (0.75, 1.95), (0.95, 2.2), (0.8, half + 0.45)]
    history(ax, pts)
    arrow(ax, pts[-2], pts[-1], color=GREY, lw=0.6, ms=5)
    ax.text(0.9, half + 0.5, "escape", fontsize=6.5, ha="left", va="bottom", color=GREY)
    ax.text(0.1, -0.3, "isotropic source", color=AQUA, fontsize=6.5, va="center", ha="left")
    ax.text(c[0] + 0.55, c[1], "MRW", color=BLUE, fontsize=6.5, va="center")
    ax.annotate("", xy=(W + 0.18, 0.5), xytext=(W + 0.18, 1.5),
                arrowprops=dict(arrowstyle="<->", lw=0.5, color=INK, shrinkA=0, shrinkB=0))
    ax.text(W + 0.28, 1.0, "20 m.f.p.", fontsize=6.5, va="center")
    ax.text(W / 2, -half - 0.15, "5 cells, grey,\nisotropic\nscattering", fontsize=6.5,
            ha="center", va="top")
    ax.set_xlim(-0.4, 4.0)
    ax.set_ylim(-half - 1.2, half + 0.95)


def panel_nongrey(ax):
    W = 2.6
    t = np.array([1.0, 0.4, 0.0, 0.4, 1.0])   # warmer surfaces: irradiated slab
    shade = [matplotlib.colors.to_rgba(ORANGE, 0.06 + 0.5 * x) for x in t]
    half = slab(ax, shade=shade)
    for x in (0.45, 1.3, 2.15):
        arrow(ax, (x, half + 0.5), (x, half + 0.05), color=ORANGE, lw=1.0, ms=6)
        arrow(ax, (x, -half - 0.5), (x, -half - 0.05), color=ORANGE, lw=1.0, ms=6)
    ax.text(W / 2, half + 0.55, "4000 K blackbody", color=ORANGE, fontsize=6.5, ha="center", va="bottom")
    # packet history in the central cell: scatterings (no walk), then an absorption starts a walk
    pts = np.array([[0.3, 0.3], [0.65, -0.2], [0.95, 0.22], [1.35, 0.0]])
    ax.plot(pts[:, 0], pts[:, 1], color=GREY, lw=0.6)
    ax.plot(pts[1:-1, 0], pts[1:-1, 1], "o", ms=3, mfc="white", mec=INK, mew=0.6, zorder=4)
    ax.plot(*pts[-1], "x", ms=4.5, mew=1.2, color=INK, zorder=4)
    ax.add_patch(Circle(tuple(pts[-1]), 0.45, fill=False, lw=0.9, color=BLUE, zorder=3))
    q = pts[-1] + 0.45 * np.array([np.cos(-0.5), np.sin(-0.5)])
    arrow(ax, tuple(pts[-1]), tuple(q), color=BLUE, lw=1.2, ms=7)
    arrow(ax, tuple(q), tuple(q + 0.3 * np.array([np.cos(-0.1), np.sin(-0.1)])), color=ORANGE, lw=1.0, ms=6)
    ax.plot(W + 0.25, 0.3, "o", ms=3, mfc="white", mec=INK, mew=0.6)
    ax.text(W + 0.42, 0.3, "scattering:\nno walk", fontsize=6.3, va="center")
    ax.plot(W + 0.25, -0.45, "x", ms=4.5, mew=1.2, color=INK)
    ax.text(W + 0.42, -0.45, "absorption:\nwalk", fontsize=6.3, va="center")
    ax.text(W / 2, -half - 0.6, "dust of the disc, 5 cells of 20\nRosseland transport m.f.p.;\n"
            "$T$ updated after each\nabsorption and walk", fontsize=6.3, ha="center", va="top")
    ax.set_xlim(-0.4, 4.0)
    ax.set_ylim(-half - 1.95, half + 0.95)


def panel_start(ax):
    """Start-direction error: after a forward scattering, the packet keeps its (inward) direction and
    exact transport leaves the sphere preferentially on that side; the MRW exit point is isotropic."""
    R = 1.0
    th = np.linspace(0, 2 * np.pi, 361)
    din = np.radians(-90)                       # incoming direction: downwards (into the slab)
    # exit-point density on the sphere, drawn as a curve outside it: exact (forward-biased) vs MRW (isotropic)
    rr = R + 0.05 + 0.75 * ((1 + np.cos(th - din)) / 2) ** 2      # exact: lobe along the packet direction
    ax.fill(rr * np.cos(th), rr * np.sin(th), color=ORANGE, alpha=0.18, lw=0, zorder=1)
    ax.plot(rr * np.cos(th), rr * np.sin(th), color=ORANGE, lw=1.1, zorder=2)
    rm = R + 0.05 + 0.75 / 3                                       # MRW: same mean, isotropic
    ax.plot(rm * np.cos(th), rm * np.sin(th), color=BLUE, ls=(0, (3, 2)), lw=1.0, zorder=2)
    ax.add_patch(Circle((0, 0), R, fill=False, lw=1.0, color=INK, zorder=3))
    # incoming flight, scattering at the centre (open circle), forward-scattered direction
    arrow(ax, (-0.32, 1.75), (-0.03, 0.1), color=GREY, lw=0.8, ms=6)
    ax.plot(0, 0, "o", ms=3.5, mfc="white", mec=INK, mew=0.7, zorder=5)
    arrow(ax, (0, 0), (0, -0.62), color=INK, lw=1.0, ms=6, z=4)   # along the lobe and the net flux
    # net flux of the irradiated slab
    arrow(ax, (1.95, 1.2), (1.95, 0.2), color=ORANGE, lw=1.6, ms=8)
    ax.text(2.05, 0.7, "net\nflux", color=ORANGE, fontsize=6.3, va="center", ha="left")
    ax.text(-0.32, 1.82, "forward scattering", fontsize=6.3, color=GREY, ha="center", va="bottom")
    ax.text(0.0, -2.05, "exact: exit points along\nthe direction of the packet", color=ORANGE,
            fontsize=6.3, ha="center", va="top")
    ax.text(0.0, -2.65, "MRW: isotropic exit point,\nnet flux erased", color=BLUE, fontsize=6.3,
            ha="center", va="top")
    ax.text(0.0, -3.25, "after an absorption ($\\times$):\nisotropic, both agree", color=INK, fontsize=6.3,
            ha="center", va="top")
    ax.set_xlim(-2.0, 2.4)
    ax.set_ylim(-3.9, 2.2)


if __name__ == "__main__":
    fig, ax = plt.subplots(1, 4, figsize=(COL2, 2.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.0, 1.0]})
    panel_sphere(ax[0])
    panel_grey(ax[1])
    panel_nongrey(ax[2])
    panel_start(ax[3])
    for a in ax:
        a.set_aspect("equal")
        a.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01, wspace=0.08)
    for x, t in zip((0.01, 0.26, 0.51, 0.76), ("(a) Single sphere", "(b) Grey slab", "(c) Non-grey slab",
                                               "(d) Start direction")):
        fig.text(x, 0.96, t, fontsize=8, va="top")
    for ext in ("svg", "pdf"):
        fig.savefig(f"{HERE}/setups.{ext}")
    print("setups.svg, setups.pdf done")
