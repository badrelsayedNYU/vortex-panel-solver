"""Viscous drag estimate: drag polars, C_d vs. alpha and transition locations.

Points where the boundary layer separates before the TE are drawn as open red markers: the
Squire–Young drag is unreliable there. If an XFOIL viscous polar for NACA 0012 at Re = 1e6 is
present (data/xfoil/naca0012_visc_re1e6.txt), it is overlaid.
Writes figures/drag_polar.png and results/drag_polar.csv.
Usage: python scripts/drag_polar.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import legend_check
from panel import house_style as hs

hs.use("web")
import numpy as np

from panel.boundary_layer import viscous_drag
from panel.geometry import naca4
from panel.solver import PanelSolver
from panel.xfoil_io import read_polar_full

ROOT = Path(__file__).resolve().parent.parent
ALPHAS = np.arange(-4.0, 10.01, 1.0)
N = 200


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    rows = ["airfoil,re,alpha,cl,cd,xtr_upper,xtr_lower,separated"]
    # two panels on top, transition below: three side by side were unreadable at README width
    fig = plt.figure(figsize=hs.fs(10.5, 8.8), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.2, 1.0])   # middle row holds the legend of the top panels
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[2, :])]
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    styles = {5e5: ":", 1e6: "-", 3e6: "--"}
    for code, color in (("0012", hs.TOL_MUTED["indigo"]), ("2412", hs.TOL_MUTED["teal"])):
        s = PanelSolver(naca4(code, n_panels=N, closed_te=True))
        sols = [s.solve(a) for a in ALPHAS]
        for re, ls in styles.items():
            res = [viscous_drag(r, re) for r in sols]
            cl = np.array([r.cl_kj for r in sols])
            cd = np.array([v.cd for v in res])
            sep = np.array([v.separated for v in res])
            xu = np.array([v.upper.x_transition for v in res])
            xl = np.array([v.lower.x_transition for v in res])
            label = f"NACA {code}, Re = {re / 1e6:g} million"
            axes[0].plot(cd, cl, ls, color=color, label=label)
            axes[1].plot(ALPHAS, cd, ls, color=color)
            for ax, xs, ys in ((axes[0], cd, cl), (axes[1], ALPHAS, cd)):
                ax.plot(xs[sep], ys[sep], "o", mfc="none", mec=hs.TOL_MUTED["wine"], ms=6)
            if re == 1e6:
                axes[2].plot(ALPHAS, xu, "-o", ms=3, color=color, label=f"NACA {code}, upper surface")
                axes[2].plot(ALPHAS, xl, "--s", ms=3, color=color, label=f"NACA {code}, lower surface")
            rows += [f"NACA {code},{re:g},{a:g},{c:.5f},{d:.6f},{u:.4f},{lo:.4f},{int(sp)}"
                     for a, c, d, u, lo, sp in zip(ALPHAS, cl, cd, xu, xl, sep)]

    xfoil = ROOT / "data" / "xfoil" / "naca0012_visc_re1e6.txt"
    if xfoil.exists():
        pol = read_polar_full(xfoil)
        axes[0].plot(pol["CD"], pol["CL"], "k.", ms=4, label="XFOIL, NACA 0012, Re = 1 million")
        axes[1].plot(pol["alpha"], pol["CD"], "k.", ms=4)
    axes[0].plot([], [], "o", mfc="none", mec=hs.TOL_MUTED["wine"],
                 label="separated before the trailing edge (unreliable)")

    axes[0].set_xlabel("$C_d$")
    axes[0].set_ylabel("$C_l$ (inviscid)")
    axes[0].set_title("Drag polar")
    axes[1].set_xlabel(r"$\alpha$ (deg)")
    axes[1].set_ylabel("$C_d$")
    axes[1].set_title("Profile drag (Squire–Young)")
    axes[2].set_xlabel(r"$\alpha$ (deg)")
    axes[2].set_ylabel("transition $x/c$")
    axes[2].set_title("Transition location, Re = 1 million (Michel)")
    axes[0].yaxis.set_major_locator(plt.MultipleLocator(0.25))
    # one legend for both top panels (same curves), between the rows
    legend_ax.legend(*axes[0].get_legend_handles_labels(), loc="center", ncol=3, fontsize="small")
    axes[2].legend(fontsize="small", ncol=2)
    fig.suptitle("Integral boundary layer on the inviscid panel solution: Thwaites, Michel, Head")
    legend_check.finalize(fig)
    fig.savefig(ROOT / "figures" / "drag_polar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    (ROOT / "results" / "drag_polar.csv").write_text("\n".join(rows) + "\n")
    print("wrote figures/drag_polar.png, results/drag_polar.csv")


if __name__ == "__main__":
    main()
