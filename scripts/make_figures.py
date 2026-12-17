"""Regenerate every figure in figures/ and table in results/.

Usage: python scripts/make_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import legend_check
from panel import house_style as hs

hs.use("web")
import numpy as np

import convergence
import drag_polar
import mcrit
import xfoil_compare
from panel.field import inside, stagnation_point, velocity
from panel.geometry import KarmanTrefftz, load_selig, naca4, read_selig
from panel.solver import PanelSolver
from panel.validation import (kt_exact_at_panels, kt_exact_cl, kt_exact_cp,
                              thin_airfoil_alpha_l0)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"



def fig_geometry():
    """Milestone 1: NACA sections, TE closure option, .dat repaneling, Kármán–Trefftz."""
    fig, axes = plt.subplots(2, 2, figsize=hs.fs(11, 6.5), layout="constrained")

    ax = axes[0, 0]
    for code, color in (("0012", hs.TOL_MUTED["indigo"]), ("2412", hs.TOL_MUTED["teal"]), ("4415", hs.TOL_MUTED["wine"])):
        af = naca4(code, n_panels=40)
        ax.plot(af.X, af.Y, "-o", ms=2.5, lw=1, color=color, label=f"NACA {code}")
    ax.plot(af.X[0], af.Y[0], "kv", ms=7, label="node 1 (lower TE)")
    ax.annotate("clockwise", xy=(0.45, -0.09), fontsize="small")
    ax.set_title("NACA 4-digit, N = 40 panels, cosine spacing")
    ax.legend(fontsize="small", loc="upper right")

    ax = axes[0, 1]
    for closed, style, label in ((False, "-o", "standard ($-0.1015x^4$, open TE)"),
                                 (True, "--s", "closed TE ($-0.1036x^4$)")):
        af = naca4("0012", n_panels=400, closed_te=closed)
        ax.plot(af.X, af.Y, style, ms=3, mfc="none", lw=1, label=label)
    ax.set_xlim(0.95, 1.004)
    ax.set_ylim(-0.006, 0.006)
    ax.set_title("NACA 0012 trailing edge (zoom)")
    ax.legend(fontsize="small")

    ax = axes[1, 0]
    name, x, y = read_selig(ROOT / "data" / "airfoils" / "e387.dat")
    af = load_selig(ROOT / "data" / "airfoils" / "e387.dat", n_panels=60)
    ax.plot(x, y, "x", ms=4, color="gray", label=f"{name}: {x.size} file points (UIUC)")
    ax.plot(af.X, af.Y, "-o", ms=2.5, lw=1, mfc="none", color=hs.TOL_MUTED["indigo"],
            label="spline repaneled, N = 60")
    ax.set_title("Selig .dat loader + cosine repaneling")
    ax.legend(fontsize="small", loc="upper right")

    ax = axes[1, 1]
    for kt, color in ((KarmanTrefftz(complex(-0.1, 0.0), 10.0), hs.TOL_MUTED["indigo"]),
                      (KarmanTrefftz(complex(-0.1, 0.1), 10.0), hs.TOL_MUTED["teal"]),
                      (KarmanTrefftz(complex(-0.1, 0.1), 0.0), hs.TOL_MUTED["wine"])):
        af = kt.airfoil(n_panels=40)
        label = (r"$\mu$ = (%.2f, %.2f), $\tau$ = %g°" % (kt.mu.real, kt.mu.imag, kt.tau_deg)
                 + (" (Joukowski)" if kt.tau_deg == 0 else ""))
        ax.plot(af.X, af.Y, "-o", ms=2.5, lw=1, color=color, label=label)
    ax.set_title("Kármán–Trefftz sections (exact-solution geometry)")
    ax.legend(fontsize="small", loc="upper right")

    for ax in axes.flat:
        ax.set_xlabel("$x/c$")
        ax.set_ylabel("$y/c$")
        if ax is not axes[0, 1]:
            ax.set_aspect("equal")
            ax.set_ylim(-0.15, 0.25)
    out = FIG_DIR / "geometry.png"
    legend_check.finalize(fig)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def fig_cp_basic(N=160):
    """Milestone 2: Cp on NACA 0012 / 2412 at several alpha, and the open-TE artifact.

    Two rows so the figure stays readable at any display width; legends sit in empty corners
    (upper right, where Cp is never that negative aft of the suction peak) instead of on the
    pressure-side curves and the trailing edge.
    """
    fig = plt.figure(figsize=hs.fs(11, 8.2), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.06)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    # house series colours (Paul Tol muted): indigo / teal / wine
    colors = ((0, hs.TOL_MUTED["indigo"]), (4, hs.TOL_MUTED["teal"]), (8, hs.TOL_MUTED["wine"]))
    for ax, code in zip(axes[:2], ("0012", "2412")):
        solver = PanelSolver(naca4(code, n_panels=N, closed_te=True))
        for alpha, color in colors:
            res = solver.solve(alpha)
            ax.plot(res.xc, res.Cp, color=color, lw=1.3,
                    label=fr"$\alpha$ = {alpha}°,  $C_l$ = {res.cl_kj:.3f}")
        ax.set_title(f"NACA {code} (closed TE), N = {N}")
        ax.legend(fontsize="small", loc="upper right", framealpha=1.0)

    ax = axes[2]
    # The two cases coincide over most of the chord and differ only at the trailing edge, so the
    # closed-TE curve is dashed, thicker and drawn on top, and the TE is shown in an inset.
    cases = []
    for closed, kw, label in ((False, dict(color=hs.TOL_MUTED["indigo"], lw=1.3, ls="-"), "standard open TE (gap not paneled)"),
                              (True, dict(color=hs.TOL_MUTED["teal"], lw=2.0, ls=(0, (3.5, 4.5)), zorder=3), "closed TE")):
        res = PanelSolver(naca4("0012", n_panels=N, closed_te=closed)).solve(0)
        ax.plot(res.xc, res.Cp, label=label, **kw)
        cases.append((res, kw))
    ax.set_title(r"NACA 0012, $\alpha$ = 0°: trailing-edge closure")
    ax.legend(fontsize="small", loc="lower center", framealpha=1.0)
    ins = ax.inset_axes([0.42, 0.55, 0.4, 0.3])
    for res, kw in cases:
        ins.plot(res.xc, res.Cp, **kw)
    ins.set_xlim(0.9, 1.002)
    ins.set_ylim(0.8, -1.9)
    ins.set_title("trailing edge", fontsize="small", backgroundcolor="white", zorder=10)
    ins.tick_params(labelsize="x-small")
    ax.indicate_inset_zoom(ins, edgecolor="0.4")

    for ax in axes:
        ax.invert_yaxis()
        ax.set_xlabel("$x/c$")
        ax.set_ylabel("$C_p$")
    fig.suptitle("Linear-strength vortex panel method: surface pressure (inviscid, incompressible)")
    out = FIG_DIR / "cp_basic.png"
    legend_check.finalize(fig)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def fig_kt_validation():
    """Milestone 3 (§5.1): panel Cp vs. the exact Kármán–Trefftz solution."""
    kt = KarmanTrefftz(complex(-0.1, 0.1), 10.0)
    fig, (ax, ax_err) = plt.subplots(1, 2, figsize=hs.fs(13, 4.6), layout="constrained")

    phi = np.linspace(-kt.beta - 1e-4, -kt.beta - 2 * np.pi + 1e-4, 4000)  # TE excluded (0/0)
    x_le, chord = kt.chord_transform()
    x_exact = (kt.z(kt.circle(phi)).real - x_le) / chord
    af80 = kt.airfoil(80)
    s80 = PanelSolver(af80)
    for alpha, color in ((0, hs.TOL_MUTED["indigo"]), (4, hs.TOL_MUTED["teal"]), (8, hs.TOL_MUTED["wine"])):
        ax.plot(x_exact, kt_exact_cp(kt, phi, alpha), color="black", lw=1)
        res = s80.solve(alpha)
        ax.plot(res.xc, res.Cp, "o", ms=3, mfc="none", color=color,
                label=fr"$\alpha$ = {alpha}°: $C_l$ = {res.cl_kj:.4f} (exact {kt_exact_cl(kt, alpha):.4f})")
    ax.plot([], [], color="black", lw=1, label="exact (conformal map)")
    ax.invert_yaxis()
    ax.set_xlabel("$x/c$")
    ax.set_ylabel("$C_p$")
    ax.set_title(r"Kármán–Trefftz section ($\mu$ = (-0.1, 0.1), $\tau$ = 10°), N = 80")
    ax.legend(fontsize="small", loc="lower right")

    for N, color in ((80, hs.TOL_MUTED["olive"]), (160, hs.TOL_MUTED["indigo"]), (320, hs.TOL_MUTED["teal"]), (640, hs.TOL_MUTED["wine"])):
        af = kt.airfoil(N)
        res = PanelSolver(af).solve(4)
        err = np.abs(res.Cp - kt_exact_at_panels(af, 4))
        ax_err.semilogy(res.xc, err, ".", ms=2.5, color=color,
                        label=f"N = {N}: max {err.max():.3f}, max excl. TE panels {err[2:-2].max():.3f}")
    ax_err.set_xlabel("$x/c$")
    ax_err.set_ylabel(r"$|C_p - C_{p,\mathrm{exact}}|$")
    ax_err.set_title(r"Pointwise error, $\alpha$ = 4°")
    ax_err.legend(fontsize="small", loc="upper center")
    out = FIG_DIR / "kt_validation.png"
    legend_check.finalize(fig)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def fig_thin_airfoil():
    """Milestone 3 (§5.2): C_l(alpha) vs. thin-airfoil theory, and the slope vs. thickness."""
    fig, (ax, ax_slope) = plt.subplots(1, 2, figsize=hs.fs(12, 4.4), layout="constrained")
    alphas = np.arange(-6, 12.1, 1.0)
    for code, color in (("0006", hs.TOL_MUTED["indigo"]), ("0012", hs.TOL_MUTED["teal"]), ("0018", hs.TOL_MUTED["wine"]),
                        ("2412", hs.TOL_MUTED["olive"])):
        s = PanelSolver(naca4(code, n_panels=320, closed_te=True))
        ax.plot(alphas, [s.solve(a).cl_kj for a in alphas], "o-", ms=3, color=color,
                label=f"NACA {code}, panel")
    a_l0 = np.rad2deg(thin_airfoil_alpha_l0(0.02, 0.4))
    ax.plot(alphas, 2 * np.pi * np.deg2rad(alphas), "k--", lw=1, label=r"thin airfoil, symmetric: $2\pi\alpha$")
    ax.plot(alphas, 2 * np.pi * np.deg2rad(alphas - a_l0), "k:", lw=1.2,
            label=fr"thin airfoil, NACA 2412 ($\alpha_{{L0}}$ = {a_l0:.2f}°)")
    ax.set_xlabel(r"$\alpha$ (deg)")
    ax.set_ylabel("$C_l$")
    ax.set_title("Lift curves, N = 320 (inviscid: no stall)")
    ax.legend(fontsize="small")

    t = np.array([0.06, 0.09, 0.12, 0.15, 0.18])
    slopes = []
    for ti in t:
        s = PanelSolver(naca4(f"00{int(round(100 * ti)):02d}", n_panels=320, closed_te=True))
        cl = [s.solve(a).cl_kj for a in (-2.0, 0.0, 2.0)]
        slopes.append(np.rad2deg(np.polyfit([-2.0, 0.0, 2.0], cl, 1)[0]) / (2 * np.pi))
    k, b = np.polyfit(t, slopes, 1)
    tt = np.linspace(0, 0.2, 50)
    ax_slope.plot(t, slopes, "o", color=hs.TOL_MUTED["indigo"], label="panel method, NACA 00xx")
    ax_slope.plot(tt, k * tt + b, "--", color=hs.TOL_MUTED["indigo"], lw=1,
                  label=fr"linear fit: $C_{{l,\alpha}}/2\pi$ = {b:.3f} + {k:.2f} $t/c$")
    ax_slope.axhline(1.0, color="black", lw=1, label=r"thin airfoil: $2\pi$")
    ax_slope.set_xlabel("thickness ratio $t/c$")
    ax_slope.set_ylabel(r"$C_{l,\alpha}\,/\,2\pi$")
    ax_slope.set_title("Lift slope tends to $2\\pi$ as thickness vanishes")
    ax_slope.legend(fontsize="small")
    out = FIG_DIR / "thin_airfoil.png"
    legend_check.finalize(fig)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def fig_streamlines(code="2412", alpha=8.0, N=200):
    """Milestone 5: streamlines and the pressure field, with the stagnation point marked."""
    af = naca4(code, n_panels=N, closed_te=True)
    res = PanelSolver(af).solve(alpha)
    xs, ys = stagnation_point(res)
    fig, axes = plt.subplots(1, 2, figsize=hs.fs(14, 4.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.9, 1]})
    for ax, (x0, x1, y0, y1, n, density) in zip(axes, ((-0.6, 1.8, -0.6, 0.6, 360, 2.2),
                                                       (-0.08, 0.12, -0.08, 0.06, 260, 2.0))):
        X, Y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, int(n * (y1 - y0) / (x1 - x0))))
        U, V = velocity(af, res.gamma, alpha, X, Y)
        mask = inside(af, X, Y)
        U, V = np.ma.array(U, mask=mask), np.ma.array(V, mask=mask)
        cp = 1.0 - (U**2 + V**2)
        pc = ax.contourf(X, Y, cp, levels=np.linspace(-2.5, 1.0, 36), cmap="RdBu_r", extend="both")
        ax.streamplot(X, Y, U, V, density=density, color="k", linewidth=0.6, arrowsize=0.6)
        ax.fill(af.X, af.Y, color="0.75", zorder=3)
        ax.plot(af.X, af.Y, color="k", lw=0.8, zorder=4)
        ax.plot(xs, ys, "o", color=hs.TOL_MUTED["sand"], mec="k", ms=7, zorder=5, label="stagnation point")
        ax.plot(af.X[0], af.Y[0], "s", color=hs.TOL_MUTED["sand"], mec="k", ms=6, zorder=5,
                label="trailing edge (Kutta: smooth outflow)")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xlabel("$x/c$")
        ax.set_ylabel("$y/c$")
        ax.grid(False)
    fig.colorbar(pc, ax=axes, label="$C_p$", shrink=0.9)
    axes[0].set_title(fr"NACA {code}, $\alpha$ = {alpha:g}°, $C_l$ = {res.cl_kj:.3f} (inviscid, N = {N})")
    axes[1].set_title(f"Leading edge: stagnation at\n$x/c$ = {xs:.4f}, $y/c$ = {ys:.4f}")
    axes[1].set_xticks([-0.05, 0.0, 0.05, 0.1])
    axes[0].legend(loc="lower right", fontsize="small")
    out = FIG_DIR / "streamlines.png"
    legend_check.finalize(fig)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    fig_geometry()
    fig_cp_basic()
    fig_kt_validation()
    fig_thin_airfoil()
    fig_streamlines()
    convergence.main()
    mcrit.main()
    drag_polar.main()
    xfoil_compare.main()


if __name__ == "__main__":
    main()
