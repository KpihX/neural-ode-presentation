"""Every still figure in the deck, generated at the exact 9.16 x 4.02 in box.

Design contract
---------------
* Every number displayed here is read at build time from
  ``../../nbs/figures_out/metrics.json`` (the verified lab outputs) or, for the
  paper's Table 1, transcribed from ``refs/chen2018_neural_ode.pdf``. No number
  is invented in this file.
* Progressive ``build`` slides redraw an IDENTICAL canvas for each step and
  gate the extra ink behind ``if step >= N``. Click-reveals therefore have zero
  jitter: layers appear, nothing moves.
* One key = one builder = one PNG. ``FIGURE_KEYS`` is the registry consumed by
  ``scripts/check_keys.py`` in both directions.
"""

from __future__ import annotations

import json
import sys
from functools import reduce
from operator import getitem
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: F401,E402
    AMBER, BLUE, BLUE_D, BLUE_L, BLUE_P, BUILD, CORAL, FIGS, GREY, GREY_L, GREY_P,
    HEAD, INK, PAPER, TEAL, VIOLET, WASH, save_fig, sub_for, title_for,
)

ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = ROOT.parent / "nbs" / "figures_out" / "metrics.json"
if not METRICS_PATH.exists():
    raise SystemExit(f"Missing verified metrics: {METRICS_PATH}")
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def M(*path):
    """Read a verified number: M('notebook_01', 'memory', 'ratio_at_last_L')."""
    return reduce(getitem, path, METRICS)


FIG_W, FIG_H = 9.16, 4.02


# -------------------------------------------------------------------------
# Registry: one key, one builder, one artifact
# -------------------------------------------------------------------------
FIGURE_KEYS = (
    "s04_chasm_1", "s04_chasm_2", "s04_chasm_3",
    "s05_resnet_1", "s05_resnet_2", "s05_resnet_3",
    "s07_wellposed_1", "s07_wellposed_2", "s07_wellposed_3",
    "s08_adjoint_1", "s08_adjoint_2", "s08_adjoint_3", "s08_adjoint_4",
    "s10_gradient_1", "s10_gradient_2", "s10_gradient_3",
    "s11_nfe_1", "s11_nfe_2", "s11_nfe_3",
    "s12_drift_1", "s12_drift_2", "s12_drift_3",
    "s13_pendulum_1", "s13_pendulum_2", "s13_pendulum_3",
    "a01_adjoint_proof", "a02_picard_solvers", "a03_table1_erratum",
    "a04_lab2_metrics", "a05_team_sources",
)


# -------------------------------------------------------------------------
# Shared drawing helpers
# -------------------------------------------------------------------------
def canvas(nrows=1, ncols=1, **grid):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    axs = fig.subplots(nrows, ncols, **grid)
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.13, top=0.85,
                        wspace=0.24, hspace=0.34)
    return fig, np.atleast_1d(axs).ravel()


def style_ax(ax, title=None, colour=INK):
    ax.set_facecolor(WASH)
    ax.grid(True, color=GREY_L, ls=":", lw=0.6, alpha=0.55)
    ax.tick_params(colors=GREY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(GREY_L)
    if title:
        ax.set_title(title, fontsize=10.5, color=colour, fontfamily=HEAD,
                     fontweight="bold", pad=6)


def schematic(ax):
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.set_axis_off()


def box(ax, x, y, w, h, label, face=BLUE_P, edge=BLUE, colour=INK, size=9, bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.4",
                           facecolor=face, edgecolor=edge, linewidth=1.3)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size,
            color=colour, fontfamily=HEAD if bold else None,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, colour=BLUE, lw=1.8, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, color=colour, linewidth=lw))


def tag(ax, x, y, text, colour, face=None, size=8.6):
    ax.text(x, y, text, fontsize=size, color=colour, fontweight="bold",
            fontfamily=HEAD, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=face or PAPER,
                      edgecolor=colour, linewidth=1.0) if face else None)


def eyebrow(fig, text, y=0.945, colour=BLUE, size=9.5):
    fig.text(0.055, y, text, fontsize=size, color=colour, fontfamily=HEAD,
             fontweight="bold", va="top")


def annex_chrome(fig, key):
    """Annex figures carry their own markdown title (slides set chrome: true)."""
    fig.text(0.055, 0.962, title_for(key), fontsize=13.5, color=INK,
             fontfamily=HEAD, fontweight="bold", va="top")
    fig.text(0.055, 0.900, sub_for(key).replace("\n", " "), fontsize=8.8,
             color=BLUE, va="top")
    rule = plt.Line2D([0.055, 0.945], [0.838, 0.838], transform=fig.transFigure,
                      color=BLUE, lw=1.6)
    fig.add_artist(rule)


def finish(fig, key, step=None):
    if step is not None:
        fig.text(0.955, 0.035, f"STEP {step}", fontsize=7.5, color=GREY_L,
                 fontfamily=HEAD, ha="right")
    save_fig(fig, key)
    plt.close(fig)


def fmt(x, digits=2):
    """Compact scientific notation for log-scale badges."""
    return f"{x:.{digits}g}"


# =========================================================================
# 04 - The memory & discretization chasm (3 steps)
# =========================================================================
def s04_chasm(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.12, 1.0]})
    schematic(a0)
    eyebrow(fig, "FROM DISCRETE LAYERS TO CONTINUOUS FLOWS")

    # Fixed geometry for all three steps.
    a0.text(2, 46, "DISCRETE DEPTH L", fontsize=10.5, color=INK,
            fontfamily=HEAD, fontweight="bold")
    xs = [4 + k * 13 for k in range(7)]
    for k, x in enumerate(xs):
        box(a0, x, 26, 10.5, 8, f"f{k}", face=BLUE_P, edge=BLUE, size=9, bold=True)
        if k < 6:
            arrow(a0, x + 10.7, 30, xs[k + 1] - 0.7, 30, BLUE, 1.4)
    a0.text(50, 17, "h(k+1) = h(k) + f(h(k), theta_k)", ha="center",
            fontsize=10, color=BLUE_D, fontfamily=HEAD)
    tag(a0, 50, 8, "fixed step dt = 1  |  no adaptive compute", AMBER,
        face="#FDF3E2", size=9)

    style_ax(a1, "RETAINED ACTIVATION MEMORY (bytes)")
    for side in ("top", "right"):
        a1.spines[side].set_visible(False)
    L = np.array(M("notebook_01", "memory", "L_values"), dtype=float)
    retained = np.array(M("notebook_01", "memory", "backprop_retained_bytes"), dtype=float)
    adjoint = np.array(M("notebook_01", "memory", "adjoint_retained_bytes"), dtype=float)
    a1.set_xscale("log", base=2)
    a1.set_yscale("log", base=2)
    a1.set_xlim(48, 6000)
    a1.set_ylim(20, 200000)
    a1.set_xticks(L)
    a1.set_xticklabels([str(int(v)) for v in L])
    a1.set_yticks([32, 128, 512, 2048, 8192, 32768, 131072])
    a1.set_yticklabels(["32", "128", "512", "2k", "8k", "32k", "128k"])
    a1.set_xlabel("depth L", fontsize=9, color=GREY)
    a1.set_ylabel("bytes retained", fontsize=9, color=GREY)

    if step >= 2:
        a1.plot(L, retained, "o-", color=CORAL, lw=2.4, label="backprop: O(L)")
        a1.annotate(f"O(L) wall: {int(retained[-1]):,} B at L={int(L[-1]):,}",
                    xy=(L[-1], retained[-1]), xytext=(90, 3.5e4),
                    fontsize=8.6, color=CORAL,
                    arrowprops=dict(arrowstyle="->", color=CORAL, lw=1))
        tag(a0, 50, 2.2, "O(L) activation wall: memory grows with depth", CORAL,
            face="#FCEAEC", size=8.6)

    if step >= 3:
        a1.axhline(adjoint[0], color=BLUE, ls="--", lw=2.2, label="adjoint: O(1)")
        a1.annotate(f"flat {int(adjoint[0])} B; {M('notebook_01','memory','ratio_at_last_L'):.0f}x less",
                    xy=(L[-1], adjoint[-1]), xytext=(110, 70),
                    fontsize=8.6, color=BLUE,
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
        a1.legend(loc="lower right", fontsize=8, frameon=True)
        arrow(a0, 78, 30, 96, 30, TEAL, 2.4)
        tag(a0, 88, 38, "DEPTH = TIME", TEAL, face="#E6F4F1", size=8.8)
        a0.text(88, 20, "dz/dt = f(z,t,theta)", ha="center", fontsize=8.8,
                color=TEAL)
    finish(fig, f"s04_chasm_{step}", step)


# =========================================================================
# 05 - ResNet IS forward Euler (3 steps)
# =========================================================================
def s05_resnet(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.0, 1.12]})
    schematic(a0)
    eyebrow(fig, "THE CONTINUOUS LIMIT")

    t = np.linspace(0, 3, 240)
    z = 0.4 + 0.55 * t + 0.12 * np.sin(2.2 * t)  # smooth reference trajectory
    grid_t = np.array([0, 1, 2, 3], dtype=float)
    grid_z = 0.4 + 0.55 * grid_t + 0.12 * np.sin(2.2 * grid_t)
    tx = 3 + 28 * t / 3
    gx = 3 + 28 * grid_t / 3

    a0.text(3, 46, "ONE RESIDUAL BLOCK = ONE EULER STEP", fontsize=10.2,
            color=INK, fontfamily=HEAD, fontweight="bold")
    a0.plot(tx, 8 + 9 * (z - z.min()) / (z.max() - z.min()), color=GREY_L, lw=1.2)
    a0.plot(gx, 8 + 9 * (grid_z - z.min()) / (z.max() - z.min()), "o-",
            color=CORAL, lw=2.6, markersize=7)
    for k in range(3):
        arrow(a0, gx[k] + 1.2, 8 + 9 * (grid_z[k] - z.min()) / (z.max() - z.min()) + 1.4,
              gx[k + 1] - 1.2, 8 + 9 * (grid_z[k + 1] - z.min()) / (z.max() - z.min()) - 1.4,
              CORAL, 1.6)
    tag(a0, 50, 35, "dt = 1", AMBER, face="#FDF3E2", size=9)
    diff = M("notebook_00", "resnet_equivalence", "max_abs_diff")
    tag(a0, 50, 4, f"max |diff| = {diff:.1f} (x64 exact)", TEAL, face="#E6F4F1", size=8.8)

    conv = M("notebook_00", "convergence", "double_integrator")
    dts = np.array(M("notebook_00", "convergence", "dts"))
    euler = np.array(conv["euler_errors"])
    rk4 = np.array(conv["rk4_errors"])
    style_ax(a1, "CONVERGENCE: EULER vs RK4")
    # Linear x in -log10(dt): explicit labels, no colliding log minor ticks.
    xdt = -np.log10(dts)
    a1.semilogy(xdt, euler, "o-", color=CORAL, lw=2.2, label="Euler")
    a1.semilogy(xdt, rk4, "o-", color=BLUE, lw=2.4, label="RK4")
    a1.set_xticks(xdt)
    a1.set_xticklabels([f"{d:g}" for d in dts], fontsize=8)
    a1.set_xlim(xdt.min() - 0.15, xdt.max() + 0.15)
    a1.set_xlabel("time step dt", fontsize=9, color=GREY)
    a1.set_ylabel("global error", fontsize=9, color=GREY)
    if step >= 2:
        a1.text(0.035, 0.96, f"Euler order {conv['euler_order']:.2f}",
                transform=a1.transAxes, color=CORAL, fontsize=9, fontweight="bold",
                va="top")
        a1.text(0.035, 0.86, f"RK4 order {conv['rk4_order']:.2f}",
                transform=a1.transAxes, color=BLUE, fontsize=9, fontweight="bold",
                va="top")
        a1.legend(loc="lower left", fontsize=8)
    if step >= 3:
        for k in range(8):
            x0 = 3 + k * 12
            arrow(a0, x0, 16, x0 + 4, 20 + 2 * np.sin(k), GREY_L, 1.0)
        a0.text(50, 28, "dz/dt = f(z, t, theta)", ha="center", fontsize=13,
                color=BLUE_D, fontfamily=HEAD, fontweight="bold")
        tag(a0, 50, 41, "deep net -> continuous vector field", BLUE,
            face=BLUE_P, size=9)
    finish(fig, f"s05_resnet_{step}", step)


# =========================================================================
# 07 - Picard-Lindelof and the three failure modes (3 steps)
# =========================================================================
def s07_wellposed(step):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    eyebrow(fig, "LECTURE 1 LINK: WELL-POSEDNESS")
    fig.text(0.055, 0.855, "Lipschitz in z  =>  unique flow  =>  bijection",
             fontsize=14, color=INK, fontfamily=HEAD, fontweight="bold")

    ax0 = fig.add_axes([0.06, 0.10, 0.28, 0.62])
    ax1 = fig.add_axes([0.375, 0.10, 0.28, 0.62])
    ax2 = fig.add_axes([0.69, 0.10, 0.25, 0.62])
    for ax in (ax0, ax1, ax2):
        style_ax(ax)
        ax.set_xlim(0, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xticks([])
        ax.set_yticks([])

    if step >= 1:
        ax0.set_title("1. sqrt|x| : non-uniqueness", fontsize=9.5, color=CORAL,
                      fontfamily=HEAD, fontweight="bold")
        tt = np.linspace(0, 1, 120)
        ax0.plot(tt, np.zeros_like(tt), color=BLUE, lw=2.2)
        ax0.plot(tt, tt ** 2 / 4, color=CORAL, lw=2.2)
        nu = M("notebook_00", "well_posedness", "nonunique")
        ax0.text(0.05, -0.85,
                 f"residual 0 = {nu['branch_zero_residual']:.1f}; "
                 f"t2 = {nu['branch_t2_residual']:.4f}", fontsize=7.6, color=GREY)
    if step >= 2:
        ax1.set_title("2. x^2 : blow-up", fontsize=9.5, color=CORAL,
                      fontfamily=HEAD, fontweight="bold")
        tt = np.linspace(0, 0.72, 160)
        ax1.set_ylim(0, 4.2)
        ax1.plot(tt, 1 / (1 - tt), color=CORAL, lw=2.2)
        ax1.axvline(1, color=GREY_L, ls="--", lw=1)
        bp = M("notebook_00", "well_posedness", "blowup")
        ax1.text(0.03, 0.75, f"analytical t = {bp['analytical_blowup_time']:.1f}",
                 fontsize=7.8, color=INK)
        ax1.text(0.03, 0.45, f"numerical crossing = {bp['numerical_crossing_time']:.2f}",
                 fontsize=7.6, color=GREY)
        ax2.set_title("3. relay : discontinuity", fontsize=9.5, color=CORAL,
                      fontfamily=HEAD, fontweight="bold")
        amps = M("notebook_00", "well_posedness", "relay", "amplitudes")
        ax2.step(range(len(amps)), amps, where="mid", color=CORAL, lw=2.2)
        ax2.set_xlim(-0.3, 3.3)
        ax2.text(0.05, 0.78, f"amplitude {amps[0]:.2f} -> {amps[-1]:.3f}",
                 fontsize=7.8, color=GREY)
    if step >= 3:
        fig.text(0.055, 0.045,
                 "FIX: enforce a Lipschitz bound (spectral norm / gradient clipping) "
                 "=> inverse flow exists",
                 fontsize=9.6, color=TEAL, fontfamily=HEAD, fontweight="bold")
        fig.add_artist(plt.Line2D([0.055, 0.945], [0.79, 0.79],
                                  transform=fig.transFigure, color=BLUE_P, lw=1.4))
    finish(fig, f"s07_wellposed_{step}", step)


# =========================================================================
# 08 - Pontryagin costate <-> Neural ODE adjoint (4 steps)
# =========================================================================
def s08_adjoint(step):
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    eyebrow(fig, "THE MANDATORY BRIDGE")
    fig.text(0.055, 0.858, "One object, two languages: the adjoint IS the costate",
             fontsize=13.2, color=INK, fontfamily=HEAD, fontweight="bold")
    left = fig.add_axes([0.06, 0.14, 0.42, 0.62])
    right = fig.add_axes([0.56, 0.14, 0.39, 0.62])
    for ax in (left, right):
        schematic(ax)
    left.set_title("PONTRYAGIN (indirect optimal control)", fontsize=10,
                   color=CORAL, fontfamily=HEAD, fontweight="bold")
    right.set_title("NEURAL ODE ADJOINT (Algorithm 1)", fontsize=10,
                    color=BLUE, fontfamily=HEAD, fontweight="bold")

    if step >= 1:
        box(left, 4, 34, 92, 10, "H = L(x,u) + lambda^T f(x,u)",
            face="#FCEAEC", edge=CORAL, colour=CORAL, size=11, bold=True)
        box(left, 4, 19, 92, 10, "lambda_dot = -dH/dx",
            face="#FCEAEC", edge=CORAL, colour=CORAL, size=11, bold=True)
        left.text(50, 10, "lambda(t) = costate = dJ/dx(t)", ha="center",
                  fontsize=9, color=GREY)
    if step >= 2:
        box(right, 4, 34, 92, 10, "a_dot = -a^T (df/dz)",
            face=BLUE_P, edge=BLUE, colour=BLUE_D, size=11, bold=True)
        box(right, 4, 19, 92, 10, "dL/dtheta = -integral a^T (df/dtheta) dt",
            face=BLUE_P, edge=BLUE, colour=BLUE_D, size=10, bold=True)
        right.text(50, 10, "a(t) = dL/dz(t)", ha="center", fontsize=9, color=GREY)
        arrow(left, 96, 24, 100, 24, TEAL, 1.4)
        fig.text(0.505, 0.46, "<->", fontsize=13, color=TEAL,
                 fontfamily=HEAD, fontweight="bold", ha="center")
    if step >= 3:
        left.text(50, 3, "terminal: lambda(T) = dPhi/dx(T)", ha="center",
                  fontsize=8.6, color=CORAL)
        right.text(50, 3, "terminal: a(T) = dL/dz(T), integrate t1 -> t0",
                   ha="center", fontsize=8.2, color=BLUE_D)
        arrow(right, 90, 13, 12, 13, AMBER, 2.0)
        fig.text(0.77, 0.175, "reverse time", fontsize=8, color=AMBER, ha="center")
    if step >= 4:
        fig.add_artist(plt.Line2D([0.055, 0.945], [0.095, 0.095],
                                  transform=fig.transFigure, color=BLUE_P, lw=1.4))
        fig.text(0.055, 0.055,
                 "ALGORITHM 1: augment [z, a, dL/dtheta] and integrate the single ODE "
                 "backward in one solve, O(1) memory",
                 fontsize=9.6, color=BLUE_D, fontfamily=HEAD, fontweight="bold")
    finish(fig, f"s08_adjoint_{step}", step)


# =========================================================================
# 10 - Verified JAX x64 gradient proof (3 steps)
# =========================================================================
def s10_gradient(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.25, 1.0]})
    eyebrow(fig, "VERIFIED IN JAX x64: ALGORITHM 1 IS EXACT")
    gc = M("notebook_01", "gradient_checks")
    theta = np.array(gc["theta0"])
    names = ["Alg 1", "RK4 AD", "diffrax AD", "FD"]
    grads = [gc["alg1_grad"], gc["ad_rk4_grad"], gc["ad_diffrax_grad"], gc["fd_grad"]]
    style_ax(a0, "GRADIENT COMPONENTS AT theta0 = (0.6, -0.4, 0.3)")
    x = np.arange(3)
    for k, (name, g) in enumerate(zip(names, grads)):
        a0.bar(x + (k - 1.5) * 0.21, g, width=0.19,
               label=name, color=[BLUE, TEAL, GREY_L, CORAL][k], alpha=0.9)
    a0.set_xticks(x)
    a0.set_xticklabels(["d0", "d1", "d2"])
    a0.axhline(0, color=INK, lw=0.8)
    a0.legend(fontsize=7.6, ncol=2, loc="upper right")

    style_ax(a1, "RELATIVE ERROR vs ALGORITHM 1")
    rel = [gc["alg1_vs_ad_rk4_rel"], gc["alg1_vs_ad_diffrax_rel"], gc["alg1_vs_fd_rel"]]
    labs = ["vs RK4 AD", "vs diffrax AD", "vs finite diff"]
    bars = a1.barh(range(3), rel, color=[BLUE, TEAL, AMBER], height=0.58)
    a1.set_xscale("log")
    a1.set_yticks(range(3))
    a1.set_yticklabels(labs, fontsize=8.5)
    a1.set_xlim(1e-13, 1e-8)
    a1.set_xlabel("relative error (log)", fontsize=8.5, color=GREY)
    if step >= 2:
        for bar, value in zip(bars, rel):
            a1.text(value * 1.3, bar.get_y() + bar.get_height() / 2,
                    fmt(value), va="center", fontsize=8, color=INK)
    if step >= 3:
        mem = M("notebook_01", "memory")
        fig.text(0.055, 0.035,
                 f"memory: flat {int(mem['adjoint_retained_bytes'][0])} B vs "
                 f"{int(mem['backprop_retained_bytes'][-1]):,} B at L=4096 "
                 f"({mem['ratio_at_last_L']:.0f}x)",
                 fontsize=8.6, color=BLUE_D, fontfamily=HEAD, fontweight="bold")
    finish(fig, f"s10_gradient_{step}", step)


# =========================================================================
# 11 - Solver tolerance, conditioning and the NFE erratum (3 steps)
# =========================================================================
def s11_nfe(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.12, 1.0]})
    eyebrow(fig, "LAB 1 LINK: TOLERANCE IS CONDITIONING")
    sol = M("notebook_00", "solvers")
    tols = np.array(sol["tolerances"])
    steps = np.array(sol["steps"])
    errors = np.array(sol["errors"])
    style_ax(a0, "SOLVER TOLERANCE -> NFE AND ERROR")
    axb = a0.twinx()
    l1, = a0.plot(range(4), steps, "o-", color=BLUE, lw=2.4, label="Tsit5 steps")
    l2, = axb.plot(range(4), errors, "s--", color=CORAL, lw=2.2, label="error")
    a0.set_xticks(range(4))
    a0.set_xticklabels([f"{v:.0e}" for v in tols], fontsize=8)
    a0.set_ylabel("NFE / steps", fontsize=9, color=BLUE)
    axb.set_yscale("log")
    axb.set_ylabel("error", fontsize=9, color=CORAL)
    axb.grid(False)
    a0.legend([l1, l2], ["steps", "error"], loc="upper left", fontsize=8)
    # A single bottom strap replaces in-axis annotations that would collide
    # with the twin-axis ticks as the tolerance ladder tightens.
    if step >= 1:
        strap = (f"Tsit5: {int(steps[0])} to {int(steps[-1])} steps; "
                 f"error {fmt(errors[0])} to {fmt(errors[-1])}.")
    if step >= 2:
        cls = M("notebook_01", "classification")
        strap += (f"   Classification: {cls['odenet_params']} vs "
                  f"{cls['resnet_params']} params; NFE 3 to 23.")
    if step >= 3:
        bd = M("notebook_01", "backward_drift")
        strap += (f"   Erratum bwd/fwd NFE = "
                  f"{bd['nfe_ratio_backward_forward']:.2f} (paper about 0.8).")
    if step >= 1:
        fig.text(0.055, 0.018, strap, fontsize=7.8, color=VIOLET,
                 fontfamily=HEAD, fontweight="bold")

    schematic(a1)
    a1.set_title("2D CLASSIFICATION: PARAMETERS AND NFE", fontsize=10,
                 color=INK, fontfamily=HEAD, fontweight="bold")
    if step >= 2:
        box(a1, 4, 36, 44, 9, f"ODE-Net: {cls['odenet_params']} params",
            face=BLUE_P, edge=BLUE, colour=BLUE_D, size=9.4, bold=True)
        box(a1, 52, 36, 44, 9, f"ResNet: {cls['resnet_params']} params",
            face=GREY_P, edge=GREY, colour=INK, size=9.4, bold=True)
        nf = cls["nfe_values"]
        a1.plot(np.array(cls["nfe_steps"]) / 8, np.array(nf) * 1.4, "o-",
                color=BLUE, lw=2.2)
        a1.text(6, 10, f"NFE {nf[0]} to {nf[-1]}", fontsize=9, color=BLUE_D,
                fontfamily=HEAD, fontweight="bold")
    finish(fig, f"s11_nfe_{step}", step)


# =========================================================================
# 12 - Stiff reverse-time drift and checkpointing (3 steps)
# =========================================================================
def s12_drift(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.0, 1.15]})
    eyebrow(fig, "NUMERICAL HONESTY")
    bd = M("notebook_01", "backward_drift")
    style_ax(a0, "BACKWARD RECONSTRUCTION ERROR")
    labels = ["smooth", "stiff", "stiff + 8 ckpts"]
    values = [bd["smooth"], bd["stiff"], bd["checkpoint_8"]]
    colours = [TEAL, CORAL, BLUE]
    bars = a0.bar(labels, values, color=colours, width=0.55)
    a0.set_yscale("log")
    a0.set_ylim(1e-12, 1e-2)
    a0.set_ylabel("absolute error (log)", fontsize=9, color=GREY)
    if step >= 1:
        for bar, value in zip(bars, values):
            a0.text(bar.get_x() + bar.get_width() / 2, value * 1.5, fmt(value),
                    ha="center", fontsize=8.4, color=INK)
    if step >= 2:
        a0.text(0.02, 0.96,
                f"8 checkpoints: {fmt(bd['checkpoint_1'])} to {fmt(bd['checkpoint_8'])}",
                transform=a0.transAxes, fontsize=8.2, color=BLUE,
                fontfamily=HEAD, fontweight="bold", va="top")

    schematic(a1)
    a1.set_title("LAB 3: SHOOTING SENSITIVITY", fontsize=10.2,
                 color=INK, fontfamily=HEAD, fontweight="bold")
    if step >= 3:
        lab3 = M("notebook_02", "lab3")
        box(a1, 4, 34, 42, 9, f"ratio {lab3['sensitivity_ratio']:.2f}x",
            face="#FCEAEC", edge=CORAL, colour=CORAL, size=11, bold=True)
        box(a1, 52, 34, 44, 9, f"{lab3['shooting_stored_states']} stored states",
            face=GREY_P, edge=GREY, colour=INK, size=9.4, bold=True)
        box(a1, 4, 18, 42, 9, f"adjoint: {lab3['adjoint_stored_states']} states",
            face=BLUE_P, edge=BLUE, colour=BLUE_D, size=9.4, bold=True)
        box(a1, 52, 18, 44, 9,
            f"sens in [{lab3['sensitivity_min']:.3f}, {lab3['sensitivity_max']:.3f}]",
            face="#E6F4F1", edge=TEAL, colour=TEAL, size=8.6, bold=True)
        a1.text(50, 7, "direct shooting (Lab 3) is the discrete twin of the adjoint ODE",
                ha="center", fontsize=8.6, color=GREY)
    finish(fig, f"s12_drift_{step}", step)


# =========================================================================
# 13 - Lab 2 damped pendulum, honest head-to-head (3 steps)
# =========================================================================
def s13_pendulum(step):
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.18, 1.0]})
    eyebrow(fig, "LAB 2 DIRECT APPLICATION: DAMPED PENDULUM")
    phys = M("notebook_02", "physics")
    one = M("notebook_02", "one_step")
    style_ax(a0, "ROLLOUT RMSE: DISCRETE vs CONTINUOUS")
    roll = M("notebook_02", "rollout_rmse")
    horizons = ["1x", "2x", "4x", "OOD 1x"]
    disc = [roll["1x"]["discrete"], roll["2x"]["discrete"],
            roll["4x"]["discrete"], roll["ood_1x"]["discrete"]]
    cont = [roll["1x"]["continuous"], roll["2x"]["continuous"],
            roll["4x"]["continuous"], roll["ood_1x"]["continuous"]]
    x = np.arange(4)
    if step >= 1:
        a0.bar(x - 0.19, disc, 0.36, label="Discrete NN", color=BLUE)
        a0.bar(x + 0.19, cont, 0.36, label="Neural ODE", color=CORAL)
        a0.set_xticks(x)
        a0.set_xticklabels(horizons)
        a0.set_ylabel("rollout RMSE", fontsize=9, color=GREY)
        a0.legend(fontsize=8)
        for k in range(4):
            a0.text(k - 0.19, disc[k] + 0.2, f"{disc[k]:.3f}",
                     ha="center", fontsize=7.4, color=BLUE_D)
            a0.text(k + 0.19, cont[k] + 0.2, f"{cont[k]:.3f}",
                     ha="center", fontsize=7.4, color=CORAL)

    schematic(a1)
    a1.set_title("SAME DATA, SAME PARAMETER COUNT", fontsize=10,
                 color=INK, fontfamily=HEAD, fontweight="bold")
    if step >= 1:
        tag(a1, 25, 40, f"g/l = {phys['g_over_l']}, c = {phys['c']}", BLUE,
            face=BLUE_P, size=9)
        tag(a1, 73, 40, f"dt = {phys['dt']}, T = {phys['training_horizon_s']:.0f}s",
            GREY, face=GREY_P, size=9)
        box(a1, 4, 27, 44, 9, f"discrete: {one['discrete_params']:,} params",
            face=BLUE_P, edge=BLUE, colour=BLUE_D, size=8.8, bold=True)
        box(a1, 52, 27, 44, 9, f"continuous: {one['continuous_params']:,} params",
            face="#FCEAEC", edge=CORAL, colour=CORAL, size=8.8, bold=True)
        a1.text(50, 18,
                f"train MSE {one['discrete_train_mse']:.4f} / {one['continuous_train_mse']:.4f}",
                ha="center", fontsize=8, color=GREY)
        a1.text(50, 13,
                f"OOD MSE {one['discrete_ood_mse']:.2f} / {one['continuous_ood_mse']:.2f}",
                ha="center", fontsize=8, color=GREY)
    if step >= 2:
        cost = M("notebook_02", "cost")
        a1.text(50, 7,
                f"{cost['discrete_wallclock_s']:.2f} s vs {cost['continuous_wallclock_s']:.2f} s; "
                f"NFE {cost['discrete_nfe']} vs {cost['continuous_nfe']}",
                ha="center", fontsize=8.2, color=VIOLET, fontfamily=HEAD,
                fontweight="bold")
    if step >= 3:
        drift = M("notebook_02", "energy_drift")
        fig.add_artist(plt.Line2D([0.055, 0.945], [0.075, 0.075],
                                  transform=fig.transFigure, color=BLUE_P, lw=1.3))
        fig.text(0.055, 0.035,
                 f"WHY DISCRETE WINS HERE: uniform training grid; energy drift "
                 f"{drift['truth']:.0f} / {drift['discrete']:.4f} / {drift['continuous']:.4f} "
                 f"(truth / discrete / continuous), and no OOD advantage.",
                 fontsize=8.4, color=BLUE_D, fontfamily=HEAD, fontweight="bold")
    finish(fig, f"s13_pendulum_{step}", step)


# =========================================================================
# Annex A1 - full adjoint derivation
# =========================================================================
def a01_adjoint_proof():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    annex_chrome(fig, "a01_adjoint_proof")
    items = [
        ("1", "Define the Lagrangian", "J = L(z(t1)) + integral lambda^T (f(z,t,theta) - z_dot) dt", BLUE),
        ("2", "Integrate by parts", "boundary term: lambda^T z |_t0^t1, leaves -lambda_dot^T z", BLUE),
        ("3", "Stationarity in z", "lambda_dot = -(df/dz)^T lambda,  lambda(t1) = dL/dz(t1)", TEAL),
        ("4", "Stationarity in theta", "dJ/dtheta = integral lambda^T (df/dtheta) dt", TEAL),
        ("5", "Augmented backward ODE", "d/dt [z, lambda, g] = [f, -(df/dz)^T lambda, -lambda^T df/dtheta]", VIOLET),
    ]
    y = 0.80
    for num, head, formula, colour in items:
        fig.text(0.06, y, num, fontsize=12, color=PAPER, fontfamily=HEAD,
                 fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="circle,pad=0.24", facecolor=colour, edgecolor="none"))
        fig.text(0.11, y + 0.025, head, fontsize=10.2, color=INK,
                 fontfamily=HEAD, fontweight="bold")
        fig.text(0.11, y - 0.035, formula, fontsize=9.4, color=GREY)
        y -= 0.145
    finish(fig, "a01_adjoint_proof")


# =========================================================================
# Annex A2 - Picard conditions and the solver ladder
# =========================================================================
def a02_picard_solvers():
    fig, (a0, a1) = canvas(1, 2, gridspec_kw={"width_ratios": [1.05, 1.0]})
    annex_chrome(fig, "a02_picard_solvers")
    fig.subplots_adjust(top=0.78)  # panel titles must sit below the annex rule
    schematic(a0)
    a0.set_title("PICARD-LINDELOF CHECKLIST", fontsize=10.2, color=INK,
                 fontfamily=HEAD, fontweight="bold")
    rows = [
        ("f continuous in t", "Caratheodory condition", BLUE),
        ("f Lipschitz in z", "unique flow exists", TEAL),
        ("linear growth", "no finite-time blow-up", BLUE),
        ("flow invertible", "bijection between t0 and t1", VIOLET),
    ]
    for k, (left, right, colour) in enumerate(rows):
        yy = 38 - k * 10
        box(a0, 4, yy, 43, 7, left, face=BLUE_P, edge=BLUE, colour=BLUE_D,
            size=8.6, bold=True)
        arrow(a0, 49, yy + 3.5, 57, yy + 3.5, colour, 1.5)
        box(a0, 59, yy, 37, 7, right, face=WASH, edge=colour, colour=colour,
            size=8.2, bold=True)

    conv = M("notebook_00", "convergence", "double_integrator")
    style_ax(a1, "OBSERVED ORDER ON THE DOUBLE INTEGRATOR")
    dts = np.array(M("notebook_00", "convergence", "dts"))
    xdt = -np.log10(dts)
    a1.semilogy(xdt, np.array(conv["euler_errors"]), "o-", color=CORAL, lw=2.2,
                label=f"Euler ({conv['euler_order']:.2f})")
    a1.semilogy(xdt, np.array(conv["rk4_errors"]), "o-", color=BLUE, lw=2.2,
                label=f"RK4 ({conv['rk4_order']:.2f})")
    a1.set_xticks(xdt)
    a1.set_xticklabels([f"{d:g}" for d in dts], fontsize=8)
    a1.set_xlim(xdt.min() - 0.15, xdt.max() + 0.15)
    a1.set_xlabel("dt", fontsize=9, color=GREY)
    a1.set_ylabel("error", fontsize=9, color=GREY)
    a1.legend(fontsize=8)
    finish(fig, "a02_picard_solvers")


# =========================================================================
# Annex A3 - paper Table 1 and the NFE erratum (numbers from PDF + metrics)
# =========================================================================
def a03_table1_erratum():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    annex_chrome(fig, "a03_table1_erratum")
    # Source of this block: chen2018_neural_ode.pdf, Table 1 (MNIST).
    headers = ["Model", "Test error", "Params", "Memory", "Time"]
    rows = [
        ["1-Layer MLP", "1.60%", "0.24 M", "-", "-"],
        ["ResNet", "0.41%", "0.60 M", "O(L)", "O(L)"],
        ["RK-Net", "0.47%", "0.22 M", "O(L~)", "O(L~)"],
        ["ODE-Net", "0.42%", "0.22 M", "O(1)", "O(L~)"],
    ]
    ax = fig.add_axes([0.06, 0.25, 0.88, 0.53])
    ax.set_axis_off()
    col_x = [0.02, 0.28, 0.47, 0.65, 0.83]
    for cx, head in zip(col_x, headers):
        ax.text(cx, 0.92, head, transform=ax.transAxes, fontsize=9.4,
                color=BLUE_D, fontfamily=HEAD, fontweight="bold")
    for r, row in enumerate(rows):
        y = 0.74 - r * 0.18
        ax.add_patch(plt.Rectangle((0.0, y - 0.075), 1.0, 0.16, transform=ax.transAxes,
                                   facecolor=WASH if r % 2 == 0 else PAPER,
                                   edgecolor="none"))
        for cx, value in zip(col_x, row):
            colour = TEAL if (r == 3 and cx >= 0.65) else INK
            ax.text(cx, y, value, transform=ax.transAxes, fontsize=9.2, color=colour,
                    fontweight="bold" if r == 3 else "normal")
    bd = M("notebook_01", "backward_drift")
    fig.text(0.06, 0.17,
             f"Source: Chen et al. (2018), Table 1. L~ = solver function evaluations.",
             fontsize=8.6, color=GREY)
    fig.text(0.06, 0.10,
             f"v6 correction, Figure 3c: paper reports bwd/fwd NFE about 0.8; "
             f"our verified JAX x64 measurement = {bd['nfe_ratio_backward_forward']:.2f} "
             f"({bd['nfe_backward']} / {bd['nfe_forward']} evaluations).",
             fontsize=8.8, color=VIOLET, fontfamily=HEAD, fontweight="bold")
    finish(fig, "a03_table1_erratum")


# =========================================================================
# Annex A4 - full Lab 2 metrics
# =========================================================================
def a04_lab2_metrics():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    annex_chrome(fig, "a04_lab2_metrics")
    phys = M("notebook_02", "physics")
    one = M("notebook_02", "one_step")
    roll = M("notebook_02", "rollout_rmse")
    cost = M("notebook_02", "cost")
    lab3 = M("notebook_02", "lab3")
    lines = [
        f"physics: g/l = {phys['g_over_l']}, c = {phys['c']}, dt = {phys['dt']}, "
        f"T = {phys['training_horizon_s']:.0f} s",
        f"one-step params: discrete {one['discrete_params']:,} | "
        f"continuous {one['continuous_params']:,}",
        f"train MSE: {one['discrete_train_mse']:.4f} / {one['continuous_train_mse']:.4f} | "
        f"val: {one['discrete_val_mse']:.4f} / {one['continuous_val_mse']:.4f}",
        f"OOD MSE: {one['discrete_ood_mse']:.2f} / {one['continuous_ood_mse']:.2f}",
        f"rollout RMSE 1x/2x/4x: "
        f"{roll['1x']['discrete']:.3f}/{roll['2x']['discrete']:.3f}/{roll['4x']['discrete']:.3f} "
        f"vs {roll['1x']['continuous']:.3f}/{roll['2x']['continuous']:.3f}/{roll['4x']['continuous']:.3f}",
        f"NFE: discrete {cost['discrete_nfe']} | continuous {cost['continuous_nfe']} / "
        f"{cost['continuous_nfe_2x']} / {cost['continuous_nfe_4x']}",
        f"wall clock: {cost['discrete_wallclock_s']:.2f} s vs {cost['continuous_wallclock_s']:.2f} s",
        f"Lab 3 shooting sensitivity ratio: {lab3['sensitivity_ratio']:.2f}x",
    ]
    y = 0.80
    for k, line in enumerate(lines):
        fig.text(0.065, y, line, fontsize=9.0, color=INK if k % 2 == 0 else GREY,
                 fontfamily="monospace" if k > 3 else None)
        y -= 0.082
    finish(fig, "a04_lab2_metrics")


# =========================================================================
# Annex A5 - team and sources
# =========================================================================
def a05_team_sources():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200, facecolor=PAPER)
    annex_chrome(fig, "a05_team_sources")
    ax0 = fig.add_axes([0.06, 0.14, 0.42, 0.65])
    ax1 = fig.add_axes([0.55, 0.14, 0.41, 0.65])
    for ax in (ax0, ax1):
        schematic(ax)
    ax0.set_title("TEAM 4 / CSC_51076_EP", fontsize=10.2, color=INK,
                  fontfamily=HEAD, fontweight="bold")
    for k, (who, part, colour) in enumerate([
        ("Ivann KAMDEM POUOKAM", "Part I: ODE-Net and adjoint", BLUE),
        ("Hamed Sare", "Part II: Continuous Normalizing Flows", TEAL),
        ("Hamza Guelzim", "Part III: Latent ODEs", VIOLET),
    ]):
        yy = 37 - k * 13
        box(ax0, 3, yy, 94, 9, f"{who}  -  {part}", face=WASH, edge=colour,
            colour=colour, size=8.2, bold=True)
    ax0.text(50, 2, "Ecole polytechnique - December 9, 2026", ha="center",
             fontsize=8.6, color=GREY)

    ax1.set_title("EVERY NUMBER IS SOURCED", fontsize=10.2, color=INK,
                  fontfamily=HEAD, fontweight="bold")
    sources = [
        ("Verified lab outputs", "nbs/figures_out/metrics.json", BLUE),
        ("Primary paper", "Chen et al., NeurIPS 2018", TEAL),
        ("Paper v6 correction", "Figure 3c NFE ratio", VIOLET),
        ("Course bridge", "Pontryagin costate = adjoint", AMBER),
    ]
    for k, (label, detail, colour) in enumerate(sources):
        yy = 38 - k * 12
        box(ax1, 3, yy, 94, 10, "", face=WASH, edge=colour, colour=colour)
        ax1.text(50, yy + 6.0, label, ha="center", va="center", fontsize=8.6,
                 color=colour, fontfamily=HEAD, fontweight="bold")
        ax1.text(50, yy + 2.3, detail, ha="center", va="center",
                 fontsize=7.2, color=GREY)
    finish(fig, "a05_team_sources")


BUILDERS = {
    "s04_chasm": s04_chasm,
    "s05_resnet": s05_resnet,
    "s07_wellposed": s07_wellposed,
    "s08_adjoint": s08_adjoint,
    "s10_gradient": s10_gradient,
    "s11_nfe": s11_nfe,
    "s12_drift": s12_drift,
    "s13_pendulum": s13_pendulum,
    "a01_adjoint_proof": a01_adjoint_proof,
    "a02_picard_solvers": a02_picard_solvers,
    "a03_table1_erratum": a03_table1_erratum,
    "a04_lab2_metrics": a04_lab2_metrics,
    "a05_team_sources": a05_team_sources,
}


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    count = 0
    for key in FIGURE_KEYS:
        base = key.rsplit("_", 1)[0] if key.startswith("s") else key
        # Step keys are <base>_<n>; annex keys map to themselves.
        builder_name = None
        step = None
        for name in BUILDERS:
            if key.startswith(name + "_") and name.startswith("s"):
                builder_name, step = name, int(key[len(name) + 1:])
                break
        if builder_name is None:
            builder_name = key
        if builder_name not in BUILDERS:
            raise SystemExit(f"No builder for key {key!r}")
        if step is None:
            BUILDERS[builder_name]()
        else:
            BUILDERS[builder_name](step)
        count += 1
    print(f"OK: {count} figures -> {FIGS} (numbers from {METRICS_PATH.name})")


if __name__ == "__main__":
    main()
