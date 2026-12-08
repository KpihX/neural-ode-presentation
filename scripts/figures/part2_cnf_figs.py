"""Part II (Hamed Sare): Continuous Normalizing Flows.

Progressive step PNGs (9.16 x 4.20 in @ 200 DPI) and one looping MP4 for the
CNF slides. Every number is read from ../nbs/figures_out/metrics.json
(sections notebook_03a, notebook_03b, notebook_03c); densities, samples and the
transport movie are recomputed in NumPy from the trained parameters saved by
notebook 03b (03_params_cnf_M64.npz, 03_params_nf_K64.npz, 03_train_logs.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: E402
    AMBER,
    BLUE,
    BLUE_D,
    BLUE_P,
    CORAL,
    GREY,
    GREY_L,
    GREY_P,
    INK,
    PAPER,
    ROOT,
    TEAL,
    WASH,
    save_fig,
)

FIG_W, FIG_H = 9.16, 4.20
NBS_OUT = ROOT.parent / "nbs" / "figures_out"
TEAL_P, CORAL_P, AMBER_P = "#E6F5F3", "#FCE8EA", "#FDF4E6"
LIM = 3.2

# Keep in sync with the literal FIGURE_KEYS registry in neural_ode_figs.py (check_keys reads it).
FIGURE_KEYS_PART2 = (
    "s16b_det_1", "s16b_det_2", "s16b_det_3",
    "s16c_thm_1", "s16c_thm_2", "s16c_thm_3",
    "s16d_code_1", "s16d_code_2", "s16d_code_3",
    "s16e_costate_1", "s16e_costate_2", "s16e_costate_3",
    "s16f_moons_1", "s16f_moons_2", "s16f_moons_3",
    "s16h_width_1", "s16h_width_2", "s16h_width_3",
    "s16i_cost_1", "s16i_cost_2", "s16i_cost_3",
    "s16j_kin_1", "s16j_kin_2", "s16j_kin_3",
    "a06_cnf_checks",
)


# =========================================================================
# Trained models, re-evaluated in NumPy (fixed-step RK4)
# =========================================================================
def load_params(name: str) -> dict:
    d = np.load(NBS_OUT / name)
    return {k: np.asarray(d[k], dtype=float) for k in d.files}


def train_logs() -> dict:
    return json.loads((NBS_OUT / "03_train_logs.json").read_text(encoding="utf-8"))


def _gate(p: dict, t: float) -> np.ndarray:
    h = np.tanh(t * p["g1"][0] + p["gb1"])
    return 1.0 / (1.0 + np.exp(-(h @ p["g2"] + p["gb2"])))


def _cnf_rhs(p: dict, t: float, z: np.ndarray):
    g = _gate(p, t)
    h = np.tanh(z @ p["w"].T + p["b"])
    dz = (g * h) @ p["u"]
    tr = ((g * (1 - h ** 2)) * np.sum(p["u"] * p["w"], axis=1)).sum(axis=1)
    return dz, -tr


def _rk4(p: dict, z: np.ndarray, t0: float, t1: float, n: int, save=None):
    ell = np.zeros(len(z))
    dt = (t1 - t0) / n
    out = [(t0, z.copy(), ell.copy())] if save else None
    t = t0
    for k in range(n):
        k1 = _cnf_rhs(p, t, z)
        k2 = _cnf_rhs(p, t + dt / 2, z + dt / 2 * k1[0])
        k3 = _cnf_rhs(p, t + dt / 2, z + dt / 2 * k2[0])
        k4 = _cnf_rhs(p, t + dt, z + dt * k3[0])
        z = z + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        ell = ell + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        t += dt
        if save:
            out.append((t, z.copy(), ell.copy()))
    return out if save else (z, ell)


def _base_logp(z: np.ndarray) -> np.ndarray:
    return -0.5 * np.sum(z ** 2, axis=1) - np.log(2 * np.pi)


def cnf_density(p: dict, pts: np.ndarray, T: float = 1.0, n: int = 80) -> np.ndarray:
    """p_T on points: integrate backward from T to 0, log q = log p0(z0) - int tr."""
    if T <= 0:
        return np.exp(_base_logp(pts))
    z0, delta = _rk4(p, pts, T, 0.0, max(8, int(n * T)))
    return np.exp(_base_logp(z0) - delta)


def nf_density(p: dict, x: np.ndarray) -> np.ndarray:
    z, total = x.copy(), np.zeros(len(x))
    for u, w, b in zip(p["u"], p["w"], p["b"]):
        wu = w @ u
        u_hat = u + (-1 + np.log1p(np.exp(wu)) - wu) * w / (w @ w)
        h = np.tanh(z @ w + b)
        total += np.log(np.abs(1 + (1 - h ** 2) * (w @ u_hat)) + 1e-12)
        z = z + h[:, None] * u_hat
    return np.exp(_base_logp(z) + total)


def two_moons(n: int, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    up = np.stack([np.cos(t), np.sin(t)], 1)
    lo = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
    x = np.where((np.arange(n) < n // 2)[:, None], up, lo) + 0.05 * rng.normal(size=(n, 2))
    return (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])


def grid(n: int = 160, lim: float = LIM):
    g = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(g, g)
    return X, Y, np.stack([X.ravel(), Y.ravel()], 1)


# =========================================================================
# Drawing helpers
# =========================================================================
def _card(ax, x, y, w, h, *, fc=WASH, ec=BLUE, lw=1.5, r=0.03):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.012,rounding_size={r}",
                                         facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes))


def _panel(fig, rect, title, lines, *, fc, ec, title_col=None, fs=9.6, dy=None, y0=0.70):
    ax = fig.add_axes(rect)
    ax.axis("off")
    _card(ax, 0.01, 0.02, 0.98, 0.96, fc=fc, ec=ec, lw=1.6, r=0.04)
    ax.text(0.05, 0.86, title, fontsize=10.3, fontweight="bold", color=title_col or ec, transform=ax.transAxes)
    dy = dy or (y0 - 0.08) / max(len(lines) - 1, 1)
    for i, ln in enumerate(lines):
        txt, kw = (ln, {}) if isinstance(ln, str) else ln
        ax.text(kw.get("x", 0.06), y0 - i * dy, txt, fontsize=kw.get("fs", fs), color=kw.get("col", INK),
                fontweight=kw.get("fw", "normal"), ha=kw.get("ha", "left"), va="center", transform=ax.transAxes)
    return ax


def _ghost(fig, rect, text):
    ax = fig.add_axes(rect)
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color=GREY_L, fontweight="bold",
            transform=ax.transAxes)


def _square(ax, title=None, col=BLUE_D):
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GREY_P)
    if title:
        ax.set_title(title, fontsize=9.6, fontweight="bold", color=col, pad=4)


def _axes_style(ax, title):
    ax.set_title(title, fontsize=10.0, fontweight="bold", color=BLUE_D, pad=6)
    ax.grid(True, ls=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


# =========================================================================
# S16b : the determinant wall
# =========================================================================
def build_s16b_det(m: dict) -> None:
    dvt = m["notebook_03c"]["det_vs_trace"]
    rng = np.random.default_rng(0)
    g0 = rng.normal(size=(1500, 2))
    xm = two_moons(1500)
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        a1 = fig.add_axes([0.02, 0.43, 0.2, 0.47])
        a1.scatter(g0[:, 0], g0[:, 1], s=1.2, c=BLUE, alpha=0.55)
        _square(a1, r"$z_0 \sim \mathcal{N}(0, I)$")
        a2 = fig.add_axes([0.32, 0.43, 0.2, 0.47])
        a2.scatter(xm[:, 0], xm[:, 1], s=1.2, c=TEAL, alpha=0.6)
        _square(a2, r"$x = g(z_0)$", TEAL)
        ar = fig.add_axes([0.22, 0.55, 0.1, 0.2])
        ar.axis("off")
        ar.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), arrowprops=dict(arrowstyle="-|>", lw=2, color=BLUE_D))
        ar.text(0.5, 0.9, r"$g_K \circ \cdots \circ g_1$", ha="center", fontsize=9.5, color=BLUE_D)
        _panel(fig, [0.01, 0.03, 0.52, 0.33], "1. Discrete change of variables",
               [(r"$\log p(x) = \log p_0(z_0) - \sum_k \log\left|\det \partial g_k / \partial z\right|$", {"fs": 11}),
                (r"a dense $D \times D$ Jacobian determinant costs $\mathcal{O}(D^3)$ per layer", {"fs": 8.8, "col": CORAL})],
               fc=CORAL_P, ec=CORAL, y0=0.55, dy=0.32)
        if step >= 2:
            _panel(fig, [0.56, 0.52, 0.43, 0.46], "2. Workaround: planar layers",
                   [r"$g(z) = z + u\,\tanh(w^\top z + b)$   (rank one)",
                    r"$\det = 1 + \tanh'(w^\top z + b)\; u^\top w$",
                    ("cheap, but one hidden unit per layer: a width-$M$", {"fs": 8.8}),
                    (r"layer costs $\mathcal{O}(M^3)$, so planar flows go deep", {"fs": 8.8})],
                   fc=AMBER_P, ec=AMBER, title_col="#B5761A", y0=0.66, dy=0.16)
        else:
            _ghost(fig, [0.56, 0.52, 0.43, 0.46], "Exact density = invertible map\n+ a Jacobian determinant\nat every layer.")
        if step >= 3:
            ax = fig.add_axes([0.63, 0.1, 0.34, 0.33])
            W = np.array(dvt["widths"])
            ax.loglog(W, np.array(dvt["logdet_s"]) * 1e3, "o-", color=CORAL, lw=2, ms=4, label="width-$M$ layer: log det")
            ax.loglog(W, np.array(dvt["trace_s"]) * 1e3, "s-", color=TEAL, lw=2, ms=4, label="CNF: trace (Eq. 9-10)")
            ax.set_xlabel("width $M$ (batch 256, jitted)", fontsize=8)
            ax.set_ylabel("ms / evaluation", fontsize=8)
            ax.legend(fontsize=7, loc="upper left", frameon=False)
            ax.text(W[-1], min(dvt["trace_s"]) * 1e3 * 0.9, f"{dvt['ratio_at_256']:,.0f}x slower at M = 256",
                    ha="right", va="top", fontsize=8, color=CORAL, fontweight="bold")
            ax.set_ylim(min(dvt["trace_s"]) * 1e3 * 0.15, max(dvt["logdet_s"]) * 1e3 * 3)
            _axes_style(ax, "Measured cost (notebook 03c)")
        save_fig(fig, f"s16b_det_{step}")


# =========================================================================
# S16c : Theorem 1
# =========================================================================
def build_s16c_thm(m: dict) -> None:
    a = m["notebook_03a"]
    lin = a["theorem1_linear"]
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 0.35, (450, 2)) + np.array([0.6, 0.5])
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        ax = fig.add_axes([0.02, 0.2, 0.42, 0.72])
        gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 13), np.linspace(-2.4, 2.4, 13))
        ax.quiver(gx, gy, gx, gy, color=GREY_P, width=0.004, scale=40)
        for t, c in ((0.0, BLUE), (0.5, AMBER), (1.0, CORAL)):
            q = pts * np.exp(t)
            ax.scatter(q[:, 0], q[:, 1], s=2.5, color=c, alpha=0.6, label=f"$t = {t:.1f}$")
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=8, loc="lower right", markerscale=4)
        ax.set_title(r"$f(z) = z$: particles spread, $\mathrm{tr}\,\partial f/\partial z = 2$", fontsize=9.6,
                     fontweight="bold", color=BLUE_D)
        bx = fig.add_axes([0.03, 0.02, 0.4, 0.13])
        bx.axis("off")
        _card(bx, 0.0, 0.05, 1.0, 0.9, fc=WASH, ec=GREY_L, lw=1.0, r=0.1)
        bx.text(0.5, 0.5, r"same mass, more area $\Rightarrow$ $\log p_t = \log p_0 - 2t$", ha="center",
                va="center", fontsize=9.5, color=INK, transform=bx.transAxes)
        if step >= 2:
            _panel(fig, [0.48, 0.52, 0.51, 0.46], "2. Theorem 1 (instantaneous change of variables)",
                   [(r"$\dfrac{\partial \log p(z(t))}{\partial t} = -\,\mathrm{tr}\!\left(\dfrac{\partial f}{\partial z(t)}\right)$", {"fs": 13}),
                    (r"why: $\log\det(I + \varepsilon A) = \varepsilon\,\mathrm{tr}A + \mathcal{O}(\varepsilon^2)$"
                     f"  (fitted slope {a['jacobi_slope']:.2f})", {"fs": 8.8}),
                    (f"checked on $\\dot z = Az$: log p exact to {lin['max_logp_error']:.0e}", {"fs": 8.8, "col": TEAL, "fw": "bold"})],
                   fc=TEAL_P, ec=TEAL, y0=0.58, dy=0.22)
        else:
            _ghost(fig, [0.48, 0.52, 0.51, 0.46], "Planar layers become a flow\n$dz/dt = f(z, t)$:\nhow does $\\log p$ evolve?")
        if step >= 3:
            _panel(fig, [0.48, 0.03, 0.51, 0.45], "3. What the trace buys",
                   [r"planar CNF: $f = \sum_{n=1}^{M} \sigma_n(t)\, u_n \tanh(w_n^\top z + b_n)$",
                    r"$\mathrm{tr} = \sum_n \sigma_n(t)\,(1 - \tanh^2)\, u_n^\top w_n$: $\mathcal{O}(MD)$, linear in width",
                    r"$f$ need not be invertible: Picard $\Rightarrow$ non-crossing paths",
                    f"nonlinear field: density still integrates to {a['mass_conservation']['integral']:.6f}"],
                   fc=BLUE_P, ec=BLUE, fs=8.8, y0=0.68, dy=0.17)
        save_fig(fig, f"s16c_thm_{step}")


# =========================================================================
# S16d : from theorem to code
# =========================================================================
def _timeline(fig, rect, backward: bool, col, label):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.08, 0.92], [0.4, 0.4], color=GREY_L, lw=2)
    for x, lab in ((0.08, r"$t = 0$ noise"), (0.92, r"$t = 1$ data")):
        ax.plot(x, 0.4, "o", color=BLUE_D, ms=6)
        ax.text(x, 0.05, lab, ha="center", fontsize=8.5, color=BLUE_D)
    s, e = (0.88, 0.12) if backward else (0.12, 0.88)
    ax.annotate("", xy=(e, 0.72), xytext=(s, 0.72), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=col))
    ax.text(0.5, 0.92, label, ha="center", fontsize=8.5, color=col, fontweight="bold")


def build_s16d_code(m: dict) -> None:
    logs = train_logs()
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        _panel(fig, [0.01, 0.5, 0.48, 0.48], "1. Density (training): data to noise",
               [r"start at $(x, 0)$ at $t = 1$, integrate backward to $t = 0$",
                r"get $z(0)$ and $\Delta = \int_0^1 \mathrm{tr}(\partial f/\partial z)\, dt$",
                (r"$\log q(x) = \log p_0(z(0)) - \Delta$", {"fs": 11.5}),
                ("diffrax Dopri5 + BacksolveAdjoint (Algorithm 1)", {"fs": 8.3, "col": GREY})],
               fc=TEAL_P, ec=TEAL, fs=9.2, y0=0.68, dy=0.17)
        _timeline(fig, [0.02, 0.32, 0.46, 0.16], True, TEAL, "backward, adjoint gradients")
        if step >= 2:
            _panel(fig, [0.51, 0.5, 0.48, 0.48], "2. Sampling: noise to data",
                   [r"draw $z(0) \sim \mathcal{N}(0, I)$, integrate forward to $t = 1$",
                    r"positions and $\log p_t$ at any intermediate time",
                    ("same network, same cost: no inverse to derive", {"fs": 9.6}),
                    ("a discrete planar flow has no closed-form inverse", {"fs": 8.3, "col": GREY})],
                   fc=BLUE_P, ec=BLUE, fs=9.2, y0=0.68, dy=0.17)
            _timeline(fig, [0.52, 0.32, 0.46, 0.16], False, BLUE, "forward, no gradient")
        else:
            _ghost(fig, [0.51, 0.35, 0.48, 0.6], "One augmented ODE on $[z, \\log p]$,\nsolved in either direction.")
        if step >= 3:
            pr = m["notebook_03b"]["protocol"]
            _panel(fig, [0.01, 0.02, 0.48, 0.27], "3. Training: maximum likelihood",
                   [rf"loss $= -\frac{{1}}{{{pr['batch']}}}\sum_i \log q(x_i)$ on fresh two-moons batches",
                    rf"Adam, lr $10^{{-2}}$, {pr['iters']:,} steps, seed {pr['seed']}, JAX x64"],
                   fc=CORAL_P, ec=CORAL, fs=9.0, y0=0.52, dy=0.3)
            ax = fig.add_axes([0.58, 0.08, 0.39, 0.2])
            for key, col, lab in (("nf_K64", CORAL, "planar flow, K = 64"), ("cnf_M64", TEAL, "CNF, M = 64")):
                ax.plot([e["iter"] for e in logs[key]], [e["test_nll"] for e in logs[key]], color=col, lw=1.8, label=lab)
            ax.set_ylim(1.0, 3.0)
            ax.set_ylabel("test NLL", fontsize=8)
            ax.legend(fontsize=7, loc="upper right", frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7)
        save_fig(fig, f"s16d_code_{step}")


# =========================================================================
# S16e : course bridge, the costate
# =========================================================================
def build_s16e_costate(m: dict) -> None:
    c = m["notebook_03c"]
    cs = c["costate"]
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        _panel(fig, [0.01, 0.5, 0.48, 0.48], "1. Training a CNF = optimal control",
               [r"state  $s = (z, \ell)$,  $\ell$ = log-density change",
                r"dynamics  $\dot s = F(s, t, \theta) = (f,\; -\mathrm{tr}\,\partial_z f)$",
                r"control  $\theta$  (gates $\sigma_n(t)$ make it time-varying)",
                r"terminal cost  $\Phi = \frac{1}{2}\|z(0)\|^2 + \ell(0) + c = -\log q(x)$"],
               fc=CORAL_P, ec=CORAL, fs=9.4, y0=0.68, dy=0.17)
        if step >= 2:
            _panel(fig, [0.51, 0.5, 0.48, 0.48], "2. Pontryagin costate = adjoint",
                   [r"$H = a^\top F$,  $\dot s = \partial H/\partial a$,  $\dot a = -\partial H/\partial s$",
                    r"$\partial F/\partial \ell = 0 \;\Rightarrow\; a_\ell \equiv 1$",
                    r"$\dot a_z = -(\partial f/\partial z)^\top a_z + \nabla_z\, \mathrm{tr}(\partial f/\partial z)$",
                    r"$dJ/d\theta = -\int_0^1 \partial H/\partial\theta\; dt$"],
                   fc=TEAL_P, ec=TEAL, fs=9.4, y0=0.68, dy=0.17)
        else:
            _ghost(fig, [0.51, 0.5, 0.48, 0.48], "Transport the Gaussian onto the data\nat minimum terminal cost:\nthe course's problem, learned dynamics.")
        if step >= 3:
            _panel(fig, [0.01, 0.03, 0.98, 0.42], "3. Checked on our trained CNF (notebook 03c, JAX x64)",
                   [(f"costate of log p:  max |a_l(t) - 1| = {cs['max_abs_a_ell_minus_1']:.1e}  over {cs['rk4_steps']} RK4 steps x {cs['batch']} points", {"fs": 9.6}),
                    (f"costate of z:  mean ||a_z|| grows from {cs['a_z_norm_noise']:.2f} at the noise end to {cs['a_z_norm_data']:.2f} at the data end", {"fs": 9.6}),
                    (f"adjoint (BacksolveAdjoint) vs backprop through the solver:  relative error {c['adjoint_vs_backprop_rel_error']:.1e}", {"fs": 9.6, "col": TEAL, "fw": "bold"}),
                    ("Liouville PDE on a grid: cells grow as n^D (the dynamic-programming curse) vs one ODE of size D + 1 per particle", {"fs": 8.6, "col": GREY})],
                   fc=BLUE_P, ec=BLUE, y0=0.66, dy=0.17)
        save_fig(fig, f"s16e_costate_{step}")


# =========================================================================
# S16f : two moons
# =========================================================================
def build_s16f_moons(m: dict) -> None:
    b = m["notebook_03b"]
    p_cnf, p_nf = load_params("03_params_cnf_M64.npz"), load_params("03_params_nf_K64.npz")
    X, Y, pts = grid()
    d_nf = nf_density(p_nf, pts).reshape(X.shape)
    d_cnf = cnf_density(p_cnf, pts).reshape(X.shape)
    xd = two_moons(2000)
    rng = np.random.default_rng(3)
    traj = _rk4(p_cnf, rng.normal(size=(2000, 2)), 0.0, 1.0, 100, save=True)
    snaps = [traj[k] for k in (0, 20, 40, 60, 80, 100)]
    col = snaps[-1][1][:, 0]
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        a = fig.add_axes([0.01, 0.37, 0.24, 0.56])
        a.scatter(xd[:, 0], xd[:, 1], s=0.6, c=INK)
        _square(a, "Data (two moons)")
        a = fig.add_axes([0.26, 0.37, 0.24, 0.56])
        a.pcolormesh(X, Y, d_nf, shading="auto", cmap="viridis")
        _square(a, "Planar flow, K = 64", CORAL)
        if step >= 2:
            a = fig.add_axes([0.51, 0.37, 0.24, 0.56])
            a.pcolormesh(X, Y, d_cnf, shading="auto", cmap="viridis")
            _square(a, "CNF, M = 64", TEAL)
            _panel(fig, [0.77, 0.37, 0.22, 0.56], "Test NLL (nats)",
                   [(f"{b['nf_K64']['test_nll']:.2f}", {"fs": 20, "col": CORAL, "fw": "bold", "x": 0.5, "ha": "center"}),
                    ("planar flow", {"fs": 8.5, "x": 0.5, "ha": "center"}),
                    (f"{b['cnf_M64']['test_nll']:.2f}", {"fs": 20, "col": TEAL, "fw": "bold", "x": 0.5, "ha": "center"}),
                    ("CNF", {"fs": 8.5, "x": 0.5, "ha": "center"})],
                   fc=TEAL_P, ec=TEAL, y0=0.66, dy=0.17)
        if step >= 3:
            for i, (t, z, _) in enumerate(snaps):
                ax = fig.add_axes([0.01 + i * 0.165, 0.02, 0.15, 0.3])
                ax.scatter(z[:, 0], z[:, 1], s=0.3, c=col, cmap="coolwarm")
                _square(ax)
                ax.text(0, -2.85, f"$t = {t:.1f}$", ha="center", fontsize=8.5, color=BLUE_D)
        save_fig(fig, f"s16f_moons_{step}")


# =========================================================================
# S16h : width versus depth
# =========================================================================
def build_s16h_width(m: dict) -> None:
    wd = m["notebook_03c"]["width_vs_depth"]
    B = sorted(int(k) for k in wd)
    nf = [wd[str(k)]["nf_test_nll"] for k in B]
    cnf = [wd[str(k)]["cnf_test_nll"] for k in B]
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        ax = fig.add_axes([0.08, 0.16, 0.46, 0.72])
        ax.plot(B, nf, "o-", color=CORAL, lw=2.2, ms=6, label="planar flow: K layers x 1 unit")
        for x, y in zip(B, nf):
            ax.text(x, y + 0.07, f"{y:.2f}", ha="center", fontsize=8, color=CORAL, fontweight="bold")
        if step >= 2:
            ax.plot(B, cnf, "s-", color=TEAL, lw=2.2, ms=6, label="CNF: 1 ODE x M units")
            for x, y in zip(B, cnf):
                ax.text(x / 1.12, y - 0.1, f"{y:.2f}", ha="right", fontsize=8, color=TEAL, fontweight="bold")
        ax.set_xscale("log", base=2)
        ax.set_xticks(B)
        ax.set_xticklabels([str(k) for k in B])
        ax.set_xlim(1.5, 90)
        ax.set_ylim(1.0, 2.7)
        ax.set_xlabel("planar budget: K (layers) or M (units)", fontsize=9)
        ax.set_ylabel("test NLL (nats, lower is better)", fontsize=9)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
        _axes_style(ax, "Same planar budget, two ways to spend it")
        if step >= 2:
            gaps = [n - c for n, c in zip(nf, cnf)]
            _panel(fig, [0.58, 0.5, 0.41, 0.42], "Reading",
                   [f"the CNF is lower at every budget (gap {min(gaps):.2f} to {max(gaps):.2f} nats)",
                    "width inside one ODE is easier to train than depth",
                    ("one seed, same optimizer and 2,000 steps per model", {"col": GREY, "fs": 8.3})],
                   fc=TEAL_P, ec=TEAL, fs=8.8, y0=0.62, dy=0.22)
        else:
            _ghost(fig, [0.58, 0.5, 0.41, 0.42], "Paper, Fig. 4d: a CNF can grow\nin width; a planar flow only\nin depth.")
        if step >= 3:
            rows = [("budget", "planar flow", "CNF")] + [
                (str(k), f"{wd[str(k)]['nf_time_s']:.0f} s", f"{wd[str(k)]['cnf_time_s']:.0f} s") for k in B]
            ax_t = fig.add_axes([0.58, 0.04, 0.41, 0.42])
            ax_t.axis("off")
            ax_t.text(0.02, 0.93, "Training time (same 2,000 steps)", fontsize=9.8, fontweight="bold", color=BLUE_D,
                      transform=ax_t.transAxes)
            for i, row in enumerate(rows):
                y = 0.76 - i * 0.15
                if i == 0:
                    _card(ax_t, 0.0, y - 0.06, 1.0, 0.12, fc=BLUE_P, ec=BLUE, lw=1.0, r=0.02)
                for j, (txt, x) in enumerate(zip(row, (0.05, 0.45, 0.8))):
                    ax_t.text(x, y, txt, fontsize=8.6, fontweight="bold" if i == 0 else "normal",
                              color=(BLUE_D, CORAL, TEAL)[j] if i else BLUE_D, va="center", transform=ax_t.transAxes)
        save_fig(fig, f"s16h_width_{step}")


# =========================================================================
# S16i : the cost of continuity
# =========================================================================
def build_s16i_cost(m: dict) -> None:
    c = m["notebook_03c"]
    b = m["notebook_03b"]
    h = m["notebook_03a"]["hutchinson"]
    logs = train_logs()["cnf_M64"]
    sw = c["tolerance_sweep"]["points"]
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        ax = fig.add_axes([0.07, 0.44, 0.38, 0.47])
        ax.plot([e["iter"] for e in logs], [e["solver_steps"] for e in logs], color=BLUE, lw=2)
        ax.set_xlabel("training iteration", fontsize=8.5)
        ax.set_ylabel("Dopri5 steps (about 6 f-evals each)", fontsize=8)
        _axes_style(ax, "Solver steps grow during training (cf. Fig. 3d)")
        if step >= 2:
            ax = fig.add_axes([0.56, 0.44, 0.36, 0.47])
            tol = [p["tol"] for p in sw]
            ax.loglog(tol, [max(p["err"], 1e-16) for p in sw], "o-", color=BLUE, lw=2, ms=4)
            ax.set_ylabel("|NLL error|", color=BLUE, fontsize=8.5)
            ax.set_xlabel("tolerance (rtol = atol)", fontsize=8.5)
            ax2 = ax.twinx()
            ax2.semilogx(tol, [p["steps"] for p in sw], "s--", color=AMBER, lw=2, ms=4)
            ax2.set_ylabel("solver steps", color=AMBER, fontsize=8.5)
            ax2.tick_params(labelsize=8)
            ax.invert_xaxis()
            _axes_style(ax, "Test-time precision / cost knob")
            ax2.spines["top"].set_visible(False)
        if step >= 3:
            hd = h["128"]
            _panel(fig, [0.01, 0.02, 0.98, 0.3], "Honest limits",
                   [(f"exact trace cheap only because planar units are rank one; a free-form f needs D passes, so FFJORD uses Hutchinson: "
                     f"unbiased, variance {hd['var_rad']:.0f} vs {hd['var_rad_theory']:.0f} predicted (D = 128)", {"fs": 8.2}),
                    (f"training {b['cnf_M64']['train_time_s']:.0f} s vs {b['nf_K64']['train_time_s']:.0f} s for the planar flow;  "
                     f"not equal size: {b['cnf_M64']['params_planar']} planar parameters each + {b['cnf_M64']['params_gate']:,} in the CNF gate network",
                     {"fs": 8.2})],
                   fc=AMBER_P, ec=AMBER, title_col="#B5761A", y0=0.5, dy=0.3)
        save_fig(fig, f"s16i_cost_{step}")


# =========================================================================
# ANNEX A6 : CNF implementation checks
# =========================================================================
def build_a06_cnf_checks(m: dict) -> None:
    a, b, c = m["notebook_03a"], m["notebook_03b"], m["notebook_03c"]
    sw = {p["tol"]: p for p in c["tolerance_sweep"]["points"]}
    rows = [
        ("Verified check (notebooks 03a to 03c)", "Result"),
        ("Theorem 1 on dz/dt = Az: log p vs closed form", f"max error {a['theorem1_linear']['max_logp_error']:.0e}"),
        ("Nonlinear flow: density integral on a grid", f"{a['mass_conservation']['integral']:.6f}"),
        ("Jacobi: slope of |log det(I + eps A) - eps tr A|", f"{a['jacobi_slope']:.3f}"),
        ("Closed-form planar trace vs autodiff trace", f"max error {b['trace_closed_form_error']:.0e}"),
        ("Learned densities integrate to 1 (CNF / planar flow)", f"{b['cnf_M64']['mass']:.4f} / {b['nf_K64']['mass']:.4f}"),
        ("Costate of log p: max |a_l(t) - 1|", f"{c['costate']['max_abs_a_ell_minus_1']:.1e}"),
        ("Adjoint vs backprop through the solver", f"rel. error {c['adjoint_vs_backprop_rel_error']:.1e}"),
        ("Test NLL, CNF M = 64 / planar flow K = 64", f"{b['cnf_M64']['test_nll']:.3f} / {b['nf_K64']['test_nll']:.3f} nats"),
        ("Parameters, CNF / planar flow", f"{b['cnf_M64']['params']:,} ({b['cnf_M64']['params_planar']} + {b['cnf_M64']['params_gate']:,} gate) / {b['nf_K64']['params']}"),
        ("Solver steps, start / end of training", f"{c['solver_steps']['first']} / {c['solver_steps']['last']}"),
        ("Tolerance 1e-8 to 1e-3: steps / NLL change", f"{sw[1e-8]['steps']} to {sw[1e-3]['steps']} / {abs(sw[1e-3]['nll'] - sw[1e-8]['nll']):.0e}"),
    ]
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.axis("off")
    dy = 0.98 / len(rows)
    for i, (k, v) in enumerate(rows):
        y = 0.98 - (i + 0.5) * dy
        if i == 0:
            _card(ax, 0.0, y - dy * 0.42, 1.0, dy * 0.84, fc=BLUE_P, ec=BLUE, lw=1.0, r=0.01)
        elif i % 2 == 0:
            ax.add_patch(mpatches.Rectangle((0.0, y - dy / 2), 1.0, dy, fc=WASH, ec="none", transform=ax.transAxes))
        ax.text(0.02, y, k, fontsize=9.2, fontweight="bold" if i == 0 else "normal", color=BLUE_D if i == 0 else INK,
                va="center", transform=ax.transAxes)
        ax.text(0.98, y, v, fontsize=9.2, fontweight="bold", color=BLUE_D if i == 0 else TEAL, va="center",
                ha="right", transform=ax.transAxes)
    save_fig(fig, "a06_cnf_checks")


PART2_BUILDERS = [
    ("s16b_det", build_s16b_det),
    ("s16c_thm", build_s16c_thm),
    ("s16d_code", build_s16d_code),
    ("s16e_costate", build_s16e_costate),
    ("s16f_moons", build_s16f_moons),
    ("s16h_width", build_s16h_width),
    ("s16i_cost", build_s16i_cost),
    ("a06_cnf_checks", build_a06_cnf_checks),
]


# =========================================================================
# MOVIE : anim_cnf_transport (1280 x 720, 24 fps)
# =========================================================================
def anim_cnf_transport(m: dict, save_movie, W_IN=10.24, H_IN=5.76, DPI=125) -> None:
    print("Rendering anim_cnf_transport (trained CNF from notebook 03b)...")
    p = load_params("03_params_cnf_M64.npz")
    n_frames = 72
    ts = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_frames))
    rng = np.random.default_rng(7)
    z0 = rng.normal(size=(3000, 2))
    zs = [z0]
    z = z0
    for t0, t1 in zip(ts[:-1], ts[1:]):
        z, _ = _rk4_segment(p, z, t0, t1)
        zs.append(z)
    col = zs[-1][:, 0]
    X, Y, pts = grid(90)
    dens = [cnf_density(p, pts, float(t), n=60).reshape(X.shape) for t in ts]
    vmax = 0.6 * max(float(d.max()) for d in dens)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.84, bottom=0.04, wspace=0.08)
    frames = []
    seq = [0] * 10 + list(range(n_frames)) + [n_frames - 1] * 24
    for k in seq:
        a1.cla()
        a2.cla()
        a1.scatter(zs[k][:, 0], zs[k][:, 1], s=2.2, c=col, cmap="coolwarm", alpha=0.85)
        a2.pcolormesh(X, Y, dens[k], shading="auto", cmap="viridis", vmin=0, vmax=vmax)
        _square(a1, r"particles $z(t)$ (forward ODE)")
        _square(a2, r"density $p_t$ from $\partial_t \log p = -\mathrm{tr}(\partial f/\partial z)$", TEAL)
        for a in (a1, a2):
            a.title.set_fontsize(13)
        fig.suptitle(f"t = {ts[k]:.2f}", fontsize=18, color=TEAL, fontweight="bold")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    save_movie("anim_cnf_transport", frames, fps=24, poster_idx=len(frames) - 5)


def _rk4_segment(p: dict, z: np.ndarray, t0: float, t1: float, n: int = 3):
    dt = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = _cnf_rhs(p, t, z)[0]
        k2 = _cnf_rhs(p, t + dt / 2, z + dt / 2 * k1)[0]
        k3 = _cnf_rhs(p, t + dt / 2, z + dt / 2 * k2)[0]
        k4 = _cnf_rhs(p, t + dt, z + dt * k3)[0]
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return z, None


# =========================================================================
# S16j : our improvement, kinetic-energy regularization (notebook 03d)
# =========================================================================
def build_s16j_kinetic(m: dict) -> None:
    d = m["notebook_03d"]
    lams = d["lambdas"]
    runs = {str(l): d["runs"][str(l)] for l in lams}
    best = "0.05"
    cols = {"0.0": CORAL, "0.01": AMBER, "0.05": TEAL, "0.2": BLUE}
    rng = np.random.default_rng(6)
    z0 = rng.normal(size=(120, 2))
    trajs = {}
    for key, fname in (("0.0", "03_params_cnf_M64.npz"), (best, "03_params_cnf_M64_kin.npz")):
        out = _rk4(load_params(fname), z0, 0.0, 1.0, 60, save=True)
        trajs[key] = np.stack([s[1] for s in out])
    for step in (1, 2, 3):
        fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=PAPER)
        _panel(fig, [0.01, 0.5, 0.49, 0.48], "1. From terminal cost to a Bolza problem",
               [(r"$\min_\theta\; \mathbb{E}_x[-\log q_\theta(x) + \lambda \int_0^1 \|f_\theta(z,t)\|^2 dt]$", {"fs": 10.5}),
                r"running cost $\Rightarrow$ $H = a^\top F - \lambda\|f\|^2$ (Pontryagin)",
                r"optimum = least-motion transport (Benamou-Brenier)",
                ("straight, constant-speed paths: few solver steps", {"col": TEAL, "fw": "bold"})],
               fc=TEAL_P, ec=TEAL, fs=8.8, y0=0.68, dy=0.17)
        if step >= 2:
            ax = fig.add_axes([0.58, 0.6, 0.39, 0.3])
            for l in lams:
                r = runs[str(l)]
                ax.plot(r["iters"], r["solver_steps_curve"], color=cols[str(l)], lw=1.8, label=rf"$\lambda = {l}$")
            ax.set_xlabel("training iteration", fontsize=8)
            ax.set_ylabel("Dopri5 steps", fontsize=8)
            ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
            _axes_style(ax, "Solver steps during training")
        else:
            _ghost(fig, [0.53, 0.5, 0.46, 0.48], "Fix the cost of continuity\n(3 to 16 solver steps)\nwith a running cost.")
        if step >= 3:
            for j, (key, title) in enumerate((("0.0", r"$\lambda = 0$"), (best, rf"$\lambda = {best}$"))):
                ax = fig.add_axes([0.02 + j * 0.22, 0.03, 0.2, 0.42])
                tr = trajs[key]
                for i in range(tr.shape[1]):
                    ax.plot(tr[:, i, 0], tr[:, i, 1], color=cols[key], lw=0.6, alpha=0.7)
                ax.scatter(tr[-1, :, 0], tr[-1, :, 1], s=1.5, c=INK, zorder=3)
                _square(ax, f"{title}: path / displacement {runs[key]['straightness']:.2f}", cols[key])
                ax.title.set_fontsize(8)
            rows = [("lambda", "test NLL", "steps", "kinetic", "path ratio")] + [
                (str(l), f"{runs[str(l)]['test_nll']:.3f}", f"{runs[str(l)]['solver_steps_last']}",
                 f"{runs[str(l)]['kinetic']:.2f}", f"{runs[str(l)]['straightness']:.2f}") for l in lams]
            ax_t = fig.add_axes([0.47, 0.03, 0.52, 0.42])
            ax_t.axis("off")
            for i, row in enumerate(rows):
                y = 0.9 - i * 0.18
                if i == 0:
                    _card(ax_t, 0.0, y - 0.07, 1.0, 0.14, fc=BLUE_P, ec=BLUE, lw=1.0, r=0.02)
                elif row[0] == best:
                    _card(ax_t, 0.0, y - 0.07, 1.0, 0.14, fc=TEAL_P, ec=TEAL, lw=1.0, r=0.02)
                for txt, x in zip(row, (0.04, 0.24, 0.46, 0.63, 0.82)):
                    ax_t.text(x, y, txt, fontsize=8.6, va="center", fontweight="bold" if i == 0 or row[0] == best else "normal",
                              color=BLUE_D if i == 0 else INK, transform=ax_t.transAxes)
        save_fig(fig, f"s16j_kin_{step}")


PART2_BUILDERS.append(("s16j_kin", build_s16j_kinetic))
