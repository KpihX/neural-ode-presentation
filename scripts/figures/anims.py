"""High-craft perpetual looping MP4 animations for the Neural ODE presentation.

1280x720 exact (10.24 x 5.76 in @ 125 DPI), 24 fps, libx264 / yuv420p, crisp light
editorial palette, real LaTeX mathtext, zero overlapping labels, middle-frame poster PNGs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: E402
    AMBER,
    ANIM,
    BLUE,
    BLUE_D,
    BLUE_L,
    BLUE_P,
    CORAL,
    GREY,
    GREY_L,
    GREY_P,
    INK,
    PAPER,
    ROOT,
    TEAL,
    VIOLET,
    WASH,
)

W_IN, H_IN, DPI = 10.24, 5.76, 125  # 1280 x 720 exact
METRICS_PATH = ROOT.parent / "nbs" / "figures_out" / "metrics.json"
MOVIE_KEYS = (
    "anim_adjoint_sweep",
    "anim_pendulum_rollout",
    "anim_cnf_transport",
)


def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def render_frame(fig) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[..., :3].copy()


def save_movie(name: str, frames: list[np.ndarray], fps: int = 24, poster_idx: int | None = None) -> None:
    target = ANIM / f"{name}.mp4"
    with imageio.get_writer(
        target,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        pixelformat="yuv420p",
    ) as out:
        for frame in frames:
            out.append_data(frame)
    idx = len(frames) // 2 if poster_idx is None else poster_idx
    Image.fromarray(frames[idx]).save(ANIM / f"{name}.png")
    print(f"  [MP4] {target.name} ({len(frames)} frames, {len(frames) / fps:.1f}s)")


# =========================================================================
# 1. ANIM_RESNET_TO_FLOW : Discrete Euler Staircase -> Smooth Flow + 2D Deformation
# =========================================================================
def anim_resnet_to_flow() -> None:
    print("Rendering anim_resnet_to_flow...")
    T = 3.0
    t_fine = np.linspace(0.0, T, 240)
    # Exact trajectory of dz/dt = 0.55 + 0.45 * cos(1.5 * t)
    z_exact = 0.40 + 0.55 * t_fine + 0.30 * np.sin(1.5 * t_fine)

    # Precompute background vector field on left
    tg, zg = np.meshgrid(np.linspace(0.15, 2.85, 13), np.linspace(0.20, 2.50, 8))
    dt_v = np.ones_like(tg)
    dz_v = 0.55 + 0.45 * np.cos(1.5 * tg)
    nrm = np.hypot(dt_v, dz_v)

    # 2D point cloud for right panel: two classes smoothly untangled by a continuous flow
    rng = np.random.default_rng(7)
    n_pts = 42
    ang1 = np.linspace(0, 2 * np.pi, n_pts, endpoint=False) + rng.normal(0, 0.08, n_pts)
    r1 = 0.42 + rng.normal(0, 0.05, n_pts)
    p1_0 = np.column_stack([r1 * np.cos(ang1), r1 * np.sin(ang1)])

    ang2 = np.linspace(0, 2 * np.pi, n_pts, endpoint=False) + rng.normal(0, 0.08, n_pts)
    r2 = 1.05 + rng.normal(0, 0.06, n_pts)
    p2_0 = np.column_stack([r2 * np.cos(ang2), r2 * np.sin(ang2)])

    def flow_map(pts: np.ndarray, s: float) -> np.ndarray:
        # Smooth continuous diffeomorphism separating inner vs outer ring along x-axis
        x, y = pts[:, 0], pts[:, 1]
        r = np.hypot(x, y)
        theta = np.arctan2(y, x) + 0.85 * s * np.exp(-0.6 * r)
        shift = 1.15 * s * (0.72 - r)
        return np.column_stack([r * np.cos(theta) + shift, r * np.sin(theta) * (1.0 - 0.18 * s)])

    L_schedule = [2, 3, 4, 6, 8, 12, 18, 30]
    frames_per_stage = 10
    frames: list[np.ndarray] = []

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER, gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    total_steps = len(L_schedule) * frames_per_stage
    k_global = 0
    for stage_i, L in enumerate(L_schedule):
        ts_e = np.linspace(0.0, T, L + 1)
        dt = ts_e[1] - ts_e[0]
        zs_e = [0.40]
        for tk in ts_e[:-1]:
            zs_e.append(zs_e[-1] + dt * (0.55 + 0.45 * np.cos(1.5 * tk)))
        zs_e = np.array(zs_e)
        err_end = abs(zs_e[-1] - z_exact[-1])

        for f in range(frames_per_stage):
            s = k_global / max(total_steps - 1, 1)
            k_global += 1
            ax1.cla()
            ax2.cla()

            # Left: Euler refinement -> Continuous ODE
            ax1.quiver(tg, zg, dt_v / nrm, dz_v / nrm, color=GREY_P, width=0.004, scale=24)
            ax1.plot(t_fine, z_exact, color=TEAL, lw=3.0, alpha=0.92, label=r"Continuous ODE ($\Delta t \to 0$)")
            ax1.plot(ts_e, zs_e, "o-", color=CORAL, lw=2.3, ms=5.5 if L <= 12 else 3.2,
                     label=rf"Forward Euler ($L={L},\; \Delta t={dt:.2f}$)")
            ax1.set_xlim(-0.08, 3.12)
            ax1.set_ylim(0.15, 2.65)
            ax1.set_xlabel(r"Depth / Time $t$", fontsize=10, fontweight="bold", color=INK)
            ax1.set_ylabel(r"Hidden state $z(t)$", fontsize=10, fontweight="bold", color=INK)
            ax1.set_title(rf"Euler Discretization Refines to Flow  ($|\mathrm{{err}}| = {err_end:.3f}$)",
                          fontsize=10.8, fontweight="bold", color=BLUE_D, pad=8)
            ax1.legend(loc="upper left", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=9)
            ax1.grid(True, ls=":", alpha=0.35)
            ax1.spines[["top", "right"]].set_visible(False)

            # Right: Continuous 2D space deformation by learned vector field
            p1 = flow_map(p1_0, s)
            p2 = flow_map(p2_0, s)
            ax2.scatter(p1_0[:, 0], p1_0[:, 1], color=BLUE_P, s=22, alpha=0.5)
            ax2.scatter(p2_0[:, 0], p2_0[:, 1], color="#F6CDD0", s=22, alpha=0.5)
            ax2.scatter(p1[:, 0], p1[:, 1], color=BLUE, s=46, edgecolors=INK, lw=0.6, label="Class A")
            ax2.scatter(p2[:, 0], p2[:, 1], color=CORAL, s=46, edgecolors=INK, lw=0.6, label="Class B")
            if s > 0.65:
                ax2.axvline(0.18, color=TEAL, ls="--", lw=2.0, alpha=(s - 0.65) / 0.35, label="Linear separator")
            ax2.set_xlim(-1.75, 1.75)
            ax2.set_ylim(-1.45, 1.45)
            ax2.set_xlabel(r"$z_1(t)$", fontsize=10, fontweight="bold", color=INK)
            ax2.set_ylabel(r"$z_2(t)$", fontsize=10, fontweight="bold", color=INK)
            ax2.set_title(rf"Continuous Feature Deformation ($t = {s:.2f}$)",
                          fontsize=10.8, fontweight="bold", color=TEAL, pad=8)
            ax2.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=8.5)
            ax2.grid(True, ls=":", alpha=0.35)
            ax2.spines[["top", "right"]].set_visible(False)

            fig.suptitle(r"From Residual Blocks to Continuous Flow:  $\mathbf{h}_{k+1}=\mathbf{h}_k+\Delta t\,f(\mathbf{h}_k) \;\longrightarrow\; \frac{d\mathbf{z}}{dt}=f(\mathbf{z},t,\theta)$",
                         fontsize=12.0, fontweight="bold", color=INK, y=0.97)
            plt.tight_layout(rect=[0, 0.01, 1, 0.91])
            frames.append(render_frame(fig))

    frames.extend([frames[-1]] * 16)
    plt.close(fig)
    save_movie("anim_resnet_to_flow", frames, fps=24, poster_idx=int(len(frames) * 0.55))


# =========================================================================
# 2. ANIM_ADJOINT_SWEEP : Forward Pass + Reverse Augmented Costate Sweep
# =========================================================================
def anim_adjoint_sweep(m: dict) -> None:
    print("Rendering anim_adjoint_sweep...")
    gc = m["notebook_01"]["gradient_checks"]
    rel_rk4 = gc["alg1_vs_ad_rk4_rel"]
    target_g = gc["alg1_grad"][2]  # +0.277276

    T = 3.0
    n_t = 60
    ts = np.linspace(0.0, T, n_t)
    z_traj = 0.45 + 0.50 * ts - 0.12 * ts**2 + 0.28 * np.sin(1.4 * ts)
    # Smooth costate magnitude profile a(t) and cumulative parameter gradient integral
    a_vals = 0.35 + 0.45 * np.exp(-0.45 * (T - ts))
    grad_density = np.abs(a_vals * (0.25 + 0.35 * np.cos(0.9 * ts) ** 2))
    # Cumulative integral from t1 backwards to t
    cum_rev = np.cumsum(grad_density[::-1])
    cum_rev = target_g * (cum_rev / cum_rev[-1])

    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER)
    ax_l = fig.add_axes([0.07, 0.14, 0.47, 0.72])
    ax_rt = fig.add_axes([0.62, 0.52, 0.35, 0.34])
    ax_rb = fig.add_axes([0.62, 0.14, 0.35, 0.25])

    def draw_frame(phase: str, idx: int) -> None:
        ax_l.cla()
        ax_rt.cla()
        ax_rb.cla()

        # Left panel: State trajectory + live adjoint vector
        if phase == "fwd":
            ax_l.plot(ts[: idx + 1], z_traj[: idx + 1], color=BLUE, lw=2.8, label=r"$\mathrm{ODESolve}(\mathbf{z}(t_0), f, t_0, t_1, \theta)$")
            ax_l.scatter([ts[idx]], [z_traj[idx]], color=BLUE, s=95, zorder=6, edgecolors=INK, lw=1.0)
            phase_txt = r"Phase 1 (Forward $t_0 \to t_1$): compute $\mathbf{z}(t_1)$, discard activations!"
            phase_col = BLUE
            ram_bp = (idx + 1) / n_t * 65.5
            g_prog = np.zeros(1)
            t_g = np.array([T])
        else:
            b_idx = n_t - 1 - idx
            ax_l.plot(ts, z_traj, color=GREY_L, lw=1.8, ls=":", label="Forward trace (not stored)")
            ax_l.plot(ts[b_idx:], z_traj[b_idx:], color=CORAL, lw=3.0, label=r"$\mathrm{ODESolve}(s_0, \mathrm{aug\_dynamics}, t_1, t_0, \theta)$")
            ax_l.scatter([ts[b_idx]], [z_traj[b_idx]], color=CORAL, s=100, zorder=6, edgecolors=INK, lw=1.0)
            ax_l.annotate(
                "", xy=(ts[b_idx], z_traj[b_idx] + 0.55 * a_vals[b_idx]),
                xytext=(ts[b_idx], z_traj[b_idx]),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.8),
            )
            ax_l.text(min(ts[b_idx] + 0.10, 2.55), z_traj[b_idx] + 0.32 * a_vals[b_idx],
                      r"$\mathbf{a}(t)$", fontsize=11, fontweight="bold", color=TEAL)
            phase_txt = r"Phase 2 (Backward $t_1 \to t_0$): $\mathrm{aug\_dynamics}$ carries $\mathbf{a}(t)$ & $\partial L/\partial\theta$"
            phase_col = CORAL
            ram_bp = 65.5
            g_prog = cum_rev[: idx + 1]
            t_g = ts[::-1][: idx + 1]

        ax_l.set_xlim(-0.1, 3.15)
        ax_l.set_ylim(0.15, 2.35)
        ax_l.set_xlabel(r"Time $t$", fontsize=10, fontweight="bold", color=INK)
        ax_l.set_ylabel(r"State $\mathbf{z}(t)$ & Costate $\mathbf{a}(t)$", fontsize=10, fontweight="bold", color=INK)
        ax_l.set_title(phase_txt, fontsize=9.8, fontweight="bold", color=phase_col, pad=8)
        ax_l.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=8.5)
        ax_l.grid(True, ls=":", alpha=0.4)
        ax_l.spines[["top", "right"]].set_visible(False)

        # Right top: Parameter gradient accumulator
        ax_rt.axhline(target_g, color=TEAL, ls="--", lw=1.8, label=rf"Exact $\nabla_\theta\mathcal{{L}}$ (err {rel_rk4:.1e})")
        if phase == "bwd":
            ax_rt.plot(np.arange(len(g_prog)), g_prog, color=AMBER, lw=2.8, label=r"$-\int_{t_1}^t \mathbf{a}^\top \partial_\theta f\,d\tau$")
            ax_rt.scatter([len(g_prog) - 1], [g_prog[-1]], color=CORAL, s=55, zorder=5)
        ax_rt.set_xlim(0, n_t)
        ax_rt.set_ylim(-0.02, target_g * 1.28)
        ax_rt.set_xlabel("Backward solver steps", fontsize=8.8, fontweight="bold", color=INK)
        ax_rt.set_ylabel(r"$\partial\mathcal{L}/\partial\theta$", fontsize=9.2, fontweight="bold", color=INK)
        ax_rt.set_title("Live Gradient Accumulation", fontsize=9.8, fontweight="bold", color=BLUE_D, pad=5)
        ax_rt.legend(loc="lower right", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=7.8)
        ax_rt.grid(True, ls=":", alpha=0.4)
        ax_rt.spines[["top", "right"]].set_visible(False)

        # Right bottom: Live RAM meter (Backprop O(L) vs Adjoint O(1))
        ax_rb.barh([1, 0], [ram_bp, 0.056], color=[CORAL, TEAL], height=0.52, edgecolor=INK, lw=0.8)
        ax_rb.set_yticks([1, 0])
        ax_rb.set_yticklabels(["Backprop", "Adjoint"], fontsize=9, fontweight="bold", color=INK)
        ax_rb.set_xlim(0, 82)
        ax_rb.set_xlabel("Retained activation RAM (KB, scaled to L=4096)", fontsize=8.4, fontweight="bold", color=INK)
        ax_rb.text(ram_bp + 1.5, 1, f"{ram_bp:.1f} KB", va="center", fontsize=8.5, fontweight="bold", color=CORAL)
        ax_rb.text(2.0, 0, "0.056 KB (flat 56 B!)", va="center", fontsize=8.5, fontweight="bold", color=TEAL)
        ax_rb.spines[["top", "right"]].set_visible(False)

        fig.suptitle(r"Algorithm 1 in Motion:  Pontryagin Costate Sweep in $\mathcal{O}(1)$ Memory",
                     fontsize=12.2, fontweight="bold", color=INK, y=0.96)

    for i in range(0, n_t, 2):
        draw_frame("fwd", i)
        frames.append(render_frame(fig))
    for _ in range(6):
        frames.append(frames[-1])
    for i in range(0, n_t, 2):
        draw_frame("bwd", i)
        frames.append(render_frame(fig))
    for _ in range(14):
        frames.append(frames[-1])

    plt.close(fig)
    save_movie("anim_adjoint_sweep", frames, fps=24, poster_idx=int(len(frames) * 0.72))


# =========================================================================
# 3. ANIM_PENDULUM_ROLLOUT : Real 3-Way JAX x64 Trajectories + Live Energy E(t)
# =========================================================================
def anim_pendulum_rollout(m: dict) -> None:
    print("Rendering anim_pendulum_rollout (real JAX x64 3-way trajectories)...")
    npz_path = ROOT.parent / "nbs" / "figures_out" / "pendulum_trajectories.npz"
    data = np.load(npz_path)
    ts = data["ts"]
    th_true = data["true"][:, 0]
    th_disc = data["discrete"][:, 0]
    th_ode = data["neural_ode"][:, 0]
    th_ph = data["ph_ode"][:, 0]
    E_true = data["E_true"]
    E_disc = data["E_discrete"]
    E_ode = data["E_neural_ode"]
    E_ph = data["E_ph_ode"]

    n_steps = len(ts)
    fig, (ax_p, ax_t, ax_e) = plt.subplots(
        1, 3, figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER, gridspec_kw={"width_ratios": [0.85, 1.25, 1.15]}
    )
    frames: list[np.ndarray] = []

    for i in range(0, n_steps, 2):
        ax_p.cla()
        ax_t.cla()
        ax_e.cla()

        # Panel 1: 4 live swinging pendulum rods
        ax_p.plot([-0.6, 0.6], [0, 0], color=GREY_L, lw=3.0)
        ax_p.scatter([0], [0], color=INK, s=45, zorder=6)
        for th_val, col, lw, lbl, rad in [
            (th_disc[i], BLUE, 2.2, "Lab 2 Discrete", 0.92),
            (th_ode[i], CORAL, 2.2, "Chen et al. ODE", 0.97),
            (th_ph[i], TEAL, 2.6, "Our pH-ODE", 1.02),
            (th_true[i], INK, 2.6, "Truth (RK4)", 1.06),
        ]:
            px, py = rad * np.sin(th_val), -rad * np.cos(th_val)
            ax_p.plot([0, px], [0, py], color=col, lw=lw, alpha=0.88)
            ax_p.scatter([px], [py], color=col, s=95, edgecolors=PAPER, lw=0.9, zorder=5, label=lbl)
        ax_p.set_xlim(-1.28, 1.28)
        ax_p.set_ylim(-1.82, 0.25)
        ax_p.set_aspect("equal")
        ax_p.set_title(rf"Live Swing ($t = {ts[i]:.2f}\,\mathrm{{s}}$)", fontsize=10.5, fontweight="bold", color=INK, pad=8)
        ax_p.legend(loc="lower center", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=7.6, ncol=1)
        ax_p.axis("off")

        # Panel 2: Real angle theta(t) rollout
        ax_t.plot(ts[: i + 1], th_true[: i + 1], color=INK, lw=2.5, label="Truth (RK4)")
        ax_t.plot(ts[: i + 1], th_disc[: i + 1], color=BLUE, lw=1.7, ls="--", label="Lab 2 Discrete NN")
        ax_t.plot(ts[: i + 1], th_ode[: i + 1], color=CORAL, lw=1.7, ls=":", label="Chen et al. ODE")
        ax_t.plot(ts[: i + 1], th_ph[: i + 1], color=TEAL, lw=2.2, alpha=0.9, label="Our pH-ODE (68p)")
        ax_t.scatter([ts[i]], [th_true[i]], color=INK, s=36, zorder=5)
        ax_t.scatter([ts[i]], [th_ph[i]], color=TEAL, s=36, zorder=6)
        ax_t.set_xlim(0, ts[-1])
        ax_t.set_ylim(-2.55, 2.55)
        ax_t.set_xlabel(r"Time $t$ (s)", fontsize=9.5, fontweight="bold", color=INK)
        ax_t.set_ylabel(r"Angle $\theta(t)$ (rad)", fontsize=9.5, fontweight="bold", color=INK)
        ax_t.set_title(r"Large-Angle Rollout ($\theta_0 = 2.2$ rad)", fontsize=10.3, fontweight="bold", color=BLUE_D, pad=8)
        ax_t.legend(loc="lower left", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=7.6)
        ax_t.grid(True, ls=":", alpha=0.4)
        ax_t.spines[["top", "right"]].set_visible(False)

        # Panel 3: Live mechanical energy E(t) dissipation
        ax_e.plot(ts[: i + 1], E_true[: i + 1], color=INK, lw=2.5, label="Truth E(t)")
        ax_e.plot(ts[: i + 1], E_disc[: i + 1], color=BLUE, lw=1.7, ls="--", label="Lab 2 Discrete")
        ax_e.plot(ts[: i + 1], E_ode[: i + 1], color=CORAL, lw=1.8, ls=":", label="Chen et al. ODE")
        ax_e.plot(ts[: i + 1], E_ph[: i + 1], color=TEAL, lw=2.3, alpha=0.92, label="Our pH-ODE")
        ax_e.scatter([ts[i]], [E_ode[i]], color=CORAL, s=38, zorder=5)
        ax_e.scatter([ts[i]], [E_ph[i]], color=TEAL, s=40, zorder=6)
        ax_e.set_xlim(0, ts[-1])
        ax_e.set_ylim(0, max(float(np.max(E_true)) * 1.22, 18.0))
        ax_e.set_xlabel(r"Time $t$ (s)", fontsize=9.5, fontweight="bold", color=INK)
        ax_e.set_ylabel(r"Mechanical Energy $E(t)$ (J)", fontsize=9.5, fontweight="bold", color=INK)
        ax_e.set_title(r"Energy Dissipation ($\dot{E} \leq 0$)", fontsize=10.3, fontweight="bold", color=TEAL, pad=8)
        ax_e.legend(loc="upper right", frameon=True, facecolor=PAPER, edgecolor=GREY_P, fontsize=7.6)
        ax_e.grid(True, ls=":", alpha=0.4)
        ax_e.spines[["top", "right"]].set_visible(False)

        fig.suptitle(r"Real JAX x64 Rollout (Notebook 02):  Truth vs Lab 2 Discrete vs Chen et al. ODE vs Our pH-ODE",
                     fontsize=11.4, fontweight="bold", color=INK, y=0.97)
        plt.tight_layout(rect=[0, 0.01, 1, 0.91])
        frames.append(render_frame(fig))

    frames.extend([frames[-1]] * 16)
    plt.close(fig)
    save_movie("anim_pendulum_rollout", frames, fps=24, poster_idx=int(len(frames) * 0.65))


def build_all() -> None:
    metrics = load_metrics()
    anim_adjoint_sweep(metrics)
    anim_pendulum_rollout(metrics)
    from part2_cnf_figs import anim_cnf_transport  # Part II (Hamed Sare)
    anim_cnf_transport(metrics, save_movie, W_IN=W_IN, H_IN=H_IN, DPI=DPI)


if __name__ == "__main__":
    build_all()
    print(f"All {len(MOVIE_KEYS)} MP4 animations rendered cleanly!")
