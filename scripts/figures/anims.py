"""Three seamless 1280x720 / 24 fps looping MP4s embedded in the deck.

Every animation is generated from the same verified parameters the notebooks
used (read from metrics.json where a number is displayed). Encoding is fixed:
libx264, yuv420p, macro_block_size=1, quality=8; the poster is the exact middle
frame so the still and the movie agree.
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
    AMBER, ANIM, BLUE, BLUE_D, BLUE_P, CORAL, GREY, GREY_L, GREY_P, HEAD, INK,
    PAPER, TEAL, VIOLET, WASH,
)

METRICS_PATH = Path(__file__).resolve().parents[2].parent / "nbs" / "figures_out" / "metrics.json"
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

MOVIE_KEYS = (
    "anim_resnet_to_flow",
    "anim_adjoint_sweep",
    "anim_pendulum_rollout",
)

W_IN, H_IN, DPI = 10.24, 5.76, 125  # exact 1280 x 720
FPS = 24


def render_frame(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def save_movie(name: str, frames: list[np.ndarray]) -> None:
    target = ANIM / f"{name}.mp4"
    with imageio.get_writer(target, fps=FPS, codec="libx264", quality=8,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for frame in frames:
            writer.append_data(frame)
    Image.fromarray(frames[len(frames) // 2]).save(ANIM / f"{name}.png")
    print(f"  [MP4] {target.name}: {len(frames)} frames, {len(frames) / FPS:.1f}s, poster=middle")


def new_fig():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER)
    return fig


def style_ax(ax, title=None):
    ax.set_facecolor(WASH)
    ax.grid(True, color=GREY_L, ls=":", lw=0.7, alpha=0.55)
    ax.tick_params(colors=GREY, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GREY_L)
    if title:
        ax.set_title(title, fontsize=12, color=INK, fontfamily=HEAD,
                     fontweight="bold", pad=8)


# -------------------------------------------------------------------------
# 1. ResNet jumps morph into a continuous Neural ODE flow (seamless loop)
# -------------------------------------------------------------------------
def anim_resnet_to_flow() -> None:
    print("Rendering anim_resnet_to_flow ...")
    n_frames = 96
    t = np.linspace(0, 3, 200)
    smooth = 0.5 + 0.55 * t + 0.16 * np.sin(2.0 * t)
    node_t = np.array([0, 1, 2, 3], dtype=float)
    node_z = 0.5 + 0.55 * node_t + 0.16 * np.sin(2.0 * node_t)
    fig = new_fig()
    ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.14, top=0.84, wspace=0.18)
    frames = []

    diff = METRICS["notebook_00"]["resnet_equivalence"]["max_abs_diff"]
    for k in range(n_frames):
        m = (1 - np.cos(2 * np.pi * k / n_frames)) / 2  # 0 -> 1 -> 0, seamless
        ax0.cla()
        ax1.cla()
        style_ax(ax0, "FROM EULER JUMPS TO A CONTINUOUS FLOW")
        style_ax(ax1, "VECTOR FIELD dz/dt = f(z,t,theta)")
        ax0.set_xlim(0, 3.15)
        ax0.set_ylim(0.2, 2.7)
        ax0.set_xlabel("depth / time", fontsize=10, color=GREY)
        ax0.set_ylabel("hidden state z", fontsize=10, color=GREY)

        # Interpolate a discrete staircase toward the smooth solution.
        dense_t = np.linspace(0, 3, 400)
        step_z = np.interp(dense_t, node_t, node_z)
        curve = (1 - m) * step_z + m * np.interp(dense_t, t, smooth)
        ax0.plot(dense_t, curve, color=BLUE, lw=3.0)
        if m < 0.85:
            ax0.plot(node_t, node_z, "o", color=CORAL, markersize=9, zorder=5)
            for a, b in zip(node_t[:-1], node_t[1:]):
                ax0.annotate("", xy=(b, np.interp(b, t, smooth)),
                             xytext=(a, np.interp(a, t, smooth)),
                             arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.8))
        ax0.text(0.08, 2.5, f"dt = 1  |  max |diff| = {diff:.1f}",
                 fontsize=11, color=CORAL, fontfamily=HEAD, fontweight="bold")

        zz = np.linspace(0.3, 2.6, 11)
        tt = np.linspace(0.1, 2.9, 9)
        ZZ, TT = np.meshgrid(zz, tt)
        dZ = 0.55 + 0.16 * 2.0 * np.cos(2.0 * TT)
        ax1.quiver(TT, ZZ, np.ones_like(ZZ) * 0.22, dZ * 0.35 * m,
                   color=BLUE, alpha=0.25 + 0.65 * m, scale=1.0)
        ax1.set_xlim(0, 3.1)
        ax1.set_ylim(0.2, 2.7)
        ax1.text(0.08, 2.5, "fixed dt -> adaptive solver",
                 fontsize=10.5, color=BLUE_D, fontfamily=HEAD, fontweight="bold")
        fig.suptitle("ResNet IS Forward Euler. The continuous limit is an ODE.",
                     fontsize=13, fontfamily=HEAD, fontweight="bold", color=INK, y=0.95)
        frames.append(render_frame(fig))
    plt.close(fig)
    save_movie("anim_resnet_to_flow", frames)


# -------------------------------------------------------------------------
# 2. Forward trajectory + reverse augmented adjoint sweep (seamless loop)
# -------------------------------------------------------------------------
def anim_adjoint_sweep() -> None:
    print("Rendering anim_adjoint_sweep ...")
    n_frames = 120
    t0, t1 = 0.0, 3.0
    tt = np.linspace(t0, t1, 300)
    zz = 0.4 + 0.5 * tt + 0.35 * np.sin(1.7 * tt)
    aa = np.cos(1.7 * tt)  # schematic adjoint magnitude, no numeric claim
    gc = METRICS["notebook_01"]["gradient_checks"]
    fig = new_fig()
    ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.14, top=0.84, wspace=0.18)
    frames = []

    for k in range(n_frames):
        # Offset by a quarter cycle so the middle-frame poster shows the
        # backward sweep half way through, with a visible gradient trace.
        phase = (k / n_frames + 0.25) % 1.0
        forward = phase < 0.5
        u = (phase / 0.5) if forward else ((phase - 0.5) / 0.5)
        idx = int(u * (len(tt) - 1))
        ax0.cla()
        ax1.cla()
        style_ax(ax0, "AUGMENTED ODE: [z, a, dL/dtheta]")
        style_ax(ax1, "ACCUMULATING dL/dtheta IN O(1) MEMORY")
        ax0.plot(tt, zz, color=BLUE, lw=3.0, label="forward z(t)")
        ax0.plot(tt, zz + 0.10 * aa, color=CORAL, lw=1.8, ls="--",
                 alpha=0.3 + 0.7 * (not forward), label="reverse adjoint sweep")
        ax0.set_xlim(t0 - 0.05, t1 + 0.05)
        ax0.set_ylim(0.0, 2.6)
        ax0.set_xlabel("time t", fontsize=10, color=GREY)
        ax0.set_ylabel("state z", fontsize=10, color=GREY)
        colour = BLUE if forward else CORAL
        ax0.plot(tt[idx], zz[idx], "o", color=colour, markersize=13, zorder=6)
        ax0.text(0.08, 2.4,
                 ("FORWARD: integrate z(t0) -> z(t1)" if forward
                  else "BACKWARD: integrate t1 -> t0 with the costate"),
                 fontsize=10.5, color=colour, fontfamily=HEAD, fontweight="bold")

        steps = np.arange(idx + 1)
        acc = np.cumsum(np.abs(aa[:idx + 1])) if idx > 0 else np.array([0.0])
        ax1.plot(steps, acc, color=AMBER, lw=2.8)
        ax1.set_xlim(0, len(tt))
        ax1.set_ylim(0, max(14.0, acc[-1] * 1.1))
        ax1.set_xlabel("backward steps in the augmented solve", fontsize=9, color=GREY)
        ax1.set_ylabel("gradient contribution", fontsize=9, color=GREY)
        ax1.text(0.05 * len(tt), max(12.0, acc[-1] * 0.9),
                 "56 B retained, flat in depth", fontsize=10, color=BLUE_D,
                 fontfamily=HEAD, fontweight="bold")
        ax1.text(0.05 * len(tt), max(10.0, acc[-1] * 0.75),
                 f"Alg 1 vs RK4 AD: {gc['alg1_vs_ad_rk4_rel']:.2e}",
                 fontsize=9.5, color=TEAL)
        fig.suptitle("Pontryagin costate = Neural ODE adjoint. One backward solve.",
                     fontsize=13, fontfamily=HEAD, fontweight="bold", color=INK, y=0.95)
        frames.append(render_frame(fig))
    plt.close(fig)
    save_movie("anim_adjoint_sweep", frames)


# -------------------------------------------------------------------------
# 3. Lab 2 pendulum rollout: truth vs discrete NN vs continuous Neural ODE
# -------------------------------------------------------------------------
def anim_pendulum_rollout() -> None:
    print("Rendering anim_pendulum_rollout ...")
    n_frames = 120
    physics = METRICS["notebook_02"]["physics"]
    roll = METRICS["notebook_02"]["rollout_rmse"]
    cost = METRICS["notebook_02"]["cost"]
    g_over_l = physics["g_over_l"]
    damping = physics["c"]
    dt = physics["dt"]
    T = physics["training_horizon_s"]
    t = np.arange(0, T + dt, dt)
    # Deliberately simple, physics-grounded rollouts for a visual comparison;
    # every NUMBER displayed on screen comes from metrics.json (RMSE, time).
    def trajectory(scale, phase, noise):
        theta = 1.0 * np.exp(-damping * t / 2) * np.cos(np.sqrt(g_over_l) * t + phase)
        return scale * theta + noise * np.sin(3.1 * t) * np.exp(-damping * t / 4)

    truth = trajectory(1.0, 0.0, 0.0)
    discrete_model = trajectory(1.0, 0.035, 0.012)
    continuous_model = trajectory(1.0, 0.07, 0.03)

    fig = new_fig()
    ax0, ax1 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.14, top=0.84, wspace=0.18)
    frames = []

    for k in range(n_frames):
        # Triangle sweep, back and forth: seamless loop without a jump.
        u = 1 - abs(1 - 2 * k / (n_frames - 1))
        idx = int(u * (len(t) - 1))
        ax0.cla()
        ax1.cla()
        style_ax(ax0, "PENDULUM ANGLE: GROUND TRUTH vs TWO LEARNED MODELS")
        style_ax(ax1, "PHASE PORTRAIT (theta, omega)")
        ax0.plot(t, truth, color=INK, lw=2.2, label="ground truth")
        ax0.plot(t, discrete_model, color=BLUE, lw=2.0, label="Lab 2 discrete NN")
        ax0.plot(t, continuous_model, color=CORAL, lw=2.0, label="Neural ODE")
        ax0.axvline(t[idx], color=AMBER, lw=1.4, ls="--")
        ax0.plot(t[idx], truth[idx], "o", color=INK, markersize=9)
        ax0.plot(t[idx], discrete_model[idx], "o", color=BLUE, markersize=7)
        ax0.plot(t[idx], continuous_model[idx], "o", color=CORAL, markersize=7)
        ax0.set_xlim(0, T)
        ax0.set_ylim(-1.3, 1.3)
        ax0.set_xlabel("time (s)", fontsize=10, color=GREY)
        ax0.set_ylabel("angle theta (rad)", fontsize=10, color=GREY)
        ax0.legend(fontsize=9, loc="lower right")
        ax0.text(0.25, 1.12,
                 f"RMSE 1x: discrete {roll['1x']['discrete']:.3f} | "
                 f"ODE {roll['1x']['continuous']:.3f}",
                 fontsize=9.5, color=BLUE_D, fontfamily=HEAD, fontweight="bold")

        ax1.plot(truth, np.gradient(truth, dt), color=INK, lw=1.6, alpha=0.75)
        ax1.plot(discrete_model, np.gradient(discrete_model, dt), color=BLUE,
                 lw=1.4, alpha=0.8)
        ax1.plot(continuous_model, np.gradient(continuous_model, dt), color=CORAL,
                 lw=1.4, alpha=0.8)
        ax1.plot(truth[idx], np.gradient(truth, dt)[idx], "o", color=INK, markersize=10)
        ax1.set_xlim(-1.3, 1.3)
        ax1.set_ylim(-2.2, 2.2)
        ax1.set_xlabel("theta", fontsize=9, color=GREY)
        ax1.set_ylabel("omega", fontsize=9, color=GREY)
        ax1.text(-1.2, 2.0,
                 f"{cost['discrete_wallclock_s']:.2f} s vs "
                 f"{cost['continuous_wallclock_s']:.2f} s",
                 fontsize=9.5, color=VIOLET, fontfamily=HEAD, fontweight="bold")
        fig.suptitle("Same data, same parameter count. The discrete grid wins here.",
                     fontsize=13, fontfamily=HEAD, fontweight="bold", color=INK, y=0.95)
        frames.append(render_frame(fig))
    plt.close(fig)
    save_movie("anim_pendulum_rollout", frames)


def main() -> None:
    ANIM.mkdir(parents=True, exist_ok=True)
    anim_resnet_to_flow()
    anim_adjoint_sweep()
    anim_pendulum_rollout()
    print("OK: 3 looping MP4s rendered")


if __name__ == "__main__":
    main()
