#!/usr/bin/env python3
"""Figure and video of the Lorenz example.

    limbox_lorenz 130 lorenz.csv
    python3 plot_lorenz.py lorenz.csv lorenz.png [lorenz.mp4]

SPDX-License-Identifier: MIT
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from scipy.interpolate import CubicSpline

RUNS = ["FloatFloat", "double", "96 bits", "128 bits", "192 bits"]
COLORS = ["#ff8a3d", "#ff4d6d", "#b388ff", "#4cc9f0", "#80ed99"]


def load(path):
    with open(path) as f:
        names = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    column = {name: data[:, i] for i, name in enumerate(names)}
    points = {r: np.stack([column[f"{r} {c}"] for c in "xyz"], 1) for r in RUNS + ["reference"]}
    return column["t"], points


def lost(t, run, reference):
    far = np.nonzero(np.linalg.norm(run - reference, axis=1) > 1.0)[0]
    return t[far[0]] if far.size else None


def figure(t, points, out):
    ref = points["reference"]
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(12, 8.5), sharex=True)
    for ax, run, color in zip(axes, RUNS, COLORS):
        end = lost(t, points[run], ref)
        ax.plot(t, ref[:, 0], color="0.45", lw=0.7)
        ax.plot(t, points[run][:, 0], color=color, lw=0.9)
        label = f"{run}: right up to t = {t[-1]:.0f}" if end is None else f"{run}: lost at t = {end:.0f}"
        if end is not None:
            ax.axvline(end, color=color, ls="--", lw=1.2)
        ax.set_title(label, loc="left", fontsize=11, color=color)
        ax.set_yticks([])
    axes[-1].set_xlabel("time (x(t) of the Lorenz system; in grey, the 256 bit reference)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def video(t, points, out, frames=1800):
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.set_facecolor("black")
    ax.set_axis_off()
    ax.set(xlim=(-18, 18), ylim=(-22, 22), zlim=(8, 44))
    shown = ["double", "96 bits", "reference"]
    colors = {"double": "#ff4d6d", "96 bits": "#4cc9f0", "reference": "#ffffff"}
    names = {"double": "double", "96 bits": "limbox 96 bits", "reference": "limbox 256 bits"}
    tails = {r: ax.plot([], [], [], color=colors[r], lw=1.1, alpha=0.8)[0] for r in shown}
    heads = {r: ax.plot([], [], [], "o", color=colors[r], ms=7)[0] for r in shown}
    for k, r in enumerate(shown):
        fig.text(0.03, 0.93 - 0.055 * k, names[r], color=colors[r], fontsize=13)
    clock = fig.text(0.97, 0.05, "", color="white", fontsize=13, ha="right")
    # Smooth curves between the samples, which are too far apart for the eye.
    fine = np.linspace(t[0], t[-1], 16 * (len(t) - 1) + 1)
    points = {r: CubicSpline(t, points[r])(fine) for r in shown}
    t = fine
    tail = int(np.searchsorted(t, 4.0))
    # Slow enough to follow the heads, around the two moments that matter: when
    # double leaves the reference, then when 96 bits do.
    half = frames // 2
    times = np.concatenate([np.linspace(36, 50, half), np.linspace(72, 86, frames - half)])
    writer = FFMpegWriter(fps=30, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    with writer.saving(fig, out, dpi=100):
        for f, now in enumerate(times):
            i = int(np.searchsorted(t, now))
            for r in shown:
                p = points[r][max(0, i - tail) : i + 1]
                tails[r].set_data_3d(p[:, 0], p[:, 1], p[:, 2])
                heads[r].set_data_3d(p[-1:, 0], p[-1:, 1], p[-1:, 2])
            ax.view_init(elev=18, azim=-60 + 0.05 * f)
            clock.set_text(f"t = {now:5.1f}")
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    time, runs = load(sys.argv[1])
    figure(time, runs, sys.argv[2])
    if len(sys.argv) > 3:
        video(time, runs, sys.argv[3])
