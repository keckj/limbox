#!/usr/bin/env python3
"""Draws the charts of the documentation from docs/data/*.csv.

    python3 tools/plot_docs.py

Each chart is written twice in docs/media, for the light and the dark theme.
"""
import csv
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
MEDIA = ROOT / "docs" / "media"

THEMES = {
    "light": dict(ink="#191919", muted="#666666", grid="#e4e4e4", blue="#257de0", orange="#f47230", aqua="#00b894"),
    "dark": dict(ink="#efefef", muted="#9c9c9c", grid="#3a3a3a", blue="#338ced", orange="#e76624", aqua="#00a888"),
}


def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def style(theme):
    plt.rcParams.update({
        "svg.fonttype": "none", "svg.hashsalt": "limbox", "font.family": "sans-serif",
        "font.sans-serif": ["Roboto", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
        "text.color": theme["ink"], "axes.labelcolor": theme["muted"], "axes.edgecolor": theme["grid"],
        "xtick.color": theme["muted"], "ytick.color": theme["muted"], "grid.color": theme["grid"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })


def plain(value, _=None):
    """1e6 Mop/s reads better as 1T, and so on."""
    for limit, suffix in ((1e6, "T"), (1e3, "G"), (1, "M"), (1e-3, "k")):
        if value >= limit:
            return f"{value / limit:g}{suffix}"
    return f"{value:g}"


def save(fig, name, mode):
    fig.savefig(MEDIA / f"{name}_{mode}.svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


def throughput(theme, mode):
    rows = read("throughput.csv")
    ops = [("add", "add"), ("mul", "mul"), ("div", "div"), ("sqrt", "sqrt"), ("exp", "exp"), ("sincos", "sincos")]
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex=True, sharey=True, layout="constrained")
    for ax, (op, title) in zip(axes.flat, ops):
        points = [r for r in rows if r["op"] == op]
        bits = [int(r["bits"]) for r in points]
        for column, color, label in (("gpu_mops", theme["blue"], "limbox, RTX 5090"),
                                     ("mpfr_mops", theme["orange"], "MPFR, one CPU core")):
            ax.plot(bits, [float(r[column]) for r in points], color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([64, 128, 256, 384, 512])
    for ax in axes[1]:
        ax.set_xlabel("precision (bits)")
    for ax in axes[:, 0]:
        ax.set_ylabel("operations per second")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2)
    save(fig, "perf_throughput", mode)


def campary(theme, mode):
    rows = read("campary.csv")
    labels = [f"{r['limbox_bits']} bits vs {r['campary']}" for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(9, 3), sharey=True, sharex=True, layout="constrained")
    for ax, op in zip(axes, ("add", "mul", "div", "sqrt")):
        values = [float(r[op]) for r in rows]
        ax.hlines(range(len(rows)), 1, values, color=theme["blue"], lw=2)
        ax.plot(values, range(len(rows)), "o", color=theme["blue"], ms=6)
        for y, v in enumerate(values):
            ax.annotate(f"{v:g}x", (v, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=theme["muted"])
        ax.set_title(op, loc="left", fontsize=11, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(1, 400)
        ax.set_xticks([1, 10, 100], ["1x", "10x", "100x"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].invert_yaxis()
    fig.supxlabel("speed of limbox / speed of CAMPARY", fontsize=10, color=theme["muted"])
    save(fig, "perf_campary", mode)


def floatfloat(theme, mode):
    ff = read("floatfloat.csv")
    ff = [r for r in ff if r["op"] != "sqr"]
    limb = {r["op"]: float(r["gpu_mops"]) for r in read("throughput.csv") if r["bits"] == "64"}
    series = (("FloatFloat (48 bits)", theme["blue"], "o", [float(r["floatfloat_mops"]) for r in ff]),
              ("double (53 bits)", theme["orange"], "s", [float(r["double_mops"]) for r in ff]),
              ("Float<2> (64 bits)", theme["aqua"], "D", [limb[r["op"]] for r in ff]))
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    y = range(len(ff))
    ax.hlines(y, [min(s[3][i] for s in series) for i in y], [max(s[3][i] for s in series) for i in y],
              color=theme["grid"], lw=2)
    for label, color, marker, values in series:
        ax.plot(values, y, marker, color=color, ms=8, label=label)
    ax.set_yticks(y, [r["op"] for r in ff])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("operations per second, RTX 5090")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside upper left", ncols=3)
    save(fig, "perf_floatfloat", mode)


def lorenz(theme, mode):
    rows = read("lorenz.csv")
    bits = [int(r["label"].split("(")[1].split()[0]) for r in rows]
    times = [float(r["t"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    # A rounding error of 2^-p grows like exp(0.9 t).
    ax.plot([40, 200], [p * math.log(2) / 0.9 for p in (40, 200)], color=theme["muted"], lw=1.5, ls="--",
            label=r"$p\,\ln 2 / 0.9$")
    ax.plot(bits[:-1], times[:-1], "o-", color=theme["blue"], lw=2, ms=8, label="measured")
    # The last one had not diverged when the run ended.
    ax.plot(bits[-1], times[-1], "^", color=theme["blue"], ms=9, label="beyond the end of the run")
    for p, t, row in zip(bits, times, rows):
        name = row["label"].split(" (")[0]
        below = name == "FloatFloat"
        ax.annotate(name, (p, t), xytext=(6, -12 if below else -4), textcoords="offset points", fontsize=9)
    ax.set_xlim(40, 215)
    ax.set_xlabel("bits of precision")
    ax.set_ylabel("time within 1 of the reference")
    ax.legend(loc="upper left")
    save(fig, "lorenz_horizon", mode)


def pseudospectrum(theme, mode):
    rows = read("pseudospectrum.csv")
    r = [float(p["abs_z"]) for p in rows]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(r, [float(p["reference"]) for p in rows], color=theme["muted"], lw=1.5, ls="--",
            label="reference, 120 digits")
    ax.plot(r, [float(p["float4"]) for p in rows], color=theme["blue"], lw=2, label="Float<4>")
    ax.plot(r, [float(p["double"]) for p in rows], color=theme["orange"], lw=2, label="double")
    ax.set_ylim(-50, 1)
    ax.set_xlabel("|z|")
    ax.set_ylabel(r"$\log_{10}\,\sigma_{\min}(zI - A)$")
    ax.legend(loc="lower right")
    save(fig, "pseudospectrum_curve", mode)


if __name__ == "__main__":
    for mode, theme in THEMES.items():
        style(theme)
        for chart in (throughput, campary, floatfloat, lorenz, pseudospectrum):
            chart(theme, mode)
