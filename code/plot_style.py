# -*- coding: utf-8 -*-
"""Unified matplotlib style for all Problem B figures (static, print-oriented).

Palette roles follow the validated reference palette (dataviz skill):
  categorical slots 1..8 in fixed order; status colors reserved for state;
  neutral grays for map entities (buildings); recessive grid/axes.
"""
import matplotlib

matplotlib.use("Agg")

# reference palette (light mode)
C = {
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "slot1": "#2a78d6",   # blue
    "slot2": "#eb6834",   # orange
    "slot3": "#1baf7a",   # aqua
    "slot4": "#eda100",   # yellow
    "slot5": "#e87ba4",   # magenta
    "slot6": "#008300",   # green
    "slot7": "#6250d6",   # violet
    "slot8": "#e34948",   # red
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
    "seq100": "#cde2fb",
    "seq300": "#6da7ec",
    "seq500": "#256abf",
    "seq700": "#0d366b",
    "building": "#d6d5ce",   # neutral map entity
    "building_edge": "#898781",
    "shadow": "rgba(0,0,0,0)",
}
# roles used by the problem figures
ROLE = {
    "observable": C["seq100"],       # fill
    "observable_edge": C["slot1"],
    "vehicle": C["slot2"],
    "target": C["slot8"],
    "optimal": C["good"],
    "dispatch": C["ink"],
    "building": C["building"],
    "building_edge": C["building_edge"],
    "unserved": C["slot7"],
}


def setup():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": C["surface"],
        "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.edgecolor": C["axis"],
        "axes.labelcolor": C["ink2"],
        "axes.titlecolor": C["ink"],
        "xtick.color": C["muted"],
        "ytick.color": C["muted"],
        "text.color": C["ink"],
        "grid.color": C["grid"],
        "grid.linewidth": 0.6,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "legend.labelcolor": C["ink2"],
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def draw_field(ax):
    """Draw buildings (gray prisms), dispatch center and vehicles on the field map."""
    from matplotlib.patches import Rectangle
    import common as cm
    for name, x1, x2, y1, y2, h in cm.BUILDINGS:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                               facecolor=ROLE["building"],
                               edgecolor=ROLE["building_edge"],
                               linewidth=0.8, zorder=2))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, name, ha="center", va="center",
                fontsize=8, color=ROLE["building_edge"], zorder=3,
                weight="bold")
    for v, (vx, vy) in cm.VEHICLES.items():
        ax.plot(vx, vy, "o", ms=5, mfc=ROLE["vehicle"], mec="white",
                mew=0.8, zorder=4)
        ax.annotate(v, (vx, vy), textcoords="offset points", xytext=(4, 4),
                    fontsize=8, color=C["ink2"], zorder=4)
    ax.plot(*cm.DISPATCH, "o", ms=4, mfc=ROLE["dispatch"], mec="white",
            mew=0.5, zorder=4)
    ax.annotate("O", cm.DISPATCH, textcoords="offset points",
                xytext=(-10, -10), fontsize=8, color=C["ink2"], zorder=4)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
