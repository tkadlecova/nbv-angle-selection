"""Dimensioned drawings of the five test cylinders for the designer (A4 landscape, 1 page each)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon

from design_phantoms import DESIGNS, C, R_BODY, UM

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10})
mm = UM / 1000.0
D_BODY = 29.7   # measured diameter of the printed cylinder
NAMES = {"D1_one_horizontal": ("A", "one horizontal plate"),
         "D2_horizontal_vertical": ("B", "horizontal + vertical plate"),
         "D3_two_parallel": ("C", "two parallel plates"),
         "D4_H_V_oblique": ("D", "horizontal, vertical and 35° plate"),
         "D5_thick_vertical": ("E", "one thick vertical plate"),
         "D6_ellipse_vertical": ("F", "elliptical body, one vertical plate")}
FLAT_DEPTH, FLAT_W = 0.0, 0.0
r1 = lambda v: round(float(v), 1) + 0.0


def to_xy(r, c):
    return (c - C) * mm, (C - r) * mm


def plate_geom(r, c, w, h, a):
    """centre (mm), length, thickness, angle from +x (deg, CCW), corner polygon."""
    x, y = to_xy(r, c)
    L, t = r1(h * mm), r1(w * mm)
    x, y = r1(x), r1(y)
    ang = np.radians(a)
    u = np.array([np.cos(ang), np.sin(ang)])          # long axis
    v = np.array([-np.sin(ang), np.cos(ang)])
    p = np.array([x, y])
    poly = [p + s1 * L / 2 * u + s2 * t / 2 * v for s1, s2 in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    return x, y, L, t, a, np.array(poly)


def dim_line(ax, p0, p1, text, off, horizontal=True):
    """Simple linear dimension between p0 and p1, offset perpendicular by off."""
    if horizontal:
        y = off
        ax.plot([p0[0], p0[0]], [p0[1], y], color="k", lw=0.4)
        ax.plot([p1[0], p1[0]], [p1[1], y], color="k", lw=0.4)
        ax.annotate("", xy=(p0[0], y), xytext=(p1[0], y),
                    arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
        ax.text((p0[0] + p1[0]) / 2, y + 0.25, text, ha="center", va="bottom", fontsize=9)
    else:
        x = off
        ax.plot([p0[0], x], [p0[1], p0[1]], color="k", lw=0.4)
        ax.plot([p1[0], x], [p1[1], p1[1]], color="k", lw=0.4)
        ax.annotate("", xy=(x, p0[1]), xytext=(x, p1[1]),
                    arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
        ax.text(x - 0.25, (p0[1] + p1[1]) / 2, text, ha="right", va="center",
                rotation=90, fontsize=9)


def page(name, d):
    letter, title = NAMES[name]
    R = D_BODY / 2
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0.03, 0.08, 0.55, 0.82])
    # body with flat at +x
    th = np.linspace(0, 2 * np.pi, 720)
    if "ellipse" in d:
        AX, AY = (r1(v * mm) for v in d["ellipse"])
        xs, ys = AX * np.cos(th), AY * np.sin(th)
    else:
        AX = AY = R
        xs, ys = R * np.cos(th), R * np.sin(th)
    flat = (xs > R - FLAT_DEPTH) & (np.abs(ys) < FLAT_W / 2)
    xs = np.where(flat, R - FLAT_DEPTH, xs)
    ax.fill(xs, ys, fc="#f1ead8", ec="k", lw=1.2)
    # centre lines
    for (a, b) in [((-R - 2, 0), (R + 2, 0)), ((0, -R - 2), (0, R + 2))]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="k", lw=0.5, ls=(0, (8, 2, 1, 2)))
    ax.text(R + 2.2, 0, "x", va="center"); ax.text(0, R + 2.2, "y", ha="center")

    rows_p, rows_h = [], []
    for i, b in enumerate(d["bars"], 1):
        x, y, L, t, a, poly = plate_geom(*b)
        ax.add_patch(Polygon(poly, fc="#4d4d4d", ec="k", lw=0.6))
        ax.plot(x, y, "+", color="w", ms=6, mew=0.8)
        ax.annotate(f"P{i}", (x, y), xytext=(x + 0.0, y + (1.6 if a % 180 != 90 else 0)),
                    textcoords="data", ha="center", fontsize=10, weight="bold",
                    color="k" if a % 180 != 90 else "k",
                    xycoords="data") if a % 180 != 90 else \
            ax.text(x + t / 2 + 0.5, y + L / 2 - 0.5, f"P{i}", fontsize=10, weight="bold")
        rows_p.append((f"P{i}", x, y, L, t, a))
    for i, (r, c, rad) in enumerate(d["voids"], 1):
        x, y = to_xy(r, c)
        x, y, D = r1(x), r1(y), r1(2 * rad * mm)
        ax.add_patch(Circle((x, y), D / 2, fc="white", ec="k", lw=0.8))
        ax.plot([x - D / 2 - 0.4, x + D / 2 + 0.4], [y, y], color="k", lw=0.4)
        ax.plot([x, x], [y - D / 2 - 0.4, y + D / 2 + 0.4], color="k", lw=0.4)
        ax.text(x + D / 2 + 0.35, y + D / 2 + 0.1, f"H{i}", fontsize=10, weight="bold")
        rows_h.append((f"H{i}", x, y, D))

    # overall dimensions
    if "ellipse" in d:
        dim_line(ax, (-AX, 0), (AX, 0), f"{2*AX:.1f}", -R - 3.2, horizontal=True)
        dim_line(ax, (0, -AY), (0, AY), f"{2*AY:.1f}", -R - 2.0, horizontal=False)
    else:
        dim_line(ax, (-R, 0), (R, 0), f"Ø{D_BODY:.1f}", -R - 3.2, horizontal=True)
    # flat
    ax.set_xlim(-R - 4, R + 4); ax.set_ylim(-R - 4.5, R + 3.5)
    ax.set_aspect("equal"); ax.axis("off")

    # tables
    tx = fig.add_axes([0.60, 0.08, 0.38, 0.82]); tx.axis("off")
    tx.text(0, 1.0, f"Test cylinder {letter}: {title}", fontsize=14, weight="bold", va="top")
    tx.text(0, 0.95, "Cross-section. All dimensions in mm.\n"
            "Origin = cylinder axis; x right, y up; angles CCW from +x.",
            fontsize=9.5, va="top")
    y0 = 0.84
    tx.text(0, y0, "Slots for metal plates (centre, length × thickness)",
            weight="bold", va="top")
    hdr = ["", "X", "Y", "L", "t", "angle"]
    cols = [0.0, 0.12, 0.27, 0.42, 0.57, 0.72]
    y = y0 - 0.05
    for cx, h in zip(cols, hdr):
        tx.text(cx, y, h, weight="bold", va="top")
    for rp in rows_p:
        y -= 0.04
        vals = [rp[0], f"{rp[1]:+.1f}", f"{rp[2]:+.1f}", f"{rp[3]:.1f}", f"{rp[4]:.1f}",
                f"{rp[5]:g}°"]
        for cx, v in zip(cols, vals):
            tx.text(cx, y, v, va="top")
    y -= 0.08
    tx.text(0, y, "Holes (through, parallel to the axis)", weight="bold", va="top")
    y -= 0.05
    for cx, h in zip(cols[:4], ["", "X", "Y", "Ø"]):
        tx.text(cx, y, h, weight="bold", va="top")
    for rh in rows_h:
        y -= 0.04
        mark = " *" if rh[3] < 1.0 else ""
        for cx, v in zip(cols[:4], [rh[0], f"{rh[1]:+.1f}", f"{rh[2]:+.1f}", f"{rh[3]:.1f}{mark}"]):
            tx.text(cx, y, v, va="top")
    y -= 0.09
    notes = ["Notes",
             (f"1. Body: elliptical cylinder {2*AX:.1f} × {2*AY:.1f} mm, height 50 mm, polymer."
              if "ellipse" in d else f"1. Body Ø{D_BODY:.1f} mm, height 50 mm, polymer."),
             "2. Plate slots and holes go through the full height (STEP models).",
             "3. Slots are nominal plate size L × t; metal strips are inserted",
             "    after printing, as tight as possible (no air gap).",
             "4. Holes stay empty (air) and represent the voids.",
             "5. Tolerance on positions ±0.2 mm; plate angle ±2°.",
             "* Ø < 1.0 mm: may be enlarged to 1.0 mm if not printable",
             "   (report the final value, the prediction is then recomputed)."]
    for k, n in enumerate(notes):
        tx.text(0, y - 0.035 * k, n, va="top", fontsize=9.5, weight="bold" if k == 0 else None)
    return fig


def main():
    with PdfPages("test_cylinders_drawings.pdf") as pdf:
        for name, d in DESIGNS.items():
            fig = page(name, d)
            pdf.savefig(fig)
            fig.savefig(f"drawing_{NAMES[name][0]}.png", dpi=110)
            plt.close(fig)


if __name__ == "__main__":
    main()
