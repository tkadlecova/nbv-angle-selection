"""Figure 6 of the manuscript (experimental validation on printed parts), plus a
summary plot of the per-part results that is not in the paper.

Reads the output folders of real_data_validation.py (summary.json and
row<R>_arrays.npz in each) and draws

  Figure 6  cross-sections of all parts at the evaluated row, side by side.
            --fig6 design (default): printed design (STL cross-section, registered
            to the measurement), measured FBP with its metal artefacts, and the
            segmented ground truth; --fig6 twin: ground truth and FBP;
            --fig6 mar: FBP over MAR with outlines
  Figure 7  (not in the paper) (a) VSR - (+45/90/135) with 95 % CI against the largest deviation of
            an insert from the nearest scanner axis; (b) efficiency of VSR and of
            the fixed protocol for each part

Usage (from the folder with the result folders):

    python fig_real_validation.py
    python fig_real_validation.py --parts P1:real_val_3_region P2:real_val_2_region ... --out figs

Default parts follow Table 6; P7 is the cylinder outside the training ranges.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label
from skimage.measure import find_contours

DEFAULT_PARTS = [                # label:folder[:design]
    "P1:real_val_3_region:D6_ellipse_vertical", "P2:real_val_2_region:D3_two_parallel",
    "P3:real_val_4_region:D1_one_horizontal", "P4:real_val_1_region:D5_thick_vertical",
    "P5:real_val_5_region:D2_horizontal_vertical", "P6:real_val_6_region:D4_H_V_oblique",
    "P7:real_val_mimo_region:D0_earlier",
]
OUT_OF_RANGE = {"P7"}            # parts outside the training ranges (open marker)
VSR_KEY = "VSR (raw scout)"
REF_KEY = "+45/90/135"

# validated categorical slots 1-2 (light surface) and text inks
C_VSR, C_REF = "#257de0", "#f47230"
C_VOID, C_METAL = "#f47230", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"

plt.rcParams.update({
    # Liberation Serif where installed (Linux), Times New Roman on Windows
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "savefig.dpi": 300,
})


# Printed designs (design_phantoms.py, px at 72.6 um, (row, col) image coords;
# bar: (row, col, thickness, length, angle), void: (row, col, radius)).
# They are rendered with the rounded mm values of the drawings / STEP files.
DESIGNS = {
    "D1_one_horizontal": dict(
        bars=[(256, 256, 20, 180, 0)],
        voids=[(205, 225, 10), (305, 290, 14), (256, 385, 8), (180, 330, 6)]),
    "D2_horizontal_vertical": dict(
        bars=[(200, 250, 18, 170, 0), (300, 340, 18, 150, 90)],
        voids=[(255, 210, 12), (150, 300, 8), (340, 250, 15), (300, 400, 7)]),
    "D3_two_parallel": dict(
        bars=[(195, 256, 16, 190, 0), (320, 256, 16, 190, 0)],
        voids=[(258, 200, 12), (258, 320, 9), (130, 256, 7), (375, 300, 14)]),
    "D4_H_V_oblique": dict(
        bars=[(180, 250, 16, 160, 0), (290, 170, 16, 140, 90), (310, 320, 16, 140, 35)],
        voids=[(240, 250, 11), (370, 230, 8), (230, 360, 14), (130, 330, 6)]),
    "D5_thick_vertical": dict(
        bars=[(256, 220, 28, 190, 90)],
        voids=[(240, 290, 13), (300, 160, 9), (170, 300, 7), (330, 330, 16)]),
    "D6_ellipse_vertical": dict(
        ellipse=(220, 150), bars=[(256, 200, 22, 140, 90)],
        voids=[(240, 280, 12), (300, 330, 15), (200, 380, 8), (290, 110, 8)]),
}
DESIGN_UM, DESIGN_C, D_BODY_MM = 72.6, 255.5, 29.7

# Designs given directly in mm (x right, y up, angles CCW): the earlier cylinder,
# read from Pripravek_phd.step (body 10 mm, printed scaled; the scale is taken
# from the measured body, so only the proportions matter). Slots 0.5 x 5 mm.
DESIGNS_MM = {
    "D0_earlier": dict(body=(5.0, 5.0),
                       bars=[(-3.0, 0.0, 5.0, 0.5, 90.0), (0.0, 2.0, 5.0, 0.5, -35.0)],
                       holes=[(2.0, 3.0, 0.5), (3.0, -1.0, 0.75), (-1.0, -3.0, 0.5)]),
}


def design_mm(name):
    """Design in mm as drawn: x right, y up, origin at the axis, angles CCW."""
    if name in DESIGNS_MM:
        return {k_: list(v) if isinstance(v, list) else v for k_, v in DESIGNS_MM[name].items()}
    d = DESIGNS[name]
    mm = DESIGN_UM / 1000.0
    r1 = lambda v: round(float(v), 1)
    xy = lambda r, c: (r1((c - DESIGN_C) * mm), r1((DESIGN_C - r) * mm))
    bars = [(*xy(r, c), r1(h * mm), r1(w * mm), a) for (r, c, w, h, a) in d["bars"]]
    holes = [(*xy(r, c), r1(2 * rad * mm) / 2) for (r, c, rad) in d["voids"]]
    body = ((r1(d["ellipse"][0] * mm), r1(d["ellipse"][1] * mm)) if "ellipse" in d
            else (D_BODY_MM / 2, D_BODY_MM / 2))
    return dict(body=body, bars=bars, holes=holes)


def render_design(des, n, k, theta, tx=0.0, ty=0.0, metal_only=False):
    """Label image in the slice grid (k mm/px): 1 polymer, 2 metal, 3 void.
    The design is rotated CCW by theta [deg] and shifted by (tx, ty) px."""
    from skimage.draw import polygon as _poly
    th = np.radians(theta)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    c0 = (n - 1) / 2
    def to_px(pts):                                    # (x, y) mm -> (row, col) px
        q = pts @ R.T
        return c0 - q[:, 1] / k + ty, c0 + q[:, 0] / k + tx
    lab = np.zeros((n, n), np.uint8)
    if metal_only:
        for (x, y, L, w, a) in des["bars"]:
            ang = np.radians(a)
            u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
            pts = np.array([[x, y] + s1 * L / 2 * u + s2 * w / 2 * v
                            for s1, s2 in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
            rr, cc = to_px(pts)
            pr, pc = _poly(rr, cc, (n, n)); lab[pr, pc] = 2
        return lab
    yy, xx = np.mgrid[:n, :n]
    a_, b_ = des["body"]
    t = np.linspace(0, 2 * np.pi, 400)
    rr, cc = to_px(np.stack([a_ * np.cos(t), b_ * np.sin(t)], 1))
    pr, pc = _poly(rr, cc, (n, n)); lab[pr, pc] = 1
    for (x, y, L, w, a) in des["bars"]:
        ang = np.radians(a)
        u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
        pts = np.array([[x, y] + s1 * L / 2 * u + s2 * w / 2 * v
                        for s1, s2 in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
        rr, cc = to_px(pts)
        pr, pc = _poly(rr, cc, (n, n)); lab[pr, pc] = 2
    for (x, y, rad) in des["holes"]:
        rr, cc = to_px(np.array([[x, y]]))
        lab[np.hypot(yy - rr[0], xx - cc[0]) <= rad / k] = 3
    return lab


def register_design(des, metal, voids, k):
    """Rotation and shift of the design that best matches the measured slice:
    overlap of the inserts, plus the voids to resolve symmetric layouts."""
    n = metal.shape[0]
    from scipy.ndimage import binary_dilation, center_of_mass
    vd = binary_dilation(voids > 0, iterations=4)
    cm_meas = np.array(center_of_mass(metal))
    c0 = (n - 1) / 2
    hxy = np.array([[x, y] for (x, y, _) in des["holes"]])
    def score(theta):
        m0 = render_design(des, n, k, theta, metal_only=True) == 2
        ty, tx = cm_meas - np.array(center_of_mass(m0))
        m = render_design(des, n, k, theta, tx, ty, metal_only=True) == 2
        iou = (m & metal).sum() / max((m | metal).sum(), 1)
        # hole centres falling on measured voids (closed holes simply miss)
        th = np.radians(theta)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        q = hxy @ R.T
        rr = np.clip(np.round(c0 - q[:, 1] / k + ty).astype(int), 0, n - 1)
        cc = np.clip(np.round(c0 + q[:, 0] / k + tx).astype(int), 0, n - 1)
        hit = vd[rr, cc].mean() if len(hxy) else 0.0
        return iou + 0.5 * hit, tx, ty
    best = max(((score(t), t) for t in np.arange(0, 360, 2.0)), key=lambda z: z[0][0])
    t0 = best[1]
    best = max(((score(t), t) for t in np.arange(t0 - 2, t0 + 2.01, 0.25)),
               key=lambda z: z[0][0])
    (sc, tx, ty), th = best
    return th % 360, tx, ty, sc


def mirrored(des):
    """The design seen from the other end (part placed upside down)."""
    return dict(body=des["body"],
                bars=[(-x, y, L, w, 180.0 - a) for (x, y, L, w, a) in des["bars"]],
                holes=[(-x, y, r) for (x, y, r) in des["holes"]])


def insert_angles(metal, min_px=30):
    """Long-axis angle of each metal component (0 deg = horizontal, 90 = vertical),
    same convention as real_data_validation.py."""
    lab, k = label(metal)
    out = []
    for l in range(1, k + 1):
        r, c = np.nonzero(lab == l)
        if len(r) < min_px:
            continue
        w, v = np.linalg.eigh(np.cov(np.vstack([r, c])))
        dr, dc = v[:, 1]
        out.append(np.degrees(np.arctan2(-dr, dc)) % 180)
    return out


def max_deviation(angles):
    """Largest deviation of any insert from the nearest scanner axis [deg]."""
    return max(abs((a + 45) % 90 - 45) for a in angles) if angles else np.nan


def load_part(label_, folder, row):
    with open(os.path.join(folder, "summary.json")) as f:
        summ = json.load(f)
    key = f"row{row}" if f"row{row}" in summ else next(k for k in summ if k.startswith("row"))
    q3 = summ[key]["Q3"]["V_meas"]
    arr = np.load(os.path.join(folder, f"{key}_arrays.npz"))
    k = summ[key].get("geometry", {}).get("mm_per_px", DESIGN_UM / 1000.0)
    vsr, ref = q3[VSR_KEY], q3[REF_KEY]
    ang = insert_angles(arr["metal"])
    return dict(label=label_, k=k, design=None,
                rec=arr["rec"], rec_mar=arr["rec_mar"], twin=arr["twin"],
                metal=arr["metal"].astype(bool),
                voids=arr["voids"], dev=max_deviation(ang), angles=ang,
                vsr=vsr["mean"] * 100, ref=ref["mean"] * 100,
                delta=vsr["delta_vs_ref"] * 100,
                ci=[c * 100 for c in vsr["delta_ci95"]],
                wins=vsr["wins_vs_ref"], n_scouts=None)


def _crop(ax, rec, lvl):
    """Square crop around the object, the same scale in every panel."""
    ys, xs = np.nonzero(rec > 0.4 * lvl)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    h = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 8
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy + h, cy - h)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


def fig6(parts, path, style="twin"):
    """Seven parts side by side.
    style="twin": top = ground truth (segmented geometry, no artefacts),
                  bottom = measured FBP with its metal artefacts.
    style="mar":  top = measured FBP, bottom = FBP after metal artefact
                  reduction with the segmentation outlined."""
    n = len(parts)
    nrow = 3 if style == "design" else 2
    fig, axs = plt.subplots(nrow, n, figsize=(7.0, {2: 2.5, 3: 3.55}[nrow] if style != "mar"
                                              else 2.55), squeeze=False)
    for j, p in enumerate(parts):
        rec, metal, voids = p["rec"], p["metal"], p["voids"]
        nn = rec.shape[0]
        yy, xx = np.mgrid[:nn, :nn]
        core = (np.hypot(xx - nn / 2, yy - nn / 2) < 0.2 * nn) & ~metal & (voids == 0)
        lvl = np.median(rec[core])
        a0, a1 = axs[0, j], axs[1, j]
        if style == "design":
            grey = np.array([0.15, 0.62, 1.0, 0.0])          # air, polymer, metal, void
            if p["design"] is not None:
                a0.imshow(grey[p["design"]], cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest")
            else:
                a0.imshow(np.ones_like(rec), cmap="gray", vmin=0, vmax=1)
                a0.text(0.5, 0.5, "earlier print\n(design not shown)", ha="center",
                        va="center", fontsize=7, color=INK2, transform=a0.transAxes)
            a1.imshow(rec, cmap="gray", vmin=-0.3 * lvl, vmax=1.8 * lvl,
                      interpolation="lanczos")
            gt = np.ones(metal.shape, np.uint8) * 0
            gt[p["twin"] > 0.3 * np.median(p["twin"][core])] = 1
            gt[metal] = 2
            gt[voids > 0] = 3
            a2 = axs[2, j]
            a2.imshow(grey[gt], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            _crop(a2, rec, lvl)
        elif style == "twin":
            tw = p["twin"]
            lvl_t = np.median(tw[core])
            a0.imshow(tw, cmap="gray", vmin=-0.3 * lvl_t, vmax=1.8 * lvl_t,
                      interpolation="lanczos")
            a1.imshow(rec, cmap="gray", vmin=-0.3 * lvl, vmax=1.8 * lvl,
                      interpolation="lanczos")
        else:
            rec_mar = p["rec_mar"]
            lvl_m = np.median(rec_mar[core])
            a0.imshow(rec, cmap="gray", vmin=-0.3 * lvl, vmax=1.8 * lvl,
                      interpolation="lanczos")
            a1.imshow(rec_mar, cmap="gray", vmin=-0.3 * lvl_m, vmax=1.8 * lvl_m,
                      interpolation="lanczos")
            for c in find_contours(metal.astype(float), 0.5):
                a1.plot(c[:, 1], c[:, 0], color=C_METAL, lw=0.6)
            for c in find_contours((voids > 0).astype(float), 0.5):
                a1.plot(c[:, 1], c[:, 0], color=C_VOID, lw=0.8)
        _crop(a0, rec, lvl)
        _crop(a1, rec, lvl)
        star = "*" if p["label"] in OUT_OF_RANGE else ""
        a0.set_title(f"{p['label']}{star}\n{p['dev']:.1f}°", fontsize=8, color=INK, pad=2,
                     linespacing=1.1)
    if style == "design":
        axs[0, 0].set_ylabel("design (STL)", fontsize=8, color=INK, labelpad=2)
        axs[1, 0].set_ylabel("measured (FBP)", fontsize=8, color=INK, labelpad=2)
        axs[2, 0].set_ylabel("ground truth", fontsize=8, color=INK, labelpad=2)
        fig.tight_layout(pad=0.3, w_pad=0.15, h_pad=0.15)
    elif style == "twin":
        axs[0, 0].set_ylabel("ground truth", fontsize=8, color=INK, labelpad=2)
        axs[1, 0].set_ylabel("measured (FBP)", fontsize=8, color=INK, labelpad=2)
        fig.tight_layout(pad=0.3, w_pad=0.15, h_pad=0.15)
    else:
        axs[0, 0].set_ylabel("FBP", fontsize=8, color=INK, labelpad=2)
        axs[1, 0].set_ylabel("MAR + segmentation", fontsize=8, color=INK, labelpad=2)
        handles = [plt.Line2D([], [], color=C_METAL, lw=1.2, label="metal insert"),
                   plt.Line2D([], [], color=C_VOID, lw=1.2, label="void")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(pad=0.3, w_pad=0.15, h_pad=0.15, rect=(0, 0.06, 1, 1))
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png")
    plt.close(fig)


def fig7(parts, path):
    order = sorted(parts, key=lambda p: p["dev"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                               gridspec_kw=dict(width_ratios=[1.25, 1]))
    # (a) gain vs deviation
    a.axhline(0, color=INK2, lw=0.6)
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_axisbelow(True)
    for p in order:
        oor = p["label"] in OUT_OF_RANGE
        a.errorbar(p["dev"], p["delta"],
                   yerr=[[p["delta"] - p["ci"][0]], [p["ci"][1] - p["delta"]]],
                   fmt="o", ms=6, mfc="white" if oor else C_VSR, mec=C_VSR, mew=1.2,
                   ecolor=C_VSR, elinewidth=1.0, capsize=2.5, zorder=3)
    # direct labels at the ends of the intervals, alternating above and below,
    # so that neighbouring parts a degree or two apart do not collide
    span = max(p["ci"][1] for p in order) - min(p["ci"][0] for p in order)
    for i, p in enumerate(order):
        if i % 2:
            a.text(p["dev"], p["ci"][1] + 0.03 * span, p["label"], fontsize=8, color=INK,
                   ha="center", va="bottom")
        else:
            a.text(p["dev"], p["ci"][0] - 0.03 * span, p["label"], fontsize=8, color=INK,
                   ha="center", va="top")
    a.set_xlabel("largest deviation of an insert from a scanner axis (°)")
    a.set_ylabel("VSR − (+45/90/135°) (pp)")
    a.set_xlim(-2, max(p["dev"] for p in order) + 6)
    a.set_ylim(min(p["ci"][0] for p in order) - 0.14 * span,
               max(p["ci"][1] for p in order) + 0.14 * span)
    a.set_title("(a)", loc="left", fontsize=9, color=INK)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

    # (b) dumbbell: efficiency per part
    ys = np.arange(len(order))[::-1]
    for y, p in zip(ys, order):
        b.plot([p["ref"], p["vsr"]], [y, y], color=GRID, lw=2.0, zorder=1, solid_capstyle="round")
        b.scatter(p["ref"], y, s=34, color=C_REF, edgecolor="white", lw=1.2, zorder=3)
        b.scatter(p["vsr"], y, s=34, color=C_VSR, edgecolor="white", lw=1.2, zorder=3)
    b.set_yticks(ys)
    b.set_yticklabels([p["label"] + ("*" if p["label"] in OUT_OF_RANGE else "") for p in order])
    b.set_xlim(0, 100)
    b.set_xlabel("efficiency (% of optimum)")
    b.grid(axis="x", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.scatter([], [], s=34, color=C_VSR, label="VSR")
    b.scatter([], [], s=34, color=C_REF, label="+45/90/135°")
    b.legend(loc="upper left", frameon=False, fontsize=8, handletextpad=0.2,
             borderaxespad=0.1)
    b.set_title("(b)", loc="left", fontsize=9, color=INK)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=DEFAULT_PARTS,
                    help="label:folder pairs, in table order")
    ap.add_argument("--row", type=int, default=1024)
    ap.add_argument("--fig6", choices=["design", "twin", "mar"], default="design",
                    help="design: STL design / measured FBP / ground truth; twin: ground "
                         "truth over measured FBP; mar: FBP over MAR + outlines")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = []
    for item in a.parts:
        bits = item.split(":")
        lab, folder = bits[0], bits[1]
        p = load_part(lab, folder, a.row)
        if len(bits) > 2 and (bits[2] in DESIGNS or bits[2] in DESIGNS_MM):
            des = design_mm(bits[2])
            # scale from the body itself: area of the measured body [px] against the
            # area of the designed body [mm^2]; independent of the stored geometry
            tw = p["twin"]
            nn = tw.shape[0]
            yy, xx = np.mgrid[:nn, :nn]
            core = (np.hypot(xx - nn / 2, yy - nn / 2) < 0.2 * nn) & ~p["metal"] & (p["voids"] == 0)
            body_px = (tw > 0.3 * np.median(tw[core])).sum()
            body_mm2 = np.pi * des["body"][0] * des["body"][1]
            k_body = float(np.sqrt(body_mm2 / body_px))
            print(f"{lab:<4} scale: {k_body * 1000:.1f} um/px from the body area "
                  f"(stored in summary.json: {p['k'] * 1000:.1f} um/px)")
            p["k"] = k_body
            fits = []
            for flip in (False, True):
                d_ = mirrored(des) if flip else des
                fits.append((register_design(d_, p["metal"], p["voids"], p["k"]), flip, d_))
            (th, tx, ty, sc), flip, des = max(fits, key=lambda z: z[0][3])
            p["design"] = render_design(des, p["rec"].shape[0], p["k"], th, tx, ty)
            print(f"{lab:<4} design {bits[2]} registered: rotation {th:.2f} deg"
                  f"{', mirrored (part upside down)' if flip else ''}, "
                  f"shift ({tx:+.1f}, {ty:+.1f}) px, score {sc:.2f} (1.5 = perfect)")
        parts.append(p)
        print(f"{lab:<4} {folder:<26} inserts {', '.join(f'{x:.1f}' for x in p['angles'])} deg "
              f"-> max deviation {p['dev']:.1f} deg; VSR {p['vsr']:.1f} %, ref {p['ref']:.1f} %, "
              f"delta {p['delta']:+.1f} pp [{p['ci'][0]:+.1f}, {p['ci'][1]:+.1f}]")
    fig6(parts, os.path.join(a.out, "fig6_printed_parts"), style=a.fig6)
    fig7(parts, os.path.join(a.out, "fig7_real_results"))
    print(f"Saved {a.out}/fig6_printed_parts.pdf/.png and {a.out}/fig7_real_results.pdf/.png")


if __name__ == "__main__":
    main()
