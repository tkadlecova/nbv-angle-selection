"""Design printed test cylinders and predict VSR's gain BEFORE printing.

Each design is a cross-section of a cylinder with the diameter of the
printed one (29.7 mm = 410 px at 72.6 um/px), metal inserts and voids taken
from the training distribution of the paper:
  - inserts 10-30 px thick (0.7-2.2 mm), 100-200 px long (7-15 mm),
    in the central box, horizontal / vertical / one oblique,
  - 2-5 voids, radius 5-18 px (diameter 0.7-2.6 mm), in the central box.

For every design, all 36 scout angles are evaluated (the real scan has 720
projections, so every scout can be measured), and the design is also rotated
by -10..+10 deg to show how sensitive the prediction is to how the part is
mounted relative to the 0 deg projection.

    python design_phantoms.py --models seq_ranker_ens1.pt seq_ranker_ens2.pt seq_ranker_ens3.pt
"""
import argparse
import itertools
import json
import os

import numpy as np
from scipy.ndimage import rotate as nd_rotate
from skimage.draw import disk, polygon

from real_data_validation import (ACTION_SIZE, IMAGE_SIZE, ANGLES_RANGE, FIXED, REF,
                                  generate_sinogram_transmission, visibility_matrix,
                                  score_sets, load_vsr, ranker_one_shot)

UM = 72.6                     # um per pixel
N = IMAGE_SIZE
C = (N - 1) / 2
R_BODY = 205                  # px, 29.7 mm diameter like the printed cylinder

# (row, col) image coordinates; angle 0 = long axis horizontal in the image.
# bar: (centre_row, centre_col, thickness, length, angle_deg); void: (row, col, r)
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
    # elliptical body like half of the training parts: semi-axes 220 x 150 px (16.0 x 10.9 mm)
    "D6_ellipse_vertical": dict(
        ellipse=(220, 150), bars=[(256, 200, 22, 140, 90)],
        voids=[(240, 280, 12), (300, 330, 15), (200, 380, 8), (290, 110, 8)]),
}


def bar_mask(r, c, w, h, ang):
    a = np.radians(ang)
    cor = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rc = cor @ R.T
    m = np.zeros((N, N), bool)
    pr, pc = polygon(rc[:, 0] + r, rc[:, 1] + c, shape=(N, N))
    m[pr, pc] = True
    return m


def build(design, ratio, rot=0.0, mu_p=0.5):
    yy, xx = np.mgrid[:N, :N]
    th0 = np.radians(rot)
    if "ellipse" in design:                       # (semi-axis along x, along y) in px
        ax_, ay_ = design["ellipse"]
        dr, dc = yy - C, xx - C                   # rotate grid back by rot
        u = dc * np.cos(th0) - dr * np.sin(th0)
        v = dr * np.cos(th0) + dc * np.sin(th0)
        body = (u / ax_) ** 2 + (v / ay_) ** 2 <= 1
    else:
        body = np.hypot(yy - C, xx - C) <= R_BODY
    mu = np.zeros((N, N), np.float32)
    mu[body] = mu_p
    th = np.radians(rot)
    def rp(r, c):                      # rotate a point about the centre
        dr, dc = r - C, c - C
        return (C + dr * np.cos(th) - dc * np.sin(th), C + dr * np.sin(th) + dc * np.cos(th))
    for (r, c, w, h, a) in design["bars"]:
        r2, c2 = rp(r, c)
        mu[bar_mask(r2, c2, w, h, a + rot)] = mu_p * ratio
    voids = np.zeros((N, N), np.int32)
    for k, (r, c, rad) in enumerate(design["voids"], 1):
        r2, c2 = rp(r, c)
        rr, cc = disk((r2, c2), rad, shape=(N, N))
        assert (mu[rr, cc] == mu_p).all(), "void overlaps metal or leaves body"
        mu[rr, cc] = 0
        voids[rr, cc] = k
    return mu, voids


def evaluate(models, mu, voids):
    V = visibility_matrix(mu, voids, mu > 1.5)
    sino = np.stack([generate_sinogram_transmission(mu, [t])[0]
                     for t in ANGLES_RANGE]).astype(np.float32)
    out = {"VSR": [], **{k: [] for k in FIXED}, "random": []}
    for sc in range(ACTION_SIZE):
        rem = [x for x in range(ACTION_SIZE) if x != sc]
        S = score_sets(V, sc, np.array(list(itertools.combinations(rem, 3))))
        opt = S.max()
        if opt <= 0:
            continue
        sel = sorted(ranker_one_shot(models, sino, sc))
        out["VSR"].append(score_sets(V, sc, np.array([sel]))[0] / opt)
        out["random"].append(S.mean() / opt)
        for k, off in FIXED.items():
            t = np.array([[(sc + o) % ACTION_SIZE for o in off]])
            out[k].append(score_sets(V, sc, t)[0] / opt)
    return {k: np.array(v) for k, v in out.items()}


def main(a):
    models = load_vsr(a.models)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    letters = dict(zip("ABCDEF", DESIGNS))
    closed = {}
    for item in a.closed:                       # e.g. A:H4  ->  design A, hole 4 closed
        L, h = item.upper().split(":")
        closed.setdefault(letters[L], set()).add(int(h.lstrip("H")))
    designs = [letters[L] for L in a.only] if a.only else a.designs
    for name in designs:
        d = dict(DESIGNS[name])
        if name in closed:
            d["voids"] = [v for i, v in enumerate(d["voids"], 1) if i not in closed[name]]
            print(f"{name}: closed holes {sorted(closed[name])}, {len(d['voids'])} voids left")
        res[name] = {}
        for ratio in a.ratios:
            for rot in a.rots:
                e = evaluate(models, *build(d, ratio, rot))
                dlt = e["VSR"] - e[REF]
                res[name][f"{ratio:g}|{rot:g}"] = dict(
                    vsr=float(e["VSR"].mean()), ref=float(e[REF].mean()),
                    delta=float(dlt.mean()), wins=float((dlt > 1e-9).mean()),
                    best_fixed=max(FIXED, key=lambda k: e[k].mean()),
                    best_fixed_eff=float(max(e[k].mean() for k in FIXED)))
                r = res[name][f"{ratio:g}|{rot:g}"]
                print(f"{name:<24} ratio {ratio:>4g} rot {rot:+4g}: VSR {r['vsr']*100:5.1f} "
                      f"ref {r['ref']*100:5.1f}  delta {r['delta']*100:+5.1f} pp  "
                      f"wins {r['wins']*100:3.0f} %  best fixed {r['best_fixed']} "
                      f"{r['best_fixed_eff']*100:.1f}", flush=True)
    json.dump(res, open(os.path.join(a.out, "predictions.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(DESIGNS), figsize=(3.3 * len(DESIGNS), 3.6))
    for axi, (name, d) in zip(ax, DESIGNS.items()):
        mu, _ = build(d, 15.0)
        axi.imshow(np.minimum(mu, 1.0), cmap="gray")
        axi.set_title(name.replace("_", " "), fontsize=9)
        axi.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "designs.png"), dpi=140)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--ratios", nargs="+", type=float, default=[15.0])
    p.add_argument("--rots", nargs="+", type=float, default=[0.0])
    p.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    p.add_argument("--only", nargs="+", default=[], help="design letters, e.g. A D F")
    p.add_argument("--closed", nargs="+", default=[],
                   help="holes that did not print, e.g. A:H4 D:H4 (numbering as in the drawings)")
    p.add_argument("--out", default="designs")
    main(p.parse_args())
