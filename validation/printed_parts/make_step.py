"""STEP models of the five test cylinders: body with through-holes for the voids
and through-slots for the metal plates (plates are inserted afterwards).

Dimensions are the rounded values from the drawings (fig_drawings.py).
"""
import cadquery as cq

from design_phantoms import DESIGNS
from fig_drawings import NAMES, plate_geom, to_xy, r1

D_BODY = 29.7
HEIGHT = 50.0


def model(d):
    if "ellipse" in d:
        ax_, ay_ = (r1(v * 0.0726) for v in d["ellipse"])
        body = cq.Workplane("XY").ellipse(ax_, ay_).extrude(HEIGHT)
    else:
        body = cq.Workplane("XY").circle(D_BODY / 2).extrude(HEIGHT)
    cut = None
    for b in d["bars"]:
        x, y, L, t, a, _ = plate_geom(*b)
        s = (cq.Workplane("XY").center(x, y).transformed(rotate=(0, 0, a))
             .rect(L, t).extrude(HEIGHT))
        cut = s if cut is None else cut.union(s)
    for (r, c, rad) in d["voids"]:
        x, y = to_xy(r, c)
        h = cq.Workplane("XY").center(r1(x), r1(y)).circle(r1(2 * rad * 0.0726) / 2).extrude(HEIGHT)
        cut = cut.union(h)
    return body.cut(cut)


def main():
    for name, d in DESIGNS.items():
        letter = NAMES[name][0]
        m = model(d)
        fn = f"test_cylinder_{letter}.step"
        cq.exporters.export(m, fn)
        bb = m.val().BoundingBox()
        print(fn, f"{bb.xlen:.2f} x {bb.ylen:.2f} x {bb.zlen:.2f} mm, faces {len(m.faces().vals())}")


if __name__ == "__main__":
    main()
