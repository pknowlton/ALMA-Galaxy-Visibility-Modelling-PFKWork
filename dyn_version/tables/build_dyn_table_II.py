"""Builder for dyn_table_II.csv (L0 and LI from the dynesty logs, LII copied from dyn_table.csv).

Run from anywhere: python build_dyn_table_II.py
First recomputes the old dyn_table.csv rows from their old inputs as a check, then writes the new table.
"""
import csv
import os
import sys
from math import pi, sqrt, cos, radians, log10

AS = pi / 180.0 / 3600.0
FWHM_FACTOR = 2.354820045
PC_PER_ARCSEC = 9.96e6 * AS  # 9.96 Mpc

TABLES = os.path.dirname(os.path.abspath(__file__)) + os.sep


def blob_peak(F, s):
    return F / (2 * pi * (s * AS) ** 2)


def ring_peak(F, s, R, inc):
    return F / ((2 * pi) ** 1.5 * R * AS * s * AS * cos(radians(inc)))


def g(x):
    return f"{x:.5g}"


def lin(m, p, q):
    """median, err+, err- of 10**x from log-space median and quantile offsets."""
    return 10 ** m, 10 ** (m + p) - 10 ** m, 10 ** m - 10 ** (m - q)


def row_values(lf, ls, ring=None):
    """lf, ls: (ml, med, plus, minus). ring: dict with R, inc tuples (ml, med, plus, minus) or None."""
    f_ml = 10 ** lf[0]
    f_med, f_p, f_m = lin(lf[1], lf[2], lf[3])
    s_ml = 10 ** ls[0]
    s_med, s_p, s_m = lin(ls[1], ls[2], ls[3])

    if ring is None:
        pk = lambda F, s: blob_peak(F, s)
        pk_ml = pk(f_ml, s_ml)
        pk_med = pk(f_med, s_med)

        def shift(df, ds):
            return log10(pk(10 ** (lf[1] + df), 10 ** (ls[1] + ds)) / pk_med)

        up = [shift(lf[2], 0), shift(0, -ls[3])]
        dn = [shift(-lf[3], 0), shift(0, ls[2])]
    else:
        R, inc = ring["R"], ring["inc"]
        pk_ml = ring_peak(f_ml, s_ml, R[0], inc[0])
        pk_med = ring_peak(f_med, s_med, R[1], inc[1])

        def shift(df, ds, dR, di):
            return log10(ring_peak(10 ** (lf[1] + df), 10 ** (ls[1] + ds), R[1] + dR, inc[1] + di) / pk_med)

        up = [shift(lf[2], 0, 0, 0), shift(0, -ls[3], 0, 0), shift(0, 0, -R[3], 0), shift(0, 0, 0, inc[2])]
        dn = [shift(-lf[3], 0, 0, 0), shift(0, ls[2], 0, 0), shift(0, 0, R[2], 0), shift(0, 0, 0, -inc[3])]

    pk_p = pk_med * (10 ** sqrt(sum(x * x for x in up)) - 1)
    pk_m = pk_med * (1 - 10 ** (-sqrt(sum(x * x for x in dn))))

    fw = FWHM_FACTOR
    pc = PC_PER_ARCSEC
    return [
        g(f_ml), g(f_med), g(f_p), g(f_m),
        g(s_ml), g(s_med), g(s_p), g(s_m),
        g(pk_ml), g(pk_med), g(pk_p), g(pk_m),
        g(fw * s_ml), g(fw * s_med), g(fw * s_p), g(fw * s_m),
        g(fw * s_ml * pc), g(fw * s_med * pc), g(fw * s_p * pc), g(fw * s_m * pc),
    ]


def pos(ml, med, p, m):
    return [f"{ml:.4f}", f"{med:.4f}", f"{p:.4f}", f"{m:.4f}"]


# ---------------- old inputs (from the earlier chat) for the method check ----------------
OLD = {
    "ring": dict(lf=(-2.4916, -2.489, .015, .015), ls=(.0747, .063, .028, .028),
                 ring=dict(R=(6.3107, 6.440, .103, .106), inc=(56.4047, 57.108, .934, .980))),
    "L0B1": dict(lf=(-3.3149, -3.323, .021, .021), ls=(-.6472, -.672, .044, .044)),
    "L0B2": dict(lf=(-3.6409, -3.679, .047, .050), ls=(-.6429, -.679, .072, .085)),
    "L0B3": dict(lf=(-3.7336, -3.756, .031, .034), ls=(-1.2638, -1.230, .085, .051)),
    "LIB1": dict(lf=(-4.0108, -3.978, .051, .056), ls=(-1.2780, -1.117, .182, .129)),
    "LIB2": dict(lf=(-3.9836, -4.009, .052, .058), ls=(-1.2631, -1.144, .149, .108)),
    "LIB3": dict(lf=(-4.0049, -4.039, .060, .066), ls=(-1.0854, -1.076, .200, .155)),
}

# ---------------- new inputs from the logs (ML block + 'Marginal posterior medians' block) ----------------
NEW_RING = dict(
    lf=(-2.5005, -2.4906, .0153, .0151), ls=(.0412, .0627, .0276, .0290),
    ring=dict(R=(6.4813, 6.4359, .0991, .1007), inc=(57.1517, 57.1189, .9342, .9650)),
)
# (fit gen, ra, dec, lf, ls, dist, angle)
NEW_BLOBS = [
    ("L0", "160.99062526", "11.70555944", (-3.3231, -3.3218, .0213, .0208), (-.6876, -.6701, .0426, .0426),
     (6.5759, 6.5178, .0791, .0805), (338.4663, 338.1938, .9925, .9892)),
    ("L0", "160.9899781", "11.70186183", (-3.7175, -3.6783, .0472, .0492), (-.6995, -.6809, .0734, .0816),
     (7.2185, 7.2682, .1030, .0978), (181.9877, 182.0037, 1.0525, 1.0802)),
    ("L0", "160.99045474", "11.70187814", (-3.7585, -3.7556, .0307, .0319), (-1.2847, -1.2374, .0778, .0453),
     (6.7436, 6.7888, .0849, .0852), (168.7135, 168.7392, 1.0559, 1.0707)),
    ("LI", "160.99078068", "11.70533246", (-3.9957, -3.9774, .0516, .0565), (-1.2479, -1.1163, .1788, .1293),
     (5.6724, 5.6683, .0385, .0380), (343.1847, 343.5253, .4808, .3935)),
    ("LI", "160.99006503", "11.70487297", (-4.0064, -4.0086, .0522, .0568), (-1.2545, -1.1396, .1460, .1112),
     (4.6376, 4.6655, .0441, .0429), (311.1124, 311.2114, .4647, .4801)),
    ("LI", "160.9908972", "11.7021957", (-4.0314, -4.0412, .0616, .0655), (-1.2911, -1.0818, .2044, .1513),
     (5.6567, 5.6488, .0503, .0551), (154.9417, 154.8752, .5396, .5400)),
]
# LII position info supplied by the user (angle: ML, median, +, - ; radius likewise)
LII_POS = [
    (pos(358.74, 358.56, .5770, .4912), pos(6.5088, 6.5777, .1106, .1105)),
    (pos(374.63, 377.35, 4.4451, 3.0410), pos(6.0820, 6.2820, .3460, .2769)),
]


def check_old():
    """Recompute the old table from old inputs and compare to dyn_table.csv."""
    with open(TABLES + "dyn_table.csv") as fh:
        old = list(csv.reader(fh))[1:]
    keys = ["ring", "L0B1", "L0B2", "L0B3", "LIB1", "LIB2", "LIB3"]
    bad = 0
    for k, r in zip(keys, old[:7]):
        d = OLD[k]
        vals = row_values(d["lf"], d["ls"], d.get("ring"))
        for i, (a, b) in enumerate(zip(vals, r[3:])):
            if abs(float(a) - float(b)) > 1e-4 * abs(float(b)) + 1e-12:
                bad += 1
                print("MISMATCH", k, i, a, b)
    print(f"old-table check: {bad} mismatches over 7 rows x 20 columns")
    return bad


def build():
    with open(TABLES + "dyn_table.csv") as fh:
        rd = list(csv.reader(fh))
    hdr, old = rd[0], rd[1:]
    new_cols = ["Angle ML (deg)", "Angle median (deg)", "Angle err+ (deg)", "Angle err- (deg)",
                "Radius ML (arcsec)", "Radius median (arcsec)", "Radius err+ (arcsec)", "Radius err- (arcsec)"]
    out_hdr = hdr[:3] + new_cols + hdr[3:]
    rows = []
    # ring
    rows.append(["L0", "NA", "NA"] + ["NA"] * 4 + pos(*NEW_RING["ring"]["R"])
                + row_values(NEW_RING["lf"], NEW_RING["ls"], NEW_RING["ring"]))
    for gen, ra, dec, lf, ls, dist, ang in NEW_BLOBS:
        rows.append([gen, ra, dec] + pos(*ang) + pos(*dist) + row_values(lf, ls))
    # LII rows unchanged
    lii = [r for r in old if r[0] == "LII"]
    assert len(lii) == 2
    for r, (a, d) in zip(lii, LII_POS):
        rows.append(r[:3] + a + d + r[3:])
    with open(TABLES + "dyn_table_II.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(out_hdr)
        w.writerows(rows)
    print(f"wrote {len(rows)} rows x {len(out_hdr)} cols")


if __name__ == "__main__":
    bad = check_old()
    if bad:
        sys.exit(1)
    build()
