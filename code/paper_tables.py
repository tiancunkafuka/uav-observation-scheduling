# -*- coding: utf-8 -*-
"""
paper_tables.py — Regenerate the exact numeric tables used in the paper.

Produces (printed to stdout, saved to results/paper_tables.json):
  1. Q1: continuous optimum (elevation circle ∩ building-clearance line),
     plus T1/T2/T3 observable areas and min-r on the 0.1 m grid.
  2. Q2(2): single-alert optimal pointing-time table p(v, a) (5 vehicles x
     3 alerts) and q(a) = minimal pure slew time per alert.
"""
import json
import os

import numpy as np

import common as cm

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

out = {}

# ---------------------------------------------------------------- Q1 ----
print("=" * 66)
print("Q1: observability statistics and continuous optimum")
print("=" * 66)
q1 = out["q1"] = {}
for key, tgt in cm.TARGETS.items():
    g = np.load(os.path.join(RESDIR, f"q1_grid_{key}.npz"))
    mask, r = g["mask"], g["r"]
    area = mask.sum() * 0.1 ** 2
    rmin = r[mask].min()
    r_theo = (tgt[2] - cm.CAM_H) / np.tan(np.deg2rad(cm.ELEV_MAX))
    q1[key] = {"area_m2": round(area, 1),
               "rmin_grid_m": round(float(rmin), 3),
               "r_theo_m": round(float(r_theo), 3)}
    print(f"{key}: area={area:8.1f} m^2  grid min r={rmin:7.3f}  "
          f"(H-2)/tan80 = {r_theo:7.3f}")

# continuous optimum for T1: closest point to O on the elevation circle that
# is feasible (the B2 clearance line x = 79 + 1.5 = 80.5 is the binding cut)
xt, yt, Ht = cm.TARGETS["T1"]
r_th = (Ht - cm.CAM_H) / np.tan(np.deg2rad(cm.ELEV_MAX))
cand = []
for yv in (yt - np.sqrt(r_th ** 2 - (xt - 80.5) ** 2),
           yt + np.sqrt(r_th ** 2 - (xt - 80.5) ** 2)):
    m, elev, r = cm.observable(np.array([80.5]), np.array([yv]), xt, yt, Ht)
    if bool(m[0]):
        cand.append((float(np.hypot(80.5 - cm.DISPATCH[0], yv - cm.DISPATCH[1])),
                     (80.5, float(yv)), float(r[0]), float(elev[0])))
best = min(cand, key=lambda c: c[0])
print(f"\nT1 continuous optimum candidates (x=80.5 clearance line): {len(cand)}")
print(f"  chosen: station (80.50, {best[1][1]:.3f})  r* = {best[2]:.4f} m  "
      f"elevation = {best[3]:.4f} deg  Q* = {1/best[2]:.5f} 1/m  "
      f"dist to O = {best[0]:.3f} m")
q1["T1_continuous"] = {"station_m": [80.5, round(best[1][1], 4)],
                       "r_star_m": round(best[2], 4),
                       "elevation_star_deg": round(best[3], 4),
                       "Q_star_per_m": round(1.0 / best[2], 5),
                       "dist_to_dispatch_m": round(best[0], 3)}

# ------------------------------------------------------------- Q2(2) ----
print("\n" + "=" * 66)
print("Q2(2): single-alert optimal pointing time p(v, a)  [s]")
print("=" * 66)


def load_cells(a):
    g = np.load(os.path.join(RESDIR, f"q1_grid_{a}.npz"))
    xs, ys, mask = g["xs"], g["ys"], g["mask"]
    iy, ix = np.where(mask)
    return np.stack([xs[ix], ys[iy]], axis=1)


def slew_at(s, a):
    tgt = cm.TARGETS[a]
    r = np.hypot(tgt[0] - s[0], tgt[1] - s[1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - s[1], tgt[0] - s[0])), 360.0)
    pan = min(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return max(pan, abs(elev)) / cm.GIMBAL_OMEGA


pmin = {}
pstat = {}
q = {}
for a in cm.TARGETS:
    cells = load_cells(a)
    slews = np.array([slew_at(s, a) for s in cells])
    q[a] = float(slews.min())
    for vi, v in enumerate(cm.VNAMES):
        v0 = cm.VINIT[vi]
        d = np.hypot(cells[:, 0] - v0[0], cells[:, 1] - v0[1]) / cm.VEH_SPEED
        arr = d + slews
        for j in np.where(d < np.min(arr) - 1e-9)[0]:
            arr[j] = cm.path_dist(v0, cells[j]) / cm.VEH_SPEED + slews[j]
        j = int(np.argmin(arr))
        pmin[(v, a)] = float(arr[j])
        pstat[(v, a)] = {"station": [round(float(cells[j, 0]), 2),
                                     round(float(cells[j, 1]), 2)],
                         "slew_s": round(float(slews[j]), 2),
                         "travel_s": round(float(arr[j]) - float(slews[j]), 2),
                         "total_s": round(float(arr[j]), 2)}

print(f"{'veh':>4} | {'T1':>8} | {'T2':>8} | {'T3':>8}")
for v in cm.VNAMES:
    print(f"{v:>4} | {pmin[(v,'T1')]:8.3f} | {pmin[(v,'T2')]:8.3f} | "
          f"{pmin[(v,'T3')]:8.3f}")
print(f"{'q(a)':>4} | {q['T1']:8.3f} | {q['T2']:8.3f} | {q['T3']:8.3f}  "
      "(min slew, no travel)")
out["q2b"] = {"p_min_s": {f"{v},{a}": round(pmin[(v, a)], 3)
                          for v in cm.VNAMES for a in cm.TARGETS},
              "p_detail": {f"{v},{a}": pstat[(v, a)]
                           for v in cm.VNAMES for a in cm.TARGETS},
              "q_min_slew_s": {a: round(q[a], 3) for a in cm.TARGETS}}
print("\np(v,a) argmin stations:")
for v in cm.VNAMES:
    for a in cm.TARGETS:
        d = pstat[(v, a)]
        print(f"  {v} -> {a}: station {d['station']}  travel {d['travel_s']} s"
              f" + slew {d['slew_s']} s = {d['total_s']} s")

with open(os.path.join(RESDIR, "paper_tables.json"), "w",
          encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("\nsaved -> results/paper_tables.json")
