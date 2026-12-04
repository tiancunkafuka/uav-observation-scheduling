# -*- coding: utf-8 -*-
"""
sci_instances.py — SCI 篇：随机算例生成器 + 单预警指向时间证书的可扩展性实验。

生成随机实例（10/25/50 车 × 5/10/20 预警 × 5~8 座随机建筑），测量：
  (1) 每预警边界点集（原语采样 + 边界一致性过滤）的构造耗时；
  (2) 全部 (v,a) 对的弧上证书 p_arc 计算耗时（剪枝精确化）；
  (3) 边界最优性引理自检（argmin ∈ {v0} ∪ ∂Ω_a）；
  (4) 小实例与 0.1 m 网格 p_grid 交叉验证（p_arc <= p_grid + tol）。

物理参数沿用 common.py（v=3 m/s、ω=30°/s、相机 2 m、盘半径 1.5 m），
引理参数条件 v/ω > 1/max(1/r_min, 1/(H-2)) 在 H >= 20 m 时裕量 >= 30 倍。
"""
import json
import os
import time

import numpy as np

import common as cm
from sci_boundary_arc import (boundary_points, make_primitives,
                              p_arc_single, slew_at, argmin_with_prune)

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
INSTDIR = os.path.join(RESDIR, "instances")

PROBE_D = 0.01
TAG_SEED = {"S": 1, "M": 2, "L": 3, "Sc": 4, "Mc": 5, "Lc": 6}


# ----------------------------------------------------------------------
# 实例生成
# ----------------------------------------------------------------------
def gen_instance(seed, nv, na, nb, field=100.0):
    """生成随机实例。返回 dict：
    {seed, field, buildings: [[xmin,ymin,xmax,ymax,h],...],
     vehicles: [(x,y),...], targets: [(x,y,H),...]}
    建筑互不重叠（间距 >= 6 m）；车辆/预警落在建筑足迹与净空之外。"""
    rng = np.random.default_rng(seed)
    bld = []

    def _overlap(r1, r2, gap):
        x1, y1, X1, Y1, _ = r1
        x2, y2, X2, Y2, _ = r2
        return not (X1 + gap <= x2 or X2 + gap <= x1 or
                    Y1 + gap <= y2 or Y2 + gap <= y1)

    for _ in range(nb * 40):
        w = rng.uniform(8.0, 16.0)
        h = rng.uniform(8.0, 16.0)
        x = rng.uniform(4.0, field - 4.0 - w)
        y = rng.uniform(4.0, field - 4.0 - h)
        hh = rng.uniform(12.0, 32.0)
        r = [x, y, x + w, y + h, hh]
        if all(not _overlap(r, b, 6.0) for b in bld):
            bld.append(r)
        if len(bld) >= nb:
            break
    rects = np.array(bld, dtype=float)

    def _feasible(pts, clearance):
        xs = pts[:, 0]
        ys = pts[:, 1]
        ok = ((xs >= cm.VEH_R + clearance) &
              (xs <= field - cm.VEH_R - clearance) &
              (ys >= cm.VEH_R + clearance) &
              (ys <= field - cm.VEH_R - clearance))
        for xmin, ymin, xmax, ymax, _ in rects:
            dx = np.maximum(np.maximum(xmin - xs, 0.0), xs - xmax)
            dy = np.maximum(np.maximum(ymin - ys, 0.0), ys - ymax)
            ok &= np.hypot(dx, dy) >= cm.VEH_R + clearance
        return ok

    vehs = []
    while len(vehs) < nv:
        p = rng.uniform(2.5, field - 2.5, size=(nv * 4, 2))
        p = p[_feasible(p, 0.5)]
        if len(p):
            vehs.extend(p.tolist())
    vehs = vehs[:nv]

    tgts = []
    while len(tgts) < na:
        p = rng.uniform(5.0, field - 5.0, size=(na * 4, 2))
        p = p[_feasible(p, 2.0)]
        H = rng.uniform(20.0, 60.0, size=len(p))
        tgts.extend([(float(x), float(y), float(h)) for (x, y), h in zip(p, H)])
    tgts = tgts[:na]

    return {"seed": int(seed), "field": field,
            "buildings": [[float(v) for v in r] for r in bld],
            "vehicles": vehs, "targets": tgts}


def save_instance(inst, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=1)


def load_instance(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# 实验主体
# ----------------------------------------------------------------------
def has_unobs_neighbor(s, tgt, rects, d=PROBE_D):
    """s 附近（8 方向 0.01 m）是否存在不可观测点（闭合约定）→ 真边界点。"""
    tx, ty, H = tgt
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                   (0.7071, 0.7071), (0.7071, -0.7071),
                   (-0.7071, 0.7071), (-0.7071, -0.7071)):
        m, _, _ = cm.observable(np.array([s[0] + d * dx]),
                                np.array([s[1] + d * dy]),
                                tx, ty, H, rects=rects)
        if not bool(m[0]):
            return True
    return False


def run_instance(inst, grid_check=False):
    """对单个实例跑 (1)-(3)（可选 (4) 网格交叉验证）。"""
    field = inst["field"]
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]

    # (1) 每预警边界点集构造
    t0 = time.time()
    kepts = []
    for tgt in tgts:
        _, _, kept = boundary_points(tgt, rects=rects)
        kepts.append(kept)
    t_bound = time.time() - t0

    # (2)(3) 全部 (v,a) 对：弧上证书 + 引理自检
    t_pair = time.time()
    results = []
    for vi, v0 in enumerate(vehs):
        for ai, tgt in enumerate(tgts):
            kept = kepts[ai]
            p, argkinds, argpts = p_arc_single(v0, tgt, kept=kept,
                                               refine=bool(kept), rects=rects)
            ok_lemma = True
            if "v0" in argkinds:
                ok_lemma = len(argkinds) == 1
            else:
                for s in argpts:
                    if not has_unobs_neighbor(s, tgt, rects):
                        ok_lemma = False
                        break
            results.append((vi, ai, p, argkinds, ok_lemma))
        if (vi + 1) % 10 == 0:
            print(f"    ... {vi + 1}/{len(vehs)} 车完成, 已用时 "
                  f"{time.time() - t_pair:.1f} s", flush=True)
    t_pairs = time.time() - t_pair
    n_bad = sum(1 for r in results if not r[4])

    out = {"n_veh": len(vehs), "n_alert": len(tgts), "n_bld": len(rects),
           "t_boundary_s": t_bound, "t_pairs_s": t_pairs,
           "n_pairs": len(results), "lemma_fail": n_bad}

    # (4) 小实例：0.1 m 网格交叉验证
    if grid_check:
        t_g = time.time()
        worst_delta = -np.inf
        checked = 0
        for ai, tgt in enumerate(tgts):
            xs = np.arange(cm.VEH_R, field - cm.VEH_R + 1e-9, 0.1)
            ys = np.arange(cm.VEH_R, field - cm.VEH_R + 1e-9, 0.1)
            gx, gy = np.meshgrid(xs, ys)
            m, _, _ = cm.observable(gx.ravel(), gy.ravel(), tgt[0], tgt[1],
                                    tgt[2], rects=rects)
            cells = np.stack([gx.ravel()[m], gy.ravel()[m]], axis=1)
            slew = slew_at(cells, tgt)
            for vi, v0 in enumerate(vehs):
                p_g, _, _ = argmin_with_prune(v0, cells, slew, rects=rects)
                p_a = results[vi * len(tgts) + ai][2]
                worst_delta = max(worst_delta, p_g - p_a)
                checked += 1
            print(f"    ... 网格验证 {ai + 1}/{len(tgts)} 完成", flush=True)
        out["t_grid_s"] = time.time() - t_g
        out["grid_checked"] = checked
        out["worst_grid_minus_arc_s"] = worst_delta
    return out


def main():
    os.makedirs(INSTDIR, exist_ok=True)
    configs = [
        ("S", 10, 5, 5, True),     # 小：网格交叉验证
        ("M", 25, 10, 6, False),
        ("L", 50, 20, 8, False),
    ]
    print("=" * 78)
    print("随机算例可扩展性实验 — 边界弧证书（单预警指向时间）")
    print("=" * 78)
    summary = []
    for tag, nv, na, nb, grid_check in configs:
        inst = gen_instance(20261124 + TAG_SEED[tag], nv, na, nb)
        path = os.path.join(INSTDIR, f"inst_{tag}_{nv}v_{na}a_{nb}b.json")
        save_instance(inst, path)
        print(f"\n[{tag}] {nv} 车 × {na} 预警 × {nb} 建筑 (seed={inst['seed']})"
              f" -> {path}")
        res = run_instance(inst, grid_check=grid_check)
        res.update({"tag": tag})
        summary.append(res)
        print(f"    边界点集构造 {res['t_boundary_s']:.2f} s | "
              f"{res['n_pairs']} 对 (v,a) 证书 {res['t_pairs_s']:.2f} s "
              f"({res['t_pairs_s'] / max(res['n_pairs'], 1) * 1000:.1f} ms/对)"
              f" | 引理反例 {res['lemma_fail']}")
        if grid_check:
            print(f"    网格交叉验证 {res['grid_checked']} 对: "
                  f"worst(p_grid - p_arc) = "
                  f"{res['worst_grid_minus_arc_s']:+.4f} s "
                  f"(>= 0 即弧上不劣于网格)")
    print("\n" + "=" * 78)
    print(f"{'规模':4s} {'车':>3s} {'预警':>4s} {'建筑':>3s} "
          f"{'边界构造s':>9s} {'证书总s':>8s} {'ms/对':>7s} {'反例':>4s}")
    for r in summary:
        print(f"{r['tag']:4s} {r['n_veh']:3d} {r['n_alert']:4d} "
              f"{r['n_bld']:3d} {r['t_boundary_s']:9.2f} "
              f"{r['t_pairs_s']:8.2f} "
              f"{r['t_pairs_s'] / max(r['n_pairs'], 1) * 1000:7.1f} "
              f"{r['lemma_fail']:4d}")
    return summary


if __name__ == "__main__":
    main()
