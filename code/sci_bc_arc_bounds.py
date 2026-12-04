# -*- coding: utf-8 -*-
"""
sci_bc_arc_bounds.py — B/C 结构链界在弧口径下的复核（§3 完备性论证用）。

q2b_structures.py 的 Part B/C 界用的是 0.1 m 网格表；弧口径的单预警
指向时间可比网格低至多 ~16 ms，18 ms 的排除裕量可能被吃掉。本脚本用
弧点集（boundary_points，开约定）重算：
  1. 全部 15 对 (v,a) 的弧口径单预警最优 pmin_arc（含 v0 候选、精确
     路径距离）；
  2. 双班车 F 链（v 先 a 后 b、搭档 pa）：min_{s_a∈arc(a)} of
     max(p(v,s_a,a), pmin_arc(pa,a)) + 5 + slew(s_a,a) + g(s_a,b)，
     g = min_{s_b∈arc(b)}[自观/换站行程 + slew]（精确路径）；
  3. 全部 B（{2,2,1,1}）与 C（{2,2,2}）结构（含空转车变体）的
     structure_lb（Fmin/pmin 均为弧口径），取最小；
结论：min(B/C 弧口径界) 是否仍 ≥ 10.3521（新连续最优）+ 裕量。
输出 results/sci_bc_arc_bounds.json。
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
from sci_boundary_arc import boundary_points, observable_open
from sci_cont_sched import DistCache, slew_at

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
ALERTS = list(cm.TARGETS)
OBS = cm.OBS_DUR
U_STAR = 10.3521       # 新连续最优（sci_reseed_rescue.json）


def arc_pts(a):
    _, _, kept = boundary_points(cm.TARGETS[a])
    return np.vstack([p for _, p in kept])


def feasible_open(s, a):
    tx, ty, H = cm.TARGETS[a]
    m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                              tx, ty, H)
    return bool(m[0])


def main():
    dc = DistCache()
    arcs = {a: arc_pts(a) for a in ALERTS}
    print("弧点规模:", {a: len(v) for a, v in arcs.items()})

    # 1) 弧口径 pmin（v0 候选 + 弧点精确路径）
    pmin = {}
    for a in ALERTS:
        P = arcs[a]
        slews = slew_at(P, cm.TARGETS[a])
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            best = np.inf
            m, _, _ = cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                    *cm.TARGETS[a])
            if bool(m[0]):
                best = float(slew_at(v0, cm.TARGETS[a]))
            for j in range(len(P)):
                val = dc.dist(v0, P[j]) / cm.VEH_SPEED + slews[j]
                if val < best:
                    best = float(val)
            pmin[(v, a)] = best
    # 网格口径对照（q2b_structures 的 load_cells 逻辑）
    print("弧口径 pmin（vs 网格口径）:")
    grid_pmin = {}
    for a in ALERTS:
        g = np.load(os.path.join(RES, f"q1_grid_{a}.npz"))
        xs, ys, mask = g["xs"], g["ys"], g["mask"]
        iy, ix = np.where(mask)
        cells = np.stack([xs[ix], ys[iy]], axis=1)
        slev = slew_at(cells, cm.TARGETS[a])
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            d = np.hypot(cells[:, 0] - v0[0], cells[:, 1] - v0[1]) \
                / cm.VEH_SPEED
            arr = d + slev
            for j in np.where(d < np.min(arr) - 1e-9)[0]:
                arr[j] = cm.path_dist(v0, cells[j]) / cm.VEH_SPEED \
                    + slev[j]
            grid_pmin[(v, a)] = float(np.min(arr))
        for v in cm.VNAMES:
            print(f"  {v}->{a}: 弧 {pmin[(v, a)]:.4f} | 网格 "
                  f"{grid_pmin[(v, a)]:.4f} | 差 "
                  f"{(pmin[(v, a)] - grid_pmin[(v, a)]) * 1000:+.1f} ms")

    # 2) F 链（弧口径）：Fmin[(v, pa, a, b)]
    #    g(s_a, b) = min(自观 slew(s_a,b), min_{s_b∈arc(b)}[d(s_a,s_b)/v+slew(s_b,b)])
    Fmin = {}
    for v in cm.VNAMES:
        for pa in cm.VNAMES:
            if pa == v:
                continue
            for a, b in itertools.permutations(ALERTS, 2):
                Pa, Pb = arcs[a], arcs[b]
                sl_a = slew_at(Pa, cm.TARGETS[a])
                sl_b = slew_at(Pb, cm.TARGETS[b])
                # g_move(s_a) = min_{s_b} |s_a-s_b|/v + slew(s_b,b)：欧氏距离
                # 是真实路径距离的下界 → 仍是有效下界（弱化但合法）。
                # 向量化分块最小卷积（13k x 13k 全对距离分块计算）。
                g_move = np.full(len(Pa), np.inf)
                CH = 512
                for j0 in range(0, len(Pa), CH):
                    ch = Pa[j0:j0 + CH]
                    d = np.hypot(ch[:, 0, None] - Pb[None, :, 0],
                                 ch[:, 1, None] - Pb[None, :, 1]) \
                        / cm.VEH_SPEED
                    g_move[j0:j0 + CH] = (d + sl_b[None, :]).min(axis=1)
                # 自观情形：s_a 对 b 可观测时 g_self = slew(s_a, b)
                g_self = np.where(observable_open(Pa[:, 0], Pa[:, 1],
                                                  *cm.TARGETS[b])[0],
                                  slew_at(Pa, cm.TARGETS[b]), np.inf)
                g = np.minimum(g_self, g_move)
                v0 = cm.VINIT[cm.VNAMES.index(v)]
                p_va = np.array([dc.dist(v0, sa) for sa in Pa]) \
                    / cm.VEH_SPEED + sl_a
                F = np.maximum(p_va, pmin[(pa, a)]) + OBS + sl_a + g
                Fmin[(v, pa, a, b)] = float(F.min())

    # 3) B/C 结构枚举 + structure_lb（弧口径）
    def structure_lb(tasks):
        alert_veh = {a: [] for a in ALERTS}
        for v, seq in tasks.items():
            if len(set(seq)) != len(seq):
                return np.inf
            for a in seq:
                alert_veh[a].append(v)
        for a in ALERTS:
            if len(alert_veh[a]) != 2:
                return np.inf
        per_alert = {a: [] for a in ALERTS}
        for v, seq in tasks.items():
            for i, x in enumerate(seq):
                if i == 0:
                    slot = pmin[(v, x)]
                else:
                    y = seq[0]
                    partner = [u for u in alert_veh[y] if u != v][0]
                    slot = Fmin[(v, partner, y, x)]
                per_alert[x].append(slot)
        return max(max(vals) for vals in per_alert.values()
                   if vals) if all(per_alert.values()) else np.inf

    results = []
    # Part B: 4 台活跃 {2,2,1,1}（1 台空转）；Part C: 3 台活跃 {2,2,2}（2 台空转）
    for idle in cm.VNAMES:
        active = [v for v in cm.VNAMES if v != idle]
        # 选两辆双班车（有序任务）+ 两辆单班车
        for v1, v2 in itertools.permutations(active, 2):
            for (a1, b1), (a2, b2) in itertools.product(
                    itertools.permutations(ALERTS, 2), repeat=2):
                used = {a1, b1, a2, b2}
                if len(used) != 3:
                    continue
                # 单班车必须补上只被覆盖一次的预警（恰好 2 个）
                from collections import Counter
                cnt = Counter([a1, b1, a2, b2])
                rem = [x for x in ALERTS if cnt[x] == 1]
                if len(rem) != 2:
                    continue
                singles = [v for v in active if v not in (v1, v2)]
                tasks = {v1: [a1, b1], v2: [a2, b2]}
                for assign_singles in itertools.permutations(rem):
                    t2 = dict(tasks)
                    t2[singles[0]] = [assign_singles[0]]
                    t2[singles[1]] = [assign_singles[1]]
                    for w in cm.VNAMES:
                        t2.setdefault(w, [])
                    lb = structure_lb(t2)
                    results.append((lb, "B", idle, t2))
    for i1, i2 in itertools.combinations(cm.VNAMES, 2):
        active = [v for v in cm.VNAMES if v not in (i1, i2)]
        for triple in itertools.permutations(active, 3):
            for (a1, b1), (a2, b2), (a3, b3) in itertools.product(
                    itertools.permutations(ALERTS, 2), repeat=3):
                t2 = {triple[0]: [a1, b1], triple[1]: [a2, b2],
                      triple[2]: [a3, b3]}
                for w in cm.VNAMES:
                    t2.setdefault(w, [])
                lb = structure_lb(t2)
                results.append((lb, "C", (i1, i2), t2))
    results.sort(key=lambda r: r[0])
    min_b = min((r for r in results if r[1] == "B"), default=(np.inf,))[0]
    min_c = min((r for r in results if r[1] == "C"), default=(np.inf,))[0]
    print(f"\nPart B（{{2,2,1,1}}）弧口径最小界: {min_b:.4f} s "
          f"（网格口径 10.3702）")
    print(f"Part C（{{2,2,2}}）弧口径最小界: {min_c:.4f} s "
          f"（网格口径 10.3702）")
    margin = min(min_b, min_c) - U_STAR
    print(f"对 U*={U_STAR} 的裕量: {margin * 1000:+.1f} ms "
          f"({'排除成立' if margin > 0 else '排除被击穿！'})")
    with open(os.path.join(RES, "sci_bc_arc_bounds.json"), "w",
              encoding="utf-8") as f:
        json.dump({"part_b_min_arc_lb_s": min_b, "part_c_min_arc_lb_s": min_c,
                   "u_star_s": U_STAR, "margin_ms": margin * 1000}, f,
                  indent=1)
    print("saved results/sci_bc_arc_bounds.json")


if __name__ == "__main__":
    main()
