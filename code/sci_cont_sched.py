# -*- coding: utf-8 -*-
"""
sci_cont_sched.py — 每结构连续站位优化（局部搜索 + 多起点）。

对固定结构（每车任务序列 + 每预警配对），在连续可行域上优化全部站位：
makespan = max_a obs[a]，obs 递归定义与 common.simulate 一致。

距离用角点可见图精确计算（与 path_dist 零误差，缓存每站位的角点距离）。
局部搜索：逐站位 5×5 邻域扰动 + 三级细化；多起点：论文最优站、弧上 argmin、
v0。目标：复现论文最优 10.3702 并寻找内部点联合改进。
"""
import os
import time

import numpy as np

import common as cm
from sci_boundary_arc import observable_open, p_arc_single

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

PAPER_OPT = 10.3702

# 竞赛实例最优结构：车任务序列 + 每预警的 2 车配对
CONFIG = {
    "tasks": {"V1": ["T3"], "V2": ["T2"], "V3": ["T1", "T3"],
              "V4": ["T2"], "V5": ["T1"]},
    "pair": {"T1": ["V3", "V5"], "T2": ["V2", "V4"], "T3": ["V1", "V3"]},
}
PAPER_STATIONS = {           # 论文最优调度站位
    ("V3", "T1"): (15.0, 87.2),
    ("V3", "T3"): (16.7, 88.8),
    ("V5", "T1"): (50.0, 93.0),
    ("V1", "T3"): (15.0, 14.0),
    ("V2", "T2"): (72.7, 1.5),
    ("V4", "T2"): (88.1, 70.8),
}


# ----------------------------------------------------------------------
# 距离缓存（角点图批量精确）
# ----------------------------------------------------------------------
class DistCache:
    def __init__(self, rects=cm.B_RECTS, veh_r=cm.VEH_R):
        self.rects, self.veh_r = rects, veh_r
        self.corners, self.W = cm._corner_graph(rects, veh_r)
        self.carr = np.asarray(self.corners, dtype=float)
        D = self.W.copy()
        np.fill_diagonal(D, 0.0)
        for k in range(len(D)):
            D = np.minimum(D, D[:, k, None] + D[None, k, :])
        self.D = D
        self.cache = {}

    def corner_dists(self, s):
        key = (round(float(s[0]), 6), round(float(s[1]), 6))
        if key not in self.cache:
            vm = cm._visible_mask(s, self.carr, self.rects, self.veh_r)
            w = np.where(vm, np.hypot(self.carr[:, 0] - s[0],
                                      self.carr[:, 1] - s[1]), np.inf)
            self.cache[key] = (w[:, None] + self.D).min(axis=0)
        return self.cache[key]

    def dist(self, s1, s2):
        d1 = self.corner_dists(np.asarray(s1, float))
        d2 = self.corner_dists(np.asarray(s2, float))
        via = float((d1 + d2).min())
        if cm._visible(s1, s2, self.rects, self.veh_r):
            via = min(via, float(np.hypot(s2[0] - s1[0], s2[1] - s1[1])))
        return via


def slew_at(s, tgt):
    s = np.asarray(s, dtype=float)
    tgt = np.asarray(tgt, dtype=float)
    r = np.hypot(tgt[0] - s[..., 0], tgt[1] - s[..., 1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - s[..., 1],
                                      tgt[0] - s[..., 0])), 360.0)
    pan = np.minimum(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return np.maximum(pan, np.abs(elev)) / cm.GIMBAL_OMEGA


# ----------------------------------------------------------------------
# 结构评估
# ----------------------------------------------------------------------
def eval_config(stations, dc, tasks=None, pair=None, v0=None, tgts=None):
    """评估结构。stations: dict[(v, a)] -> (x, y)。
    返回 (makespan, obs, pt)。与 common.simulate 的时序一致。
    v0/tgts 为实例参数（默认竞赛实例）。"""
    tasks = tasks or CONFIG["tasks"]
    pair = pair or CONFIG["pair"]
    if v0 is None:
        v0 = {v: cm.VINIT[cm.VNAMES.index(v)] for v in tasks}
    if tgts is None:
        tgts = cm.TARGETS
    pt = {}          # (v, k) -> 指向完成时刻
    idx = {v: {} for v in tasks}
    for v, seq in tasks.items():
        for k, a in enumerate(seq):
            idx[v][a] = k
    obs = {a: 0.0 for a in pair}

    def ptime(v, k):
        a = tasks[v][k]
        s = np.asarray(stations[(v, a)], float)
        if k == 0:
            return (dc.dist(v0[v], s) / cm.VEH_SPEED + slew_at(s, tgts[a]))
        a_prev = tasks[v][k - 1]
        s_prev = np.asarray(stations[(v, a_prev)], float)
        return (obs[a_prev] + cm.OBS_DUR + slew_at(s_prev, tgts[a_prev])
                + dc.dist(s_prev, s) / cm.VEH_SPEED + slew_at(s, tgts[a]))

    # 不动点迭代（单调增，交错链结构下也正确；逐层递推会在交错链时读到
    # 未结算的 obs=0 初值而低估 makespan——2026-11-25 修复）
    maxk = max(len(tasks[v]) for v in tasks)
    for _ in range(maxk + 2):
        changed = False
        for v in tasks:
            for k in range(len(tasks[v])):
                pt[(v, k)] = ptime(v, k)
        for a in pair:
            new = max(pt[(v, idx[v][a])] for v in pair[a])
            if new > obs[a] + 1e-12:
                obs[a] = new
                changed = True
        if not changed:
            break
    makespan = max(obs.values())
    return makespan, obs, pt


def feasible(s, a, tgts=None, rects=cm.B_RECTS):
    tgt = (cm.TARGETS if tgts is None else tgts)[a]
    m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                              tgt[0], tgt[1], tgt[2], rects=rects)
    return bool(m[0])


# ----------------------------------------------------------------------
# 局部搜索 + 多起点
# ----------------------------------------------------------------------
def local_search(stations0, dc, rads=(1.0, 0.4, 0.16, 0.05), iters=2,
                 max_sweeps=30, verbose=False, tasks=None, pair=None,
                 v0=None, tgts=None, rects=cm.B_RECTS, movable=None,
                 history=None):
    """坐标轮换局部搜索。movable = 可动 (v,a) 键子集（部分重调度：冻结其余）。
    history: 可选 list，每评估一次 append (n_evals, best_m)（图 3 收敛曲线用）。"""
    stations = {k: np.asarray(v, float) for k, v in stations0.items()}
    keys = sorted(stations if movable is None else
                  (k for k in stations if k in movable))
    best_m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair,
                               v0=v0, tgts=tgts)
    n_ev = 1
    if history is not None:
        history.append((n_ev, best_m))
    for it in range(iters):
        n_sweep = 0
        improved = True
        while improved and n_sweep < max_sweeps:
            n_sweep += 1
            improved = False
            for key in keys:
                v, a = key
                s0 = stations[key]
                rad = rads[min(it, len(rads) - 1)]
                cands = []
                for dx in np.linspace(-rad, rad, 5):
                    for dy in np.linspace(-rad, rad, 5):
                        if dx == 0 and dy == 0:
                            continue
                        s = s0 + np.array([dx, dy])
                        if feasible(s, a, tgts=tgts, rects=rects):
                            cands.append(s)
                for s in cands:
                    stations[key] = s
                    m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair,
                                          v0=v0, tgts=tgts)
                    n_ev += 1
                    if history is not None:
                        history.append((n_ev, best_m))
                    if m < best_m - 1e-12:
                        best_m = m
                        s0 = s
                        improved = True
                        if verbose:
                            print(f"    [{it}] {v}->{a}: "
                                  f"({s0[0]:.2f},{s0[1]:.2f}) -> {best_m:.4f}")
                stations[key] = s0
    return stations, best_m


def run():
    dc = DistCache()
    starts = []

    # 起点 1：论文最优站位
    starts.append(("paper", {k: np.asarray(v, float)
                             for k, v in PAPER_STATIONS.items()}))
    # 起点 2：全部 v0（可观测的）
    st2 = {}
    for v, seq in CONFIG["tasks"].items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            if feasible(v0, a):
                st2[(v, a)] = v0.astype(float)
    if len(st2) == 6:
        starts.append(("v0", st2))
    # 起点 3：各 (v,a) 弧上 argmin
    st3 = {}
    for v, seq in CONFIG["tasks"].items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            p, kinds, argpts = p_arc_single(v0, cm.TARGETS[a])
            if len(argpts):
                st3[(v, a)] = np.asarray(argpts[0], float)
    if len(st3) == 6:
        starts.append(("arc", st3))

    print("=" * 72)
    print("每结构连续站位优化 — 竞赛最优结构（V3: T1→T3 双班车）")
    print("=" * 72)
    best_all = np.inf
    best_st = None
    for name, st in starts:
        m0, _, _ = eval_config(st, dc)
        print(f"\n起点 [{name}]: makespan = {m0:.4f} s"
              + ("  (应为 10.3702：交叉验证)" if name == "paper" else ""))
        t0 = time.time()
        st2, m1 = local_search(st, dc)
        print(f"  局部搜索后: {m1:.4f} s (用时 {time.time() - t0:.1f} s)")
        if m1 < best_all:
            best_all, best_st = m1, (name, st2)
    print("\n" + "=" * 72)
    print(f"最优: {best_all:.4f} s (起点 {best_st[0]}) vs 论文 10.3702")
    for key in sorted(best_st[1]):
        print(f"  {key[0]}->{key[1]}: ({best_st[1][key][0]:.4f}, "
              f"{best_st[1][key][1]:.4f})")
    # 独立验证：精确站位过竞赛事件仿真器 common.simulate
    assign = {v: [(a, tuple(best_st[1][(v, a)])) for a in CONFIG['tasks'][v]]
              for v in CONFIG['tasks']}
    obs_s, _ = cm.simulate(assign)
    mk_s = max(obs_s.values())
    print(f"simulate 独立验证: makespan = {mk_s:.4f} s "
          f"(eval 引擎 {best_all:.4f} s, 差 {abs(mk_s - best_all):.2e} s)")
    return best_all, best_st


if __name__ == "__main__":
    run()
