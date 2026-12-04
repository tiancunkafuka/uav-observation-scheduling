# -*- coding: utf-8 -*-
"""
sci_lb2.py — LB2 链覆盖松弛下界（随机算例，宽裕/短缺两区制均适用）。

构造（每步均为有效下界）：
  q[a]       = 第 2 小 p(v,a)（弧上证书，全车）→ LB1 与无条件项；
  τ_min(a)   = 区域内最小转向时间（全场 0.1 m 网格最小 − Lipschitz 修正）；
  d_min(a,b) = 两可观测区域间最小欧氏距离下估计（0.5 m 粗网格 + 采样修正，
               ≤ 可见点对最小值，安全低估）；
  link(v,a,b)= p_min(v,a) + 5 + τ_min(a) + d_min(a,b)/v + τ_min(b)
              （链首用车辆专属弧证书最小 p_min(v,a)）。
调度松弛：把 2·na 个"预警实例"分进 ≤ nv 条链（长 ≤2，成本 p_min(v,a)
或 p_min(v,a)+link(v,a,b)），最小化最大链成本 → CP-SAT 小模型。
有效性：任意可行调度 makespan ≥ 每条链成本的最大值 ≥ 该松弛最优。

2026-11-28 修正（旧版三处高估会使 LB2 超过真下界、间隙被低估）：
  ① τ_min 不能取弧上最小（内部站位复位 slew 可更小）→ 全场网格 + 修正；
  ② d_min 不能取弧点对最小（内部点对可更近）→ 区域对粗网格 + 修正；
  ③ 链成本不能统一用 q[a]（对最快车辆会高估链首）→ 车辆专属 p_min(v,a)。

宽裕区制（nv ≥ 2na）应有 LB2 = LB1（全单任务可行）——作为健全性检查。
"""
import os
import time

import numpy as np

import common as cm
from ortools.sat.python import cp_model
from sci_boundary_arc import boundary_points, p_arc_single, observable_open
import sci_instances as si

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

GRID_TAU = 0.1     # τ_min 全场网格步长 (m)
GRID_DMIN = 0.5    # d_min 区域粗网格步长 (m)


def _tau_region_safe(tgt):
    """区域内最小转向时间的安全下估计：全场网格最小 − Lipschitz 修正。"""
    H = tgt[2]
    rmin = (H - cm.CAM_H) / np.tan(np.deg2rad(cm.ELEV_MAX))
    L = (1.0 / np.deg2rad(cm.GIMBAL_OMEGA)) * (1.0 / rmin + 1.0 / (H - cm.CAM_H))
    xs = np.arange(0.0, 100.0 + 1e-9, GRID_TAU)
    X, Y = np.meshgrid(xs, xs)
    r = np.hypot(X - tgt[0], Y - tgt[1])
    az = np.mod(np.rad2deg(np.arctan2(Y - tgt[1], X - tgt[0])), 360.0)
    pan = np.minimum(az % 360.0, 360.0 - (az % 360.0))
    elev = np.rad2deg(np.arctan2(H - cm.CAM_H, r))
    slew = np.maximum(pan, np.abs(elev)) / cm.GIMBAL_OMEGA
    corr = L * GRID_TAU * np.sqrt(2) / 2
    return float(slew.min() - corr)


def _region_cells(rects, tgt):
    """0.5 m 粗网格可观测掩码（区域对最小距离用）。"""
    xs = np.arange(0.0, 100.0 + 1e-9, GRID_DMIN)
    X, Y = np.meshgrid(xs, xs)
    m, _, _ = observable_open(X, Y, tgt[0], tgt[1], tgt[2], rects=rects)
    return np.stack([X[m], Y[m]], axis=1)


def alert_stats(inst):
    """每预警：弧边界集、区域 τ_min（安全）、q、pmin(v,a)、区域粗网格胞。"""
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    stats = []
    pmin = np.zeros((len(vehs), len(tgts)))
    for a, tgt in enumerate(tgts):
        pts, _, kept = boundary_points(tgt, rects=rects)
        tau_min = _tau_region_safe(tgt)
        pvals = []
        for vi, v0 in enumerate(vehs):
            p, _, _ = p_arc_single(v0, tgt, kept=kept, rects=rects)
            pmin[vi, a] = p
            pvals.append(p)
        pvals = np.sort(pvals)
        q = float(pvals[1])
        cells = _region_cells(rects, tgt)
        stats.append({"pts": pts, "tau_min": tau_min, "q": q,
                      "cells": cells})
        print(f"  alert {a}: 弧点 {len(pts)}, 区域τ_min={tau_min:.3f}, "
              f"q={q:.3f}, 粗网格胞 {len(cells)}", flush=True)
    return stats, pmin, rects, vehs, tgts


def dmin(a, b, stats):
    """两可观测区域间最小欧氏距离的安全下估计（粗网格 + 采样修正）。"""
    from scipy.spatial import cKDTree
    ca, cb = stats[a]["cells"], stats[b]["cells"]
    tree = cKDTree(cb)
    dd, _ = tree.query(ca, k=1)
    corr = 2 * (GRID_DMIN * np.sqrt(2) / 2)   # 两端各半个胞径
    return max(0.0, float(dd.min()) - corr)


def dmin_matrix(na, stats):
    """预计算 na×na 区域对最小欧氏距离下估计（缓存，避免 lb2_solve 内
    重复建 KD-tree：nv×na×na 次调用会退化为小时级）。"""
    from scipy.spatial import cKDTree
    D = np.zeros((na, na))
    corr = 2 * (GRID_DMIN * np.sqrt(2) / 2)
    for a in range(na):
        tree = cKDTree(stats[a]["cells"])
        for b in range(na):
            if a == b:
                continue
            dd, _ = tree.query(stats[b]["cells"], k=1)
            D[a, b] = max(0.0, float(dd.min()) - corr)
    return D


def lb2_solve(inst, stats, pmin, nv, na, time_limit=60.0):
    """链覆盖松弛的 min-max（CP-SAT）。返回 LB2。"""
    D = dmin_matrix(na, stats)
    link = np.zeros((nv, na, na))
    for v in range(nv):
        for a in range(na):
            for b in range(na):
                if a == b:
                    continue
                link[v, a, b] = (pmin[v, a] + cm.OBS_DUR
                                 + stats[a]["tau_min"]
                                 + D[a, b] / cm.VEH_SPEED
                                 + stats[b]["tau_min"])
    m = cp_model.CpModel()
    M = 10_000_000
    t = {(v, a): m.NewBoolVar(f"t_{v}_{a}")
         for v in range(nv) for a in range(na)}
    y = {(v, a, b): m.NewBoolVar(f"y_{v}_{a}_{b}")
         for v in range(nv) for a in range(na) for b in range(na) if a != b}
    for a in range(na):
        m.Add(sum(t[(v, a)] for v in range(nv))
              + sum(y[(v, a, b)] for v in range(nv) for b in range(na) if b != a)
              + sum(y[(v, b, a)] for v in range(nv) for b in range(na) if b != a)
              == 2)
    for v in range(nv):
        # 任务计数：单任务 = 1，链 = 2；每车至多 1 个单任务
        # （否则模型会允许"两独立单任务"，链约束失效 → LB2 退化为 LB1）
        m.Add(sum(t[(v, a)] for a in range(na)) <= 1)
        m.Add(sum(t[(v, a)] for a in range(na))
              + 2 * sum(y[(v, a, b)] for a in range(na) for b in range(na)
                        if a != b) <= 2)
        for a in range(na):
            m.Add(t[(v, a)]
                  + sum(y[(v, a, b)] for b in range(na) if b != a)
                  + sum(y[(v, b, a)] for b in range(na) if b != a) <= 1)
    mk = m.NewIntVar(0, M, "mk")
    for a in range(na):            # obs[a] >= q[a] 无条件成立（强化）
        m.Add(mk >= int(round(stats[a]["q"] * 1000)))
    for v in range(nv):
        for a in range(na):
            c = int(round(pmin[v, a] * 1000))     # 车辆专属弧证书最小
            m.Add(mk >= c).OnlyEnforceIf(t[(v, a)])
            for b in range(na):
                if a == b:
                    continue
                c2 = int(round(link[v, a, b] * 1000))
                m.Add(mk >= c2).OnlyEnforceIf(y[(v, a, b)])
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.max_deterministic_time = time_limit
    solver.parameters.num_search_workers = 4
    # 预求解不吃时间上限（2026-11-28 实测：M 实例预求解卡死 1.5 h）→ 关闭，
    # 直接搜索；小模型 60 s 内可证最优
    solver.parameters.cp_model_presolve = False
    status = solver.Solve(m)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), "LB2 模型无解"
    if status == cp_model.OPTIMAL:
        val = solver.ObjectiveValue()
    else:
        # 限时未证最优：取求解器下界（有效 LB），不取可行解目标（会高估 LB2）
        val = solver.BestObjectiveBound()
        assert np.isfinite(val), "LB2 无有效下界"
    chains = []
    for v in range(nv):
        for a in range(na):
            for b in range(na):
                if a != b and solver.Value(y[(v, a, b)]):
                    chains.append((a, b))
    return val / 1000.0, link, chains


def main():
    print("=" * 72)
    print("LB2 链覆盖松弛下界（宽裕区制应 = LB1，作健全性检查）")
    print("=" * 72)
    for tag, nv, na, nb in [("S", 10, 5, 5), ("M", 25, 10, 6),
                            ("L", 50, 20, 8), ("Sc", 8, 5, 5),
                            ("Mc", 15, 10, 6), ("Lc", 30, 20, 8)]:
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        print(f"\n[{tag}] {nv} 车 × {na} 预警")
        t0 = time.time()
        stats, pmin, rects, vehs, tgts = alert_stats(inst)
        lb2, link, chains = lb2_solve(inst, stats, pmin, nv, na)
        lb1 = float(max(s["q"] for s in stats))
        print(f"  LB1 = {lb1:.4f} s | LB2 = {lb2:.4f} s "
              f"({time.time() - t0:.1f} s)")
        print(f"  最优链覆盖: {sorted(chains)}")


if __name__ == "__main__":
    main()
