# -*- coding: utf-8 -*-
"""
sci_lb2_arc.py — LB2 弧限制强化实验(2026-12-09,论文 §6.2 引用)。

把链覆盖松弛的转移项从"区域对最小欧氏距离 D[a,b]"(重叠区域退化为 0)
升级为"车辆专属弧限制转移下界":
  d'(v,a,b) = min{ 弧a×弧b 采样点欧氏最小,
                   x0_v→弧b 最小, 弧a→x0_v 最小 } − 采样修正,
  若 x0_v 对 a、b 均严格可见则取 0(同站服务两目标,转移可为零)。
有效性:条件成立时(Theorem 1)真实站位在 {x0}∪∂Ω_a 上,故真实转移
距离 ≥ d'(v,a,b) − 修正;条件失效目标回退区域 D[a,b]。

论文报告的结果(Sc-2, seed=20261602):旧 LB2 = 7.4240 s →
弧限制 LB2 = 7.4460 s(+0.022 s, 0.3%)。结论为负:链覆盖松弛可把
链条指派给任意车辆(cheapest-vehicle arbitrage),转移项仍可被
零转移车辆化解,长转移无法强制。本脚本即该机制的复现实验。
"""
import os
import time

import numpy as np

import common as cm
import sci_instances as si
import sci_lb2 as lb2m
from ortools.sat.python import cp_model
from sci_boundary_arc import observable_open

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = 200
CORR = 1.0  # 采样步长级保守修正(m)


def arc_dmin(vehs, tgts, stats, rects):
    nv, na = len(vehs), len(tgts)
    arcs = []
    for s in stats:
        pts = s["pts"]
        idx = np.linspace(0, len(pts) - 1, min(SAMPLE, len(pts))).astype(int)
        arcs.append(pts[idx])
    Dv = np.zeros((nv, na, na))
    ok = [s["cond_ok"] for s in stats]
    for v in range(nv):
        x0 = vehs[v]
        vis = [bool(observable_open(np.array([x0[0]]), np.array([x0[1]]),
                                    t[0], t[1], t[2],
                                    rects=rects)[0][0])
               for t in tgts]
        da = [np.hypot(arcs[a][:, 0] - x0[0], arcs[a][:, 1] - x0[1]).min()
              for a in range(na)]
        for a in range(na):
            for b in range(na):
                if a == b:
                    continue
                if not (ok[a] and ok[b]):
                    continue  # 留 0,回退 lb2m.dmin_matrix
                m_ab = np.hypot(arcs[a][:, None, 0] - arcs[b][None, :, 0],
                                arcs[a][:, None, 1] - arcs[b][None, :, 1]).min()
                val = min(m_ab, da[a], da[b])
                if vis[a] and vis[b]:
                    val = 0.0
                Dv[v, a, b] = max(0.0, val - CORR)
    return Dv


def lb2_arc(inst, nv, na, time_limit=60.0):
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    D0 = lb2m.dmin_matrix(na, stats)
    Dv = arc_dmin(vehs, tgts, stats, rects)
    link = np.zeros((nv, na, na))
    for v in range(nv):
        for a in range(na):
            for b in range(na):
                if a == b:
                    continue
                d = Dv[v, a, b] if Dv[v, a, b] > 0 else D0[a, b]
                link[v, a, b] = (pmin[v, a] + cm.OBS_DUR
                                 + stats[a]["tau_min"] + d / cm.VEH_SPEED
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
        m.Add(sum(t[(v, a)] for a in range(na)) <= 1)
        m.Add(sum(t[(v, a)] for a in range(na))
              + 2 * sum(y[(v, a, b)] for a in range(na) for b in range(na)
                        if a != b) <= 2)
        for a in range(na):
            m.Add(t[(v, a)]
                  + sum(y[(v, a, b)] for b in range(na) if b != a)
                  + sum(y[(v, b, a)] for b in range(na) if b != a) <= 1)
    mk = m.NewIntVar(0, M, "mk")
    for a in range(na):
        m.Add(mk >= int(round(stats[a]["q"] * 1000)))
    for v in range(nv):
        for a in range(na):
            m.Add(mk >= int(round(pmin[v, a] * 1000))).OnlyEnforceIf(t[(v, a)])
            for b in range(na):
                if a == b:
                    continue
                m.Add(mk >= int(round(link[v, a, b] * 1000))).OnlyEnforceIf(
                    y[(v, a, b)])
    m.Minimize(mk)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.max_deterministic_time = time_limit
    s.parameters.num_search_workers = 4
    s.parameters.cp_model_presolve = False
    st = s.Solve(m)
    val = (s.ObjectiveValue() if st == cp_model.OPTIMAL
           else s.BestObjectiveBound()) / 1000.0
    return val, D0, Dv


def main():
    inst = si.load_instance(si.INSTDIR + "/cor_Sc_2_8v_5a_5b.json")
    t0 = time.time()
    val, D0, Dv = lb2_arc(inst, 8, 5)
    print(f"Sc-2: 旧 LB2 = 7.4240 | 弧限制 LB2 = {val:.4f} | "
          f"UB = 16.8767 | 新 gap = {(16.8767-val)/val*100:.1f}% | "
          f"{time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
