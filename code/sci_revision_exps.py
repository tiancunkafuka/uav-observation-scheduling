# -*- coding: utf-8 -*-
"""
sci_revision_exps.py — 审稿修订实验（2026-12-04 审稿轮）：
  E1  部署安全后撤 ε ∈ {0.05, 0.25} m：最优结构在净空约束下的最优 makespan
  E2  参数扰动 ±2%（v/ω）：三钉扎结构连续再优化 makespan 变化 + 固定解重估
  E3  双视线几何检查：认证调度的各预警双视线夹角 γ
全部写入 results/sci_revision_exps.json。
"""
import json
import os

import numpy as np

import common as cm
from sci_boundary_arc import observable_open, p_arc_single, slew_at
from sci_cont_sched import DistCache, local_search

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
RESCUE = {
    ("V3", "T1"): (15.043053335469363, 87.0794024379293),
    ("V3", "T3"): (16.765599728417243, 88.6589322595486),
    ("V5", "T1"): (50.0, 93.0),
    ("V1", "T3"): (15.0, 14.0),
    ("V2", "T2"): (72.7, 1.5),
    ("V4", "T2"): (88.1, 70.8),
}
TASKS = {"V3": ["T1", "T3"], "V5": ["T1"], "V1": ["T3"],
         "V2": ["T2"], "V4": ["T2"]}
PAIR = {"T1": ["V3", "V5"], "T3": ["V3", "V1"], "T2": ["V2", "V4"]}


def _pt_box_dist(p, b):
    bx0, by0, bx1, by1, bh = b
    dx = max(bx0 - p[0], 0.0, p[0] - bx1)
    dy = max(by0 - p[1], 0.0, p[1] - by1)
    dz = max(-p[2], 0.0, p[2] - bh)
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def los_clearance(sx, sy, tx, ty, H):
    """3D LOS 段到建筑棱柱最小距离（黄金分割，精确到 ~1e-9 m）。"""
    p0 = np.array([sx, sy, cm.CAM_H])
    p1 = np.array([tx, ty, H])
    d = p1 - p0
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    clear = np.inf
    for b in cm.B_RECTS:
        a, c = 0.0, 1.0
        x1 = c - gr * (c - a)
        x2 = a + gr * (c - a)
        f1 = _pt_box_dist(p0 + d * x1, b)
        f2 = _pt_box_dist(p0 + d * x2, b)
        for _ in range(60):
            if f1 < f2:
                c, x2, f2 = x2, x1, f1
                x1 = c - gr * (c - a)
                f1 = _pt_box_dist(p0 + d * x1, b)
            else:
                a, x1, f1 = x1, x2, f2
                x2 = a + gr * (c - a)
                f2 = _pt_box_dist(p0 + d * x2, b)
        clear = min(clear, f2)
    return float(clear)


def feasible_eps(s, a, eps, tgts=None):
    tgt = (cm.TARGETS if tgts is None else tgts)[a]
    m, _, _ = observable_open(np.array([s[0]]), np.array([s[1]]),
                              tgt[0], tgt[1], tgt[2])
    if not bool(m[0]):
        return False
    return los_clearance(s[0], s[1], tgt[0], tgt[1], tgt[2]) >= eps


def coord_descent(st0, dc, eps, tasks, pair, rads=(1.0, 0.4, 0.16, 0.05),
                  iters=2, max_sweeps=30):
    """feasible_eps 版坐标轮换局部搜索（E1/E2 共用）。"""
    from sci_cont_sched import eval_config
    stations = {k: np.asarray(v, float) for k, v in st0.items()}
    keys = sorted(stations)
    best_m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair)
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
                best_s = None
                for dx in np.linspace(-rad, rad, 5):
                    for dy in np.linspace(-rad, rad, 5):
                        if dx == 0 and dy == 0:
                            continue
                        s = s0 + np.array([dx, dy])
                        if not feasible_eps(s, a, eps):
                            continue
                        st_try = dict(stations)
                        st_try[key] = s
                        m_try, _, _ = eval_config(st_try, dc, tasks=tasks,
                                                  pair=pair)
                        if m_try < best_m - 1e-12:
                            best_m, best_s = m_try, s
                if best_s is not None:
                    stations[key] = best_s
                    improved = True
    return best_m, stations


def run_pullback():
    """E1: ε ∈ {0.05, 0.25} m 净空约束下最优结构的最优 makespan。
    用 sci_cont_sched.local_search（monkeypatch feasible → feasible_eps）。"""
    import sci_cont_sched as scs
    out = {}
    dc = DistCache()
    orig_feasible = scs.feasible
    for eps in (0.05, 0.25):
        def feas(s, a, tgts=None, rects=None):
            return feasible_eps(s, a, eps, tgts=tgts)
        scs.feasible = feas
        starts = []
        rng = np.random.default_rng(7)
        # 起点1：认证站位最近 eps-可行投影（两个窗口尺度，0.05/0.1 m 网格）
        for span, step in ((1.0, 0.05), (3.0, 0.1)):
            st1 = {}
            for (v, a), (sx, sy) in RESCUE.items():
                best_s, best_d = None, np.inf
                for ox in np.arange(-span, span + 1e-9, step):
                    for oy in np.arange(-span, span + 1e-9, step):
                        s = np.array([sx + ox, sy + oy])
                        if feasible_eps(s, a, eps):
                            dd = ox * ox + oy * oy
                            if dd < best_d:
                                best_d, best_s = dd, s
                if best_s is not None:
                    st1[(v, a)] = best_s
            if len(st1) == 6:
                starts.append(st1)
        # 起点2：全场地随机净空点
        for _ in range(8):
            st0 = {}
            for v, seq in TASKS.items():
                for a in seq:
                    for _ in range(500):
                        s = rng.uniform(2, 98, 2)
                        if feasible_eps(s, a, eps):
                            st0[(v, a)] = s
                            break
                    else:
                        st0 = None
                        break
                if st0 is None:
                    break
            if st0 and len(st0) == 6:
                starts.append(st0)
        best_m, best_st = np.inf, None
        for st0 in starts:
            st, m = scs.local_search(st0, dc, tasks=TASKS, pair=PAIR)
            if m < best_m:
                best_m, best_st = m, st
        assign = {v: [(a, tuple(best_st[(v, a)])) for a in seq]
                  for v, seq in TASKS.items()}
        obs, _ = cm.simulate(assign)
        mk = max(obs.values())
        out[f"eps_{eps}"] = {"makespan": float(best_m),
                             "sim": float(mk),
                             "stations": {f"{v}->{a}": [float(x), float(y)]
                                           for (v, a), (x, y) in best_st.items()}}
        print(f"[E1] eps={eps} m: makespan {best_m:.4f} s (sim {mk:.4f})",
              flush=True)
    scs.feasible = orig_feasible
    return out


def run_param_perturb():
    """E2: ±2% v/ω 扰动下三钉扎结构（V3 双班车家族）的再优化 makespan。"""
    out = {}
    dc = DistCache()
    base_v, base_om = cm.VEH_SPEED, cm.GIMBAL_OMEGA
    try:
        for tag, dv, dom in (("v+2%", 1.02, 1.0), ("v-2%", 0.98, 1.0),
                             ("w+2%", 1.0, 1.02), ("w-2%", 1.0, 0.98)):
            cm.VEH_SPEED = base_v * dv
            cm.GIMBAL_OMEGA = base_om * dom
            st0 = {k: np.asarray(v, float) for k, v in RESCUE.items()}
            m, st = coord_descent(st0, dc, 0.0, TASKS, PAIR)
            # 固定原解重估（不重优化）
            from sci_cont_sched import eval_config
            m_fixed, _, _ = eval_config({k: np.asarray(v, float)
                                         for k, v in RESCUE.items()},
                                        dc, tasks=TASKS, pair=PAIR)
            out[tag] = {"reopt_makespan": float(m),
                        "fixed_makespan": float(m_fixed)}
            print(f"[E2] {tag}: reopt {m:.4f} s, fixed-schedule "
                  f"{m_fixed:.4f} s", flush=True)
    finally:
        cm.VEH_SPEED, cm.GIMBAL_OMEGA = base_v, base_om
    return out


def run_geometry_check():
    """E3: 认证调度各预警的双视线夹角 γ（目标处视线方向夹角）。"""
    out = {}
    for a, vs in PAIR.items():
        tx, ty, H = cm.TARGETS[a]
        vecs = []
        for v in vs:
            sx, sy = RESCUE[(v, a)]
            u = np.array([tx - sx, ty - sy])
            vecs.append(u / np.hypot(*u))
        cosg = np.clip(np.dot(vecs[0], vecs[1]), -1, 1)
        gamma = float(np.degrees(np.arccos(np.abs(cosg))))
        if abs(cosg) > 1 - 1e-9:
            gamma = 0.0
        # 更稳妥：直接用无绝对值角度（交点角 0-180）
        g2 = float(np.degrees(np.arccos(np.clip(np.dot(vecs[0], vecs[1]),
                                                -1, 1))))
        out[a] = {"intersection_angle_deg": g2,
                  "sin_abs": float(np.sin(np.radians(g2)))}
        print(f"[E3] {a}: γ = {g2:.1f}°", flush=True)
    return out


if __name__ == "__main__":
    res = {"E1_pullback": run_pullback(),
           "E2_param": run_param_perturb(),
           "E3_geometry": run_geometry_check()}
    with open(os.path.join(RESDIR, "sci_revision_exps.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved results/sci_revision_exps.json")
