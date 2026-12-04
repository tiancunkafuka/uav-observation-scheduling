# -*- coding: utf-8 -*-
"""
sci_lipschitz_check.py — 任务 1 数值核验（Lipschitz 量化界，2026-12-04）。

核验四件事：
  (1) 每站位 Lipschitz 常数 L_a = 1/v + L_τ(a)，
      L_τ(a) = (1/ω)·max(1/r_min(a), 1/(H_a-2))，r_min = 仰角圆半径；
  (2) 松弛界：验证网格 0.05 m → δ = h√2/2 = 3.5 cm；
      关键链（双班车 V3: T1→T3）= max 分支 + 转移：
      松弛 = (2·L_T1 + L_T3)·δ；保守口径（六站位求和）另列；
  (3) 最优解复核：simulate 逐预警 obs、绑定链、窗口网格全可观测
      （可观测过滤器零丢弃 → 映射距离 δ 成立）、闭约定可行性 + LOS 净距；
  (4) 165 非钉扎结构余量：由钉扎阈值规则（m_best ≥ best+0.25）保证，
      从 _recertify_run3.log 的完成统计复核。

用法:
  python sci_lipschitz_check.py quick   快速核验（无 CP-SAT，~1 min）
  python sci_lipschitz_check.py full    quick + 12 排列复验（~8 min）
"""
import json
import os
import re
import sys

import numpy as np

import common as cm
from ortools.sat.python import cp_model
from sci_boundary_arc import boundary_points, observable_open, p_arc_single, slew_at
from sci_cont_sched import DistCache, feasible, local_search
from sci_cont_sweep import make_configs
from sci_cpsat_compare import PAPER_STATIONS, exact_dist_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

ALERTS = list(cm.TARGETS)
OMEGA = np.deg2rad(cm.GIMBAL_OMEGA)          # rad/s
V = cm.VEH_SPEED
H_GRID = 0.05                                 # 验证网格间距 m
DELTA = H_GRID * np.sqrt(2.0) / 2.0           # 网格最大半径 m
GRID_EXACT = 10.3495                          # 网格口径精确下界 s
INCUMBENT = 10.3521                           # 连续最优 s
CP_ROUND = 10.3520                            # 钉扎 CP-SAT（毫秒舍入模型）

RESCUE_STATIONS = {
    ("V3", "T1"): (15.043053335469363, 87.0794024379293),
    ("V3", "T3"): (16.765599728417243, 88.6589322595486),
    ("V5", "T1"): (50.0, 93.0),
    ("V1", "T3"): (15.0, 14.0),
    ("V2", "T2"): (72.7, 1.5),
    ("V4", "T2"): (88.1, 70.8),
}


# ----------------------------------------------------------------------
# (1) Lipschitz 常数
# ----------------------------------------------------------------------
def lipschitz_table():
    rows = {}
    for a in ALERTS:
        H = cm.TARGETS[a][2]
        r_min = (H - cm.CAM_H) / np.tan(np.deg2rad(80.0))
        l_tau = (1.0 / OMEGA) * max(1.0 / r_min, 1.0 / (H - cm.CAM_H))
        rows[a] = {"H": H, "r_min": r_min, "L_tau": l_tau, "L": 1.0 / V + l_tau}
    return rows


# ----------------------------------------------------------------------
# (3a) 最优解模拟复核
# ----------------------------------------------------------------------
def simulate_rescue():
    assign = {
        "V3": [("T1", RESCUE_STATIONS[("V3", "T1")]),
               ("T3", RESCUE_STATIONS[("V3", "T3")])],
        "V5": [("T1", RESCUE_STATIONS[("V5", "T1")])],
        "V1": [("T3", RESCUE_STATIONS[("V1", "T3")])],
        "V2": [("T2", RESCUE_STATIONS[("V2", "T2")])],
        "V4": [("T2", RESCUE_STATIONS[("V4", "T2")])],
    }
    obs, _ = cm.simulate(assign)
    mk = max(obs.values())
    return obs, mk


# ----------------------------------------------------------------------
# (3b) 窗口网格全可观测检查 + 闭约定可行性 + LOS 净距
# ----------------------------------------------------------------------
def los_clearance(sx, sy, tx, ty, H, step_m=0.0005):
    """3D LOS 段到建筑棱柱的最小距离（密集采样）。"""
    L = np.hypot(tx - sx, ty - sy)
    n = int(np.ceil(L / step_m)) + 1
    t = np.linspace(0.0, 1.0, n)
    px = sx + t * (tx - sx)
    py = sy + t * (ty - sy)
    pz = cm.CAM_H + t * (H - cm.CAM_H)
    clear = np.inf
    for (bx0, by0, bx1, by1, bh) in cm.B_RECTS:
        dx = np.maximum(np.maximum(bx0 - px, px - bx1), 0.0)
        dy = np.maximum(np.maximum(by0 - py, py - by1), 0.0)
        dz = np.maximum(np.maximum(-pz, 0.0), pz - bh)
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        clear = min(clear, float(d.min()))
    return clear


def window_delta_eff(sx, sy, a):
    """窗口内"可观测点 -> 最近可观测格点"的最坏映射距离（密集采样实测）。

    格点 = 窗口 0.05 m 网格的可观测点（与 certify_one 候选一致）；
    连续点 = 窗口 0.01 m 密集采样中的可观测点。
    返回 (max_dist_m, n_samples)。内部窗口应 ≈ h√2/2 = 0.0354 m；
    掠射窗口给出实例专属 δ_eff。
    """
    tx, ty, H = cm.TARGETS[a]
    g = np.arange(-0.25, 0.25 + 1e-9, 0.05)
    X, Y = np.meshgrid(sx + g, sy + g)
    om, _, _ = observable_open(X.ravel(), Y.ravel(), tx, ty, H)
    grid = np.stack([X.ravel()[om], Y.ravel()[om]], 1)     # 候选格点
    d = np.arange(-0.25, 0.25 + 1e-9, 0.01)
    X2, Y2 = np.meshgrid(sx + d, sy + d)
    om2, _, _ = observable_open(X2.ravel(), Y2.ravel(), tx, ty, H)
    pts = np.stack([X2.ravel()[om2], Y2.ravel()[om2]], 1)  # 可观测连续点
    dd = np.hypot(pts[:, 0, None] - grid[None, :, 0],
                  pts[:, 1, None] - grid[None, :, 1])
    return float(dd.min(axis=1).max()), len(pts)


def station_checks(stations):
    """按 (v,a)->(sx,sy) 检查：闭约定可行、窗口全可观测、LOS 净距。"""
    out = {}
    for (v, a), (sx, sy) in stations.items():
        tx, ty, H = cm.TARGETS[a]
        m, _, _ = cm.observable(np.array([sx]), np.array([sy]), tx, ty, H)
        closed_ok = bool(m[0])
        g = np.arange(-0.25, 0.25 + 1e-9, 0.01)
        X, Y = np.meshgrid(sx + g, sy + g)
        om, _, _ = observable_open(X.ravel(), Y.ravel(), tx, ty, H)
        n_pts = X.size
        n_obs = int(om.sum())
        out[f"{v}->{a}"] = {"closed_ok": closed_ok, "win_pts": n_pts,
                            "win_obs": n_obs,
                            "win_all_obs": n_obs == n_pts,
                            "los_clear_m": los_clearance(sx, sy, tx, ty, H)}
    return out


# ----------------------------------------------------------------------
# (4) 完成日志复核 + 余量规则
# ----------------------------------------------------------------------
def parse_completed_log():
    log = os.path.join(RESDIR, "_recertify_run3.log")
    try:
        txt = open(log, encoding="utf-8").read()
    except FileNotFoundError:
        return None
    m = re.search(r"评估 (\d+) 个结构 \(CP-SAT 验证 (\d+) 次\), LB 剪枝 (\d+)",
                  txt)
    m2 = re.search(r"全局最优: ([\d.]+) s", txt)
    return {
        "n_eval": int(m.group(1)), "n_cp": int(m.group(2)),
        "n_skip": int(m.group(3)), "best": float(m2.group(1)),
        "non_pinned": int(m.group(1)) - int(m.group(2)),
    }


# ----------------------------------------------------------------------
# full: 12 排列复验（连续搜索 + 钉扎 CP-SAT，带状态捕获）
# ----------------------------------------------------------------------
def certify_one_status(tasks, pair, sol, time_limit_s=30.0):
    """certify_one 复刻，但返回 (obj_s, status_name)。"""
    m = cp_model.CpModel()
    M_MS = 60000 * 1000
    cands = {}
    for v, seq in tasks.items():
        is_double = (len(seq) == 2)
        for a in seq:
            tx, ty, H = cm.TARGETS[a]
            sel = []
            if not is_double:
                pts, _, _ = boundary_points(cm.TARGETS[a])
                sel.append(pts[::max(1, int(round(4.0 / 0.05)))])
            for (sx0, sy0) in PAPER_STATIONS[a]:
                gx = np.arange(sx0 - 1.0, sx0 + 1.0 + 1e-9, 0.5)
                gy = np.arange(sy0 - 1.0, sy0 + 1.0 + 1e-9, 0.5)
                X, Y = np.meshgrid(gx, gy)
                om, _, _ = observable_open(X.ravel(), Y.ravel(), tx, ty, H)
                sel.append(np.stack([X.ravel()[om], Y.ravel()[om]], 1))
            if (v, a) in sol:
                sx, sy = sol[(v, a)]
                gx = np.arange(sx - 0.25, sx + 0.25 + 1e-9, 0.05)
                gy = np.arange(sy - 0.25, sy + 0.25 + 1e-9, 0.05)
                X, Y = np.meshgrid(gx, gy)
                om, _, _ = observable_open(X.ravel(), Y.ravel(), tx, ty, H)
                sel.append(np.stack([X.ravel()[om], Y.ravel()[om]], 1))
            cands[(v, a)] = np.vstack(sel)
    st, point = {}, {}
    for v, seq in tasks.items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            C = cands[(v, a)]
            d = exact_dist_matrix(v0.reshape(1, 2), C)[0][0]
            P = (d / cm.VEH_SPEED + slew_at(C, cm.TARGETS[a])) * 1000.0
            st[(v, a)] = m.NewIntVar(0, len(C) - 1, f"st_{v}_{a}")
            point[(v, a)] = m.NewIntVar(0, M_MS, f"point_{v}_{a}")
            m.AddElement(st[(v, a)], np.round(P).astype(int).tolist(),
                         point[(v, a)])
    obs = {a: m.NewIntVar(0, M_MS, f"obs_{a}") for a in pair}
    for v, seq in tasks.items():
        for a in seq:
            m.Add(obs[a] >= point[(v, a)])
    for v, seq in tasks.items():
        if len(seq) == 2:
            a, b = seq
            Ca, Cb = cands[(v, a)], cands[(v, b)]
            dAB = exact_dist_matrix(Ca, Cb)[0]
            tab = (slew_at(Ca, cm.TARGETS[a])[:, None]
                   + dAB / cm.VEH_SPEED
                   + slew_at(Cb, cm.TARGETS[b])[None, :])
            za = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"za_{v}")
            m.AddMultiplicationEquality(za, st[(v, a)], len(Cb))
            z = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"z_{v}")
            m.Add(z == za + st[(v, b)])
            trans = m.NewIntVar(0, M_MS, f"trans_{v}")
            m.AddElement(z, np.round(tab * 1000.0).astype(int).ravel().tolist(),
                         trans)
            m.Add(obs[b] >= obs[a] + 5000 + trans)
    mk = m.NewIntVar(0, M_MS, "makespan")
    for a in pair:
        m.Add(mk >= obs[a])
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.max_deterministic_time = time_limit_s
    solver.parameters.num_search_workers = 8
    status = solver.Solve(m)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return solver.ObjectiveValue() / 1000.0, solver.StatusName(status)
    return np.inf, solver.StatusName(status)


def rerun_12_permutations():
    """V3:T1→T3 家族 12 排列：连续搜索（复刻 recertify 起点协议）+ 钉扎 CP-SAT。"""
    kepts = {a: boundary_points(cm.TARGETS[a])[2] for a in ALERTS}
    pmin = {}
    for a in ALERTS:
        for vi, v in enumerate(cm.VNAMES):
            p, _, argpts = p_arc_single(cm.VINIT[vi], cm.TARGETS[a],
                                        kept=kepts[a])
            pmin[(v, a)] = p
    dc = DistCache()
    reseed_st = RESCUE_STATIONS
    rows = []
    for idx, (cfg, tasks, pair) in enumerate(make_configs()):
        if cfg[0] != "V3" or cfg[1] != "T1" or cfg[2] != "T3":
            continue
        # 起点：v0/弧 argmin 双起点 + 重播种起点（V3 家族全用）
        starts = []
        st1, st2 = {}, {}
        for v, seq in tasks.items():
            v0 = cm.VINIT[cm.VNAMES.index(v)]
            for a in seq:
                _, _, argpts = p_arc_single(v0, cm.TARGETS[a], kept=kepts[a])
                arg_s = (np.asarray(argpts[0], float) if len(argpts)
                         else v0.astype(float))
                st1[(v, a)] = (v0.astype(float) if feasible(v0, a) else arg_s)
                st2[(v, a)] = arg_s
        starts += [st1, st2]
        st_r = {}
        for w2, seq in tasks.items():
            v00 = cm.VINIT[cm.VNAMES.index(w2)]
            for x2 in seq:
                if (w2, x2) in reseed_st:
                    st_r[(w2, x2)] = np.asarray(reseed_st[(w2, x2)], float)
                elif feasible(v00, x2):
                    st_r[(w2, x2)] = v00.astype(float)
                else:
                    st_r[(w2, x2)] = np.asarray((50.0, 50.0))
        starts += [st_r]
        m_best, st_best = np.inf, None
        for st0 in starts:
            st, m = local_search(st0, dc, tasks=tasks, pair=pair)
            if m < m_best:
                m_best, st_best = m, st
        rng = np.random.default_rng(42 + idx)
        for _ in range(2):
            st0 = {}
            for (v, a) in sorted(st1):
                pts = np.vstack([p for _, p in kepts[a]])
                j = rng.integers(len(pts))
                s = pts[j] + rng.normal(0, 1.0, 2)
                st0[(v, a)] = (np.asarray(s, float) if feasible(s, a)
                               else np.asarray(pts[j], float))
            if len(st0) == len(st1):
                st, m = local_search(st0, dc, tasks=tasks, pair=pair)
                if m < m_best:
                    m_best, st_best = m, st
        row = {"pa": cfg[3], "pb": cfg[4], "c2": f"{cfg[6]}+{cfg[7]}",
               "m_best": float(m_best)}
        if m_best < INCUMBENT + 0.25:
            obj, status = certify_one_status(tasks, pair, st_best, 30.0)
            row["cp"] = [float(obj), status]
            row["stations"] = {f"{v}->{a}": [float(s[0]), float(s[1])]
                               for (v, a), s in st_best.items()}
            print(f"  {cfg[3]}/{cfg[4]}/{cfg[6]}+{cfg[7]}: 连续 {m_best:.4f}"
                  f" | CP-SAT {obj:.4f} ({status})", flush=True)
        else:
            row["cp"] = None
            print(f"  {cfg[3]}/{cfg[4]}/{cfg[6]}+{cfg[7]}: 连续 {m_best:.4f}"
                  f" | 未钉扎", flush=True)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "quick"
    res = {}

    print("=" * 72)
    print("(1) 每站位 Lipschitz 常数")
    print("=" * 72)
    lt = lipschitz_table()
    for a, r in lt.items():
        print(f"  {a}: r_min={r['r_min']:.4f} m, L_tau={r['L_tau']:.4f} s/m, "
              f"L={r['L']:.4f} s/m")
    res["lipschitz"] = {a: {k: float(v) for k, v in r.items()} for a, r in lt.items()}

    L = {a: lt[a]["L"] for a in ALERTS}
    # 映射半径三档：内部站位 δ_int = h√2/2（窗口全可观测 → 最近格点可观测）；
    # 掠射站位：一般包络 δ_env = h√2/2 + h√2 = 3h√2/2
    #（最近格点可能被遮挡 → 最近可观测格点取"边界线所在格元的角点"），
    # 实例专属 δ_eff 由窗口密集采样实测。
    delta_env = 1.5 * H_GRID * np.sqrt(2.0)
    slack_crit = (2 * L["T1"] + L["T3"]) * DELTA               # 两站位全内部
    slack_env = 2 * L["T1"] * DELTA + L["T3"] * delta_env      # s3 包络
    slack_sum = 2 * (L["T1"] + L["T2"] + L["T3"]) * DELTA
    print(f"\n(2) 松弛界: delta_int = {DELTA:.5f} m, "
          f"delta_env = {delta_env:.5f} m")
    print(f"  关键链 (2·L_T1·d_int + L_T3·d_env) = {slack_env * 1000:.1f} ms")
    print(f"  （两站位全内部口径 = {slack_crit * 1000:.1f} ms; "
          f"保守六站位求和 = {slack_sum * 1000:.1f} ms）")
    print(f"  包络口径连续下界 = 10.3495 - {slack_env*1000:.1f} ms = "
          f"{GRID_EXACT - slack_env:.4f} s"
          f"（缺口 {(INCUMBENT - (GRID_EXACT - slack_env))*1000:.1f} ms）")
    res["slack"] = {"delta_int_m": DELTA, "delta_env_m": delta_env,
                    "slack_crit_s": slack_crit, "slack_env_s": slack_env,
                    "slack_sum_s": slack_sum}

    print("\n" + "=" * 72)
    print("(3a) 最优解模拟复核")
    print("=" * 72)
    obs, mk = simulate_rescue()
    for a in sorted(obs):
        print(f"  obs[{a}] = {obs[a]:.4f} s")
    print(f"  makespan = {mk:.4f} s (应为 10.3521)")
    print(f"  T2 余量 = {mk - obs['T2']:.4f} s")
    res["sim"] = {"obs": {a: float(obs[a]) for a in obs},
                  "makespan": float(mk)}

    print("\n(3b) 窗口全可观测 + 闭约定 + LOS 净距 + 映射半径 δ_eff")
    wc = station_checks(RESCUE_STATIONS)
    for k, r in wc.items():
        v, a = k.split("->")
        de, ns = window_delta_eff(RESCUE_STATIONS[(v, a)][0],
                                  RESCUE_STATIONS[(v, a)][1], a)
        r["delta_eff_m"] = de
        r["n_samples"] = ns
        print(f"  {k}: 闭约定可行={r['closed_ok']}, 窗口 {r['win_pts']} 点"
              f" 全可观测={r['win_all_obs']}, LOS 净距={r['los_clear_m']:.4f} m,"
              f" δ_eff={de * 1000:.1f} mm ({ns} 采样点)")
    res["windows"] = wc

    d1 = wc["V3->T1"]["delta_eff_m"]
    d3 = wc["V3->T3"]["delta_eff_m"]
    slack_inst = 2 * L["T1"] * d1 + L["T3"] * d3
    cont_bound_inst = GRID_EXACT - slack_inst
    print(f"\n(2b) 实例专属松弛: δ_eff(V3@T1)={d1*1000:.1f} mm, "
          f"δ_eff(V3@T3)={d3*1000:.1f} mm")
    print(f"  松弛 = 2·L_T1·d1 + L_T3·d3 = {slack_inst*1000:.1f} ms")
    print(f"  连续口径下界 = {cont_bound_inst:.4f} s")
    print(f"  对最优 10.3521 的最大缺口 = "
          f"{(INCUMBENT - cont_bound_inst)*1000:.1f} ms")
    res["slack"]["delta_eff_v3t1_m"] = d1
    res["slack"]["delta_eff_v3t3_m"] = d3
    res["slack"]["slack_inst_s"] = slack_inst
    res["slack"]["cont_bound_inst_s"] = cont_bound_inst
    res["slack"]["deficit_inst_s"] = INCUMBENT - cont_bound_inst

    # 弧 argmin 是否落在窗口网格内（单任务站位 arc 证书可用性的前提）
    print("\n(3c) 单任务站位 vs 弧 argmin（窗口须包含 argmin 附近格点）")
    kepts = {a: boundary_points(cm.TARGETS[a])[2] for a in ALERTS}
    argmin_checks = {}
    for (v, a), (sx, sy) in RESCUE_STATIONS.items():
        if v == "V3":
            continue
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        p, _, argpts = p_arc_single(v0, cm.TARGETS[a], kept=kepts[a])
        am = np.asarray(argpts[0], float)
        d = np.hypot(am[0] - sx, am[1] - sy)
        argmin_checks[f"{v}->{a}"] = {"argmin": am.tolist(),
                                      "dist_to_sol_m": float(d),
                                      "in_window": bool(d <= 0.25)}
        print(f"  {v}->{a}: argmin {am.round(3)} 距解站 {d:.4f} m, "
              f"在窗口内={d <= 0.25}")
    res["argmin_checks"] = argmin_checks

    print("\n(4) 完成日志复核")
    log = parse_completed_log()
    if log is None:
        print("  历史认证日志 (_recertify_run3.log) 不在本仓库：跳过日志交叉核对。")
        print("  （论文认证口径 n_eval=168 / n_cp=3 / n_skip=192，见论文 §5。）")
    else:
        for k, v in log.items():
            print(f"  {k} = {v}")
        assert log["n_eval"] == 168 and log["n_skip"] == 192 and log["n_cp"] == 3, \
            "完成日志与论文口径不符!"
        print("  余量规则: 非钉扎结构 m_best >= best+0.25, best<=10.3521"
              " -> m_best >= 10.6020 s")
        res["log"] = log

    if mode == "full":
        print("\n" + "=" * 72)
        print("(5) 12 排列复验（连续搜索 + 钉扎 CP-SAT，~8 min）")
        print("=" * 72)
        rows = rerun_12_permutations()
        res["perm12"] = rows
        tied = [r for r in rows if r["cp"] and abs(r["cp"][0] - CP_ROUND) < 1e-9]
        print("\n钉扎并证得 10.3520 的结构:")
        for r in tied:
            print(f"  pa={r['pa']} pb={r['pb']} T2:{r['c2']} ({r['cp'][1]})")
            st = {tuple(k.split("->")): tuple(v) for k, v in r["stations"].items()}
            for k, rr in station_checks(st).items():
                print(f"    {k}: 闭约定={rr['closed_ok']}, "
                      f"窗口全可观测={rr['win_all_obs']}, "
                      f"LOS 净距={rr['los_clear_m']:.4f} m")

    out = os.path.join(RESDIR, "sci_lipschitz_check.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
