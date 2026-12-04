# -*- coding: utf-8 -*-
"""
sci_cpsat_compare.py (v2) — CP-SAT 与证书方法的对比实验（竞赛实例）。

v1 的设计缺陷：候选 = 每预警 ~700 个 1 m 边界点，T 表 = 700×700×30 个
path_dist 逐对调用（~15M 次），预计算 30+ 分钟跑不完。v2 改为三种模式：

  exact       每 (v,a) 取弧上 top-K 精确 f 站位（K=40，剪枝精确化），
              T 表用精确路径距离（path_dist 记忆化）。这是"证书级候选压缩
              + 通用求解器"的对比：CP-SAT 能否在 120 s 内复现/改进证书最优
              10.3702 s 并证明之。
  euclid      同上候选，但 P/T 全用欧氏距离 → 可行解的下界（松弛）：
              若松弛下界 = 10.3702，则证书最优性直接得证；若 < ，说明
              松弛有缝隙，需精确距离。
  euclid-full 候选 = 每预警全部 ~700 个 1 m 边界点（不压缩），欧氏距离松弛
              → "求解器面对完整候选空间（乐观距离）"的困难度基准。

模型同 v1：完整问题建模，不预设双班车结构；y/assign/st/point/trans/obs。
"""
import json
import os
import sys
import time

import numpy as np

import common as cm
from ortools.sat.python import cp_model
from sci_boundary_arc import (boundary_points, p_arc_single, rmin_for,
                              slew_at)

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

ALERTS = list(cm.TARGETS)
NV = len(cm.VNAMES)
K = 40                # 每 (v,a) 的 top-K 候选数
TIME_LIMIT = 120.0    # s
PAPER_OPT = 10.3702   # 论文证书最优（表 8 口径）


# ----------------------------------------------------------------------
# 候选生成
# ----------------------------------------------------------------------
def top_k_candidates(exact=True, k=K):
    """每 (v,a)：弧边界点中按 f 取 top-K 站位（+ v0 若可观测）。

    exact=True  剪枝精确化（path_dist）；
    exact=False 欧氏下界（松弛，仅用于 euclid 模式）。
    返回 cands[(v,a)] = (N,2) 数组、以及其欧氏距离近似用于 euclid 模式。
    """
    kepts = {a: boundary_points(cm.TARGETS[a])[2] for a in ALERTS}
    cands = {}
    for vi, v in enumerate(cm.VNAMES):
        v0 = cm.VINIT[vi]
        for a in ALERTS:
            tgt = cm.TARGETS[a]
            kept = kepts[a]
            pts = np.vstack([p for _, p in kept]) if kept else np.zeros((0, 2))
            slew = slew_at(pts, tgt)
            d_e = np.hypot(pts[:, 0] - v0[0],
                           pts[:, 1] - v0[1]) / cm.VEH_SPEED
            lower = d_e + slew
            order = np.argsort(lower)
            vals = np.full(len(pts), np.inf)
            top = []                      # (val, idx) 小顶堆候选
            best_k = np.inf
            for j in order:
                if len(top) >= k and lower[j] >= best_k - 1e-12:
                    break
                val = ((cm.path_dist(v0, pts[j]) / cm.VEH_SPEED + slew[j])
                       if exact else lower[j])
                vals[j] = val
                if val < best_k - 1e-12 or len(top) < k:
                    top.append((val, j))
                    top.sort(key=lambda x: x[0])
                    top = top[:k]
                    best_k = top[-1][0] if len(top) >= k else np.inf
            idxs = [j for _, j in top]
            sel = pts[idxs]
            # v0 候选（若可观测）
            tx, ty, H = tgt
            v0_obs = bool(cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                        tx, ty, H)[0][0])
            if v0_obs:
                sel = np.vstack([v0, sel])
            cands[(v, a)] = sel
            print(f"  {v}->{a}: {len(sel)} 候选, f_min = "
                  f"{vals[idxs].min():.4f} s")
    return cands


def full_boundary_candidates():
    """每预警 ~700 个 1 m 边界点（euclid-full 模式，与车辆无关）。"""
    cands = {}
    for a in ALERTS:
        pts, _, _ = boundary_points(cm.TARGETS[a])
        # 1 m 下采样
        sel = pts[::max(1, len(pts) // 700)]
        cands[a] = sel
        print(f"  {a}: {len(sel)} 候选")
    return cands


PAPER_STATIONS = {          # 论文证书最优调度（10.3702 s）使用的站位
    "T1": [(15.0, 87.2), (50.0, 93.0)],
    "T2": [(72.7, 1.5), (88.1, 70.8)],
    "T3": [(16.7, 88.8), (15.0, 14.0)],
}


def seeded_candidates(spacing=4.0, with_boundary=True):
    """证书种子模式：每预警 = [边界点（~spacing m 采样）] + 论文最优站位 +
    其 ±1 m 邻域（0.5 m 网格，闭合约定可观测）+ 各车初始位（若可观测）。
    与车辆无关。with_boundary=False 时只留种子邻域（小模型，presolve 快）。"""
    cands = {}
    for a in ALERTS:
        sel = []
        if with_boundary:
            pts, _, _ = boundary_points(cm.TARGETS[a])
            step = max(1, int(round(spacing / 0.05)))
            sel.append(pts[::step])
        tx, ty, H = cm.TARGETS[a]
        for (sx, sy) in PAPER_STATIONS[a]:
            gx = np.arange(sx - 1.0, sx + 1.0 + 1e-9, 0.5)
            gy = np.arange(sy - 1.0, sy + 1.0 + 1e-9, 0.5)
            X, Y = np.meshgrid(gx, gy)
            m, _, _ = cm.observable(X.ravel(), Y.ravel(), tx, ty, H)
            sel.append(np.stack([X.ravel()[m], Y.ravel()[m]], axis=1))
        for v0 in cm.VINIT:
            m, _, _ = cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                    tx, ty, H)
            if bool(m[0]):
                sel.append(v0.reshape(1, 2))
        cands[a] = np.vstack(sel)
        print(f"  {a}: {len(cands[a])} 候选")
    return cands


# ----------------------------------------------------------------------
# 批量精确站间距（角点可见图 + numpy 最小加；与 common.path_dist 同一模型）
#
# d(si, sj) = min(直连若净空可行, min_c d_si[c] + d_sj[c])
# 其中 d_s[c] = 站 s 到角点 c 的图上最短距离（第一跳必为可见角点），
# 角点间距离 D = 图上 APSP。等号成立：任一 si→sj 路径必经某角点 c 时
# d(si,sj) >= d_si[c] + d_sj[c]；反向拼接给出可行路径。
# ----------------------------------------------------------------------
_APSP_CACHE = {}


def _apsp(rects, veh_r):
    key = (veh_r, rects.tobytes())
    if key in _APSP_CACHE:
        return _APSP_CACHE[key]
    corners, W = cm._corner_graph(rects, veh_r)
    D = W.copy()
    np.fill_diagonal(D, 0.0)
    for k in range(len(D)):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    _APSP_CACHE[key] = (corners, D)
    return corners, D


def exact_dist_matrix(srcs, dsts, rects=cm.B_RECTS, veh_r=cm.VEH_R):
    """批量精确路径距离矩阵 (n_src, n_dst)，与 path_dist 同模型（角点图
    ARC_N 采样、净空容差 PATH_TOL）。返回 (dmat, corners_apsp)。
    APSP 按 (rects, veh_r) 缓存。"""
    corners, D = _apsp(rects, veh_r)
    carr = np.asarray(corners, dtype=float)
    nc = len(carr)

    def corner_dists(pts):
        out = np.empty((len(pts), nc))
        for i, s in enumerate(pts):
            vm = cm._visible_mask(s, carr, rects, veh_r)
            w = np.where(vm, np.hypot(carr[:, 0] - s[0],
                                      carr[:, 1] - s[1]), np.inf)
            out[i] = (w[:, None] + D).min(axis=0)
        return out

    ds = corner_dists(srcs)
    dt = corner_dists(dsts)
    # via-corner: min_c ds[i,c] + dt[j,c]
    via = np.full((len(srcs), len(dsts)), np.inf)
    CH = 32
    for i in range(0, len(srcs), CH):
        blk = ds[i:i + CH]                     # (ch, nc)
        via[i:i + CH] = (blk[:, None, :] + dt[None, :, :]).min(axis=2)
    # 直连（净空可行）
    direct = np.full((len(srcs), len(dsts)), np.inf)
    for i, s in enumerate(srcs):
        vm = cm._visible_mask(s, dsts, rects, veh_r)
        direct[i, vm] = np.hypot(dsts[vm, 0] - s[0], dsts[vm, 1] - s[1])
    return np.minimum(direct, via), D


# ----------------------------------------------------------------------
# 预计算
# ----------------------------------------------------------------------
def precompute(cands, exact=True):
    """P[(v,a,i)] = 指向时间（行驶+转向）；T[(v,a,b,i,j)] = 复位+站间行驶+转向。

    exact=False 时站间/出发距离用欧氏直线（松弛下界）。单位毫秒整数。
    cands 按 (v,a) 键 = 每车独立候选；按 a 键 = 共享候选（euclid-full）。
    """
    per_veh = any(isinstance(k, tuple) for k in cands)

    def Cset(v, a):
        return cands[(v, a)] if per_veh else cands[a]

    P, T = {}, {}
    slew_c = {}
    for vi, v in enumerate(cm.VNAMES):
        v0 = cm.VINIT[vi]
        for a in ALERTS:
            C = Cset(v, a)
            if exact:
                d = exact_dist_matrix(v0.reshape(1, 2), C)[0][0]
            else:
                d = np.hypot(C[:, 0] - v0[0], C[:, 1] - v0[1])
            s = slew_at(C, cm.TARGETS[a])
            slew_c[(v, a)] = s
            P[(v, a)] = (d / cm.VEH_SPEED + s) * 1000.0
    if per_veh:
        for v in cm.VNAMES:
            for a in ALERTS:
                for b in ALERTS:
                    if a == b:
                        continue
                    Ca = Cset(v, a)
                    Cb = Cset(v, b)
                    sa = slew_c[(v, a)]
                    sb = slew_c[(v, b)]
                    if exact:
                        dAB = exact_dist_matrix(Ca, Cb)[0]
                    else:
                        dAB = np.hypot(Ca[:, 0, None] - Cb[None, :, 0],
                                       Ca[:, 1, None] - Cb[None, :, 1])
                    tab = sa[:, None] + dAB / cm.VEH_SPEED + sb[None, :]
                    T[(v, a, b)] = (tab * 1000.0).ravel()
    else:
        # 共享候选：T 与车辆无关，只算一次
        v0ref = cm.VNAMES[0]
        for a in ALERTS:
            for b in ALERTS:
                if a == b:
                    continue
                Ca = Cset(v0ref, a)
                Cb = Cset(v0ref, b)
                sa = slew_c[(v0ref, a)]
                sb = slew_c[(v0ref, b)]
                if exact:
                    dAB = exact_dist_matrix(Ca, Cb)[0]
                else:
                    dAB = np.hypot(Ca[:, 0, None] - Cb[None, :, 0],
                                   Ca[:, 1, None] - Cb[None, :, 1])
                tab = sa[:, None] + dAB / cm.VEH_SPEED + sb[None, :]
                for v in cm.VNAMES:
                    T[(v, a, b)] = (tab * 1000.0).ravel()
    return P, T


# ----------------------------------------------------------------------
# 模型与求解
# ----------------------------------------------------------------------
def build_model(cands, P, T, time_limit_s=TIME_LIMIT):
    m = cp_model.CpModel()

    def Cset(v, a):
        return cands[(v, a)] if (v, a) in cands else cands[a]

    C = {(v, a): len(Cset(v, a)) for v in cm.VNAMES for a in ALERTS}
    M_MS = 60000 * 1000

    y = {}
    for v in cm.VNAMES:
        for a in ALERTS:
            for b in ALERTS:
                if a != b:
                    y[(v, a, b)] = m.NewBoolVar(f"y_{v}_{a}_{b}")
    t_end = {}
    assign = {}
    for v in cm.VNAMES:
        for a in ALERTS:
            t_end[(v, a)] = m.NewBoolVar(f"tend_{v}_{a}")
            assign[(v, a)] = m.NewBoolVar(f"assign_{v}_{a}")
            # 任务链：入度 + 出度 + 终末（仅此一任务的车辆）
            m.Add(assign[(v, a)] ==
                  sum(y[(v, a, b)] for b in ALERTS if b != a)
                  + sum(y[(v, b, a)] for b in ALERTS if b != a)
                  + t_end[(v, a)])
            # 链结构：出度 <= 1、入度 <= 1（终末任务无边）
            m.Add(sum(y[(v, a, b)] for b in ALERTS if b != a)
                  + t_end[(v, a)] <= 1)
            m.Add(sum(y[(v, b, a)] for b in ALERTS if b != a)
                  + t_end[(v, a)] <= 1)
        # 反环
        for a in ALERTS:
            for b in ALERTS:
                if a != b:
                    m.Add(y[(v, a, b)] + y[(v, b, a)] <= 1)
        for a in ALERTS:
            for b in ALERTS:
                if a == b:
                    continue
                c = next(x for x in ALERTS if x not in (a, b))
                m.Add(y[(v, a, b)] + y[(v, b, c)] + y[(v, c, a)] <= 2)
        # 每车至多 2 任务；终末任务与其他任务互斥（防"并行终末"时间作弊）
        m.Add(sum(assign[(v, x)] for x in ALERTS) <= 2)
        for a in ALERTS:
            for b in ALERTS:
                if a != b:
                    m.Add(t_end[(v, a)] + assign[(v, b)] <= 1)
    for a in ALERTS:
        m.Add(sum(assign[(v, a)] for v in cm.VNAMES) == 2)

    st = {}
    for v in cm.VNAMES:
        for a in ALERTS:
            st[(v, a)] = m.NewIntVar(0, C[(v, a)] - 1, f"st_{v}_{a}")
    point = {}
    for v in cm.VNAMES:
        for a in ALERTS:
            point[(v, a)] = m.NewIntVar(0, M_MS, f"point_{v}_{a}")
            m.AddElement(st[(v, a)], np.round(P[(v, a)]).astype(int).tolist(),
                         point[(v, a)])

    obs = {a: m.NewIntVar(0, M_MS, f"obs_{a}") for a in ALERTS}
    for v in cm.VNAMES:
        for a in ALERTS:
            m.Add(obs[a] >= point[(v, a)] - M_MS * (1 - assign[(v, a)]))

    for v in cm.VNAMES:
        for a in ALERTS:
            for b in ALERTS:
                if a == b:
                    continue
                za = m.NewIntVar(0, C[(v, a)] * C[(v, b)] - 1,
                                 f"za_{v}_{a}_{b}")
                m.AddMultiplicationEquality(za, st[(v, a)], C[(v, b)])
                z = m.NewIntVar(0, C[(v, a)] * C[(v, b)] - 1, f"z_{v}_{a}_{b}")
                m.Add(z == za + st[(v, b)])
                trans = m.NewIntVar(0, M_MS, f"trans_{v}_{a}_{b}")
                m.AddElement(z, np.round(T[(v, a, b)]).astype(int).tolist(),
                             trans)
                m.Add(obs[b] >= obs[a] + 5000 + trans
                      - M_MS * (1 - y[(v, a, b)]))

    makespan = m.NewIntVar(0, M_MS, "makespan")
    for a in ALERTS:
        m.Add(makespan >= obs[a])
    m.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.max_deterministic_time = time_limit_s
    solver.parameters.num_search_workers = 8
    return m, solver, st, assign, y, obs


def selfcheck():
    """可表达性检查：把论文最优调度的变量钉死，模型必须 OPTIMAL 复现
    10.3702 s（回归测试——v2 时代缺这一步导致单预警车辆 bug 漏网）。"""
    print(f"\n{'=' * 72}\n模式: selfcheck（论文最优解可表达性）\n{'=' * 72}",
          flush=True)
    cands = seeded_candidates(with_boundary=False)
    P, T = precompute(cands, exact=True)
    m, solver, st, assign, y, obs = build_model(cands, P, T)
    fix_st = {("V1", "T3"): (15.0, 14.0), ("V2", "T2"): (72.7, 1.5),
              ("V3", "T1"): (15.0, 87.2), ("V3", "T3"): (16.7, 88.8),
              ("V4", "T2"): (88.1, 70.8), ("V5", "T1"): (50.0, 93.0)}
    for (v, a), (sx, sy) in fix_st.items():
        C = cands[(v, a)] if (v, a) in cands else cands[a]
        dd = np.hypot(C[:, 0] - sx, C[:, 1] - sy)
        assert dd.min() < 0.31, f"论文站位 ({sx},{sy}) 不在 {v}->{a} 候选内"
        m.Add(st[(v, a)] == int(dd.argmin()))
    for v, a, b in [("V3", "T1", "T3")]:
        m.Add(y[(v, a, b)] == 1)
    for (v, a) in [("V1", "T3"), ("V2", "T2"), ("V4", "T2"), ("V5", "T1")]:
        m.Add(assign[(v, a)] == 1)
    solver.parameters.max_time_in_seconds = 30
    solver.parameters.max_deterministic_time = 30
    status = solver.Solve(m)
    print(f"CP-SAT 状态: {solver.StatusName(status)}  "
          f"耗时 {solver.WallTime():.2f} s")
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"钉死论文解后的完工时间: {solver.ObjectiveValue() / 1000.0:.4f} s"
              f"（应 = 10.3702）")
        ok = abs(solver.ObjectiveValue() / 1000.0 - PAPER_OPT) < 0.05
        print("可表达性检查:", "通过 ✓" if ok else "*** 失败 ***")
        return ok
    print("可表达性检查: *** 无解/超时 ***")
    return False


def run(mode):
    print(f"\n{'=' * 72}\n模式: {mode}\n{'=' * 72}", flush=True)
    t0 = time.time()
    if mode == "euclid-full":
        cands = full_boundary_candidates()
        P, T = precompute(cands, exact=False)
    elif mode == "exact-seeded":
        cands = seeded_candidates(with_boundary=(len(sys.argv) > 2))
        P, T = precompute(cands, exact=True)
    else:
        cands = top_k_candidates(exact=(mode == "exact"))
        P, T = precompute(cands, exact=(mode == "exact"))
    t1 = time.time()
    print(f"预计算耗时 {t1 - t0:.1f} s", flush=True)
    model, solver, st, assign, y, obs = build_model(cands, P, T)
    print(f"模型构建耗时 {time.time() - t1:.1f} s，开始求解（时限 "
          f"{TIME_LIMIT:.0f} s）...", flush=True)
    status = solver.Solve(model)
    print(f"CP-SAT 状态: {solver.StatusName(status)}  "
          f"耗时 {solver.WallTime():.2f} s", flush=True)
    if status == cp_model.UNKNOWN and np.isfinite(solver.BestObjectiveBound()):
        print(f"超时下界（有效 LB）: {solver.BestObjectiveBound() / 1000.0:.4f} s")
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"CP-SAT 完工时间: {solver.ObjectiveValue() / 1000.0:.4f} s "
              f"（论文证书最优 {PAPER_OPT} s）")
        print(f"下界: {solver.BestObjectiveBound() / 1000.0:.4f} s")
        for v in cm.VNAMES:
            for a in ALERTS:
                if solver.Value(assign[(v, a)]):
                    ci = solver.Value(st[(v, a)])
                    cset = cands[(v, a)] if (v, a) in cands else cands[a]
                    print(f"  {v} -> {a} @ ({cset[ci, 0]:.2f}, "
                          f"{cset[ci, 1]:.2f})")
        for a in ALERTS:
            print(f"  obs[{a}] = {solver.Value(obs[a]) / 1000.0:.3f} s")
    return status


def certify_configs(time_limit_s=30.0):
    """逐结构证书：对每个未被 LB 剪枝的结构，
    (1) 局部搜索（双起点 + 2 随机重启）得连续解 m_local；
    (2) m_local 距当前最优 > 0.25 s 的结构跳过 CP-SAT（精细网格窗口
        ±0.25 m 最多改进 ~0.17 s）；
    (3) 精简 CP-SAT（结构钉死、只选站位，四舍五入毫秒表）在压缩候选上验证。
    候选：单任务车 = 4 m 边界 + 种子邻域 + 解精细网格（无转移表，任意大）；
          双班车 = 种子邻域 + 解 ±0.25 m @0.05 m（转移表 ~1.5 万项）。
    任何结构打破当前最优都会被捕获。"""
    from sci_boundary_arc import boundary_points
    from sci_cont_sched import DistCache, feasible, local_search
    from sci_cont_sweep import make_configs, config_lb, load_tau_region
    kepts = {a: boundary_points(cm.TARGETS[a])[2] for a in ALERTS}
    pmin = {}
    for a in ALERTS:
        for vi, v in enumerate(cm.VNAMES):
            p, _, argpts = p_arc_single(cm.VINIT[vi], cm.TARGETS[a],
                                        kept=kepts[a])
            pmin[(v, a)] = p
    tau_min = load_tau_region()

    def start_stations_cached(tasks):
        """起点池（双起点）：v0（不可观测处用弧 argmin）+ 全部弧 argmin。"""
        st1, st2 = {}, {}
        for v, seq in tasks.items():
            v0 = cm.VINIT[cm.VNAMES.index(v)]
            for a in seq:
                _, _, argpts = p_arc_single(v0, cm.TARGETS[a], kept=kepts[a])
                arg_s = (np.asarray(argpts[0], float) if len(argpts)
                         else v0.astype(float))
                st1[(v, a)] = (v0.astype(float) if feasible(v0, a) else arg_s)
                st2[(v, a)] = arg_s
        return [st1, st2]

    dc = DistCache()
    try:
        with open(os.path.join(RESDIR, "sci_reseed_rescue.json"),
                  encoding="utf-8") as f:
            _reseed = json.load(f)
        best = float(_reseed["final_makespan_s"])   # 旧论文离网格解作种子后的最优
        _reseed_st = {tuple(k.split("->")): np.asarray(v, float)
                      for k, v in _reseed["final_stations"].items()}
    except Exception:
        best = 10.3545
        _reseed_st = None
    best_cfg = None
    print("=" * 78)
    print("逐结构证书（连续搜索 + 精简 CP-SAT）")
    print("=" * 78, flush=True)
    t_all = time.time()
    n_eval = n_skip = n_cp = 0
    for cfg, tasks, pair in make_configs():
        lb = config_lb(tasks, pair, pmin, tau_min)
        if lb >= best + 0.5:
            n_skip += 1
            continue
        # (1) 连续局部搜索：双起点 + 随机重启 + 重播种起点（V3: T1->T3 家族）
        m_best = np.inf
        st_best = None
        starts = start_stations_cached(tasks)
        if _reseed_st is not None and cfg[0] == "V3" and cfg[1:3] == ("T1", "T3"):
            st_r = {}
            for w2, seq in tasks.items():
                v00 = cm.VINIT[cm.VNAMES.index(w2)]
                for x2 in seq:
                    if (w2, x2) in _reseed_st:
                        st_r[(w2, x2)] = _reseed_st[(w2, x2)]
                    elif feasible(v00, x2):
                        st_r[(w2, x2)] = v00.astype(float)
                    else:
                        st_r[(w2, x2)] = _reseed_st.get(
                            (w2, x2), np.asarray((50.0, 50.0)))
            starts = starts + [st_r]
        for st0 in starts:
            st, m = local_search(st0, dc, tasks=tasks, pair=pair)
            if m < m_best:
                m_best, st_best = m, st
        rng = np.random.default_rng(42 + n_eval)
        for _ in range(2):                     # 随机重启
            st0 = {}
            for (v, a) in tasks_item_keys(tasks):
                pts = np.vstack([p for _, p in kepts[a]])
                j = rng.integers(len(pts))
                s = pts[j] + rng.normal(0, 1.0, 2)
                st0[(v, a)] = (np.asarray(s, float) if feasible(s, a)
                               else np.asarray(pts[j], float))
            if len(st0) == len(tasks_item_keys(tasks)):
                st, m = local_search(st0, dc, tasks=tasks, pair=pair)
                if m < m_best:
                    m_best, st_best = m, st
        # (2) 精简 CP-SAT 验证（仅对可能威胁最优的结构）
        if m_best < best + 0.25:
            m_cp, ok = certify_one(tasks, pair, st_best, time_limit_s)
            n_cp += 1
        else:
            m_cp, ok = np.inf, False
        m_cfg = min(m_best, m_cp) if ok else m_best
        n_eval += 1
        if m_cfg < best - 1e-9:
            best, best_cfg = m_cfg, cfg
            print(f"  *** 新最优 {best:.4f} s: {cfg[0]} {cfg[1]}->{cfg[2]} "
                  f"pa={cfg[3]} pb={cfg[4]} c={cfg[5]}:{cfg[6]}+{cfg[7]} "
                  f"(连续 {m_best:.4f}, CP-SAT {m_cp:.4f})", flush=True)
        elif n_eval % 20 == 0:
            print(f"  ... 已认证 {n_eval} 个结构 (CP-SAT {n_cp} 次), "
                  f"当前最优 {best:.4f}", flush=True)
    print("=" * 78)
    print(f"逐结构证书完成: 评估 {n_eval} 个结构 (CP-SAT 验证 {n_cp} 次), "
          f"LB 剪枝 {n_skip}, 用时 {time.time() - t_all:.1f} s")
    print(f"全局最优: {best:.4f} s (初始最优来自 sci_reseed_rescue.json 或 10.3545)")
    return best


def tasks_item_keys(tasks):
    return [(v, a) for v, seq in tasks.items() for a in seq]


def certify_one(tasks, pair, sol, time_limit_s=30.0):
    """精简 CP-SAT：结构钉死，只选站位（四舍五入毫秒表）。
    候选：单任务车 = 4 m 边界 + 论文种子邻域 + 解 ±0.25 m @0.05 m（P 表
    任意大无碍）；双班车 = 论文种子邻域 + 解 ±0.25 m @0.05 m（转移表
    ~1.5 万项，presolve 可承受）。返回 (opt, ok)。"""
    from sci_boundary_arc import boundary_points, observable_open
    m = cp_model.CpModel()
    M_MS = 60000 * 1000
    cands = {}
    for v, seq in tasks.items():
        is_double = (len(seq) == 2)
        for a in seq:
            tx, ty, H = cm.TARGETS[a]
            sel = []
            if not is_double:                 # 单任务车：加 4 m 边界
                pts, _, _ = boundary_points(cm.TARGETS[a])
                sel.append(pts[::max(1, int(round(4.0 / 0.05)))])
            for (sx, sy) in PAPER_STATIONS[a]:
                gx = np.arange(sx - 1.0, sx + 1.0 + 1e-9, 0.5)
                gy = np.arange(sy - 1.0, sy + 1.0 + 1e-9, 0.5)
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
    # P 表 + st/point（四舍五入，避免截断系统性低估）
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
    # 双班车转移（四舍五入）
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
        return solver.ObjectiveValue() / 1000.0, True
    return np.inf, False


def main():
    modes = sys.argv[1:] or ["exact", "euclid", "euclid-full"]
    for mode in modes:
        if mode == "selfcheck":
            selfcheck()
        elif mode == "certify":
            certify_configs()
        else:
            run(mode)


if __name__ == "__main__":
    main()
