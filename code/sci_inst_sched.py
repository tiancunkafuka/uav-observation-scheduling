# -*- coding: utf-8 -*-
"""
sci_inst_sched.py — 随机算例全调度实验（结构池 + 逐结构证书 + 连续细化）。

背景：联合 CP-SAT 模型（y-编码与槽位编码都试过）在转移块数 >~30 后
presolve 病态（两两组件单独都秒解、组合即找不到可行解），见实验日志。
因此随机算例的求解器基线改用论文方法论本身：
  (1) 结构池：贪心配对（每预警选 p(v,a) 最小的 2 车，容量 2 首适应）
      + k 个扰动变体；每车 2 任务的序列按 p 升序；
  (2) 逐结构证书：精简 CP-SAT（结构钉死、只选站位，转移块 = 双班车数），
      候选 = 每预警共享 top-K 边界站 + 贪心解 ±0.25 m @0.05 m 精细网格；
  (3) 连续站位局部搜索细化（rects/targets 参数化）；
  (4) LB1（每预警第 2 小 p）作下界 → 间隙表。

p(v,a) 表由边界弧方法精确计算（与竞赛口径一致）。
"""
import os
import time

import numpy as np

import common as cm
from ortools.sat.python import cp_model
from sci_boundary_arc import boundary_points, slew_at
from sci_cpsat_compare import exact_dist_matrix
from sci_cont_sched import DistCache, local_search
import sci_instances as si

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

K = 50
TIME_LIMIT = 120.0
M_MS = 60000 * 1000


def structure_deadlock(tasks):
    """静态死锁检测（时序无关，2026-11-27 加入）：每车指向当前任务；
    某预警的两个伙伴都指向它 → 联合开始并推进；无可推进且仍有未完成
    预警 → 死锁。eval_config 的不动点语义对环结构给有限值，而
    common.simulate 判 Deadlock——环结构必须从池子剔除。"""
    seq = {v: list(s) for v, s in tasks.items()}
    idx = {v: 0 for v in seq}
    while True:
        progressed = False
        by_alert = {}
        for v, s in seq.items():
            if idx[v] < len(s):
                by_alert.setdefault(s[idx[v]], []).append(v)
        for a, vs in by_alert.items():
            if len(vs) >= 2:
                for v in vs[:2]:
                    idx[v] += 1
                progressed = True
        if not progressed:
            return any(idx[v] < len(seq[v]) for v in seq)
        if all(idx[v] >= len(seq[v]) for v in seq):
            return False


# ----------------------------------------------------------------------
# 结构池（贪心 + 扰动）
# ----------------------------------------------------------------------
def p_table(inst, k=K):
    """每 (v,a) 的候选站与精确指向时间表。返回 (cands, pmat, rects, vehs,
    tgts)。cands[a] = (N,2) 共享候选（top-k 边界 + v0s）。"""
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    cands = []
    for a, tgt in enumerate(tgts):
        pts, _, _ = boundary_points(tgt, rects=rects)
        d_e = np.hypot(pts[:, 0, None] - vehs[None, :, 0],
                       pts[:, 1, None] - vehs[None, :, 1]).min(axis=1)
        sl = slew_at(pts, tgt)
        order = np.argsort(d_e / cm.VEH_SPEED + sl)[:k]
        sel = [pts[order]]
        for v0 in vehs:
            m, _, _ = cm.observable(np.array([v0[0]]), np.array([v0[1]]),
                                    tgt[0], tgt[1], tgt[2], rects=rects)
            if bool(m[0]):
                sel.append(v0.reshape(1, 2))
        cands.append(np.vstack(sel))
    na, nv = len(tgts), len(vehs)
    pmat = np.empty((nv, na))
    for a in range(na):
        dmat = exact_dist_matrix(vehs, cands[a], rects=rects)[0]
        pmat[:, a] = (dmat / cm.VEH_SPEED
                      + slew_at(cands[a], tgts[a])[None, :]).min(axis=1)
    return cands, pmat, rects, vehs, tgts


def greedy_structures(pmat, rng, n_var=4, link=None):
    """贪心结构 + n_var 个扰动变体 + 预警顺序打乱重启（2026-11-25 补：
    朴素基线的打乱重启能找到池子漏掉的更好分配，S/M/L 各改进 0.14-0.28 s，
    Lc 30.17→20.0）+ 全单任务结构（nv >= 2na 时它即最优）。
    tasks: {v: [a,...]}；每预警 2 车。
    link[a][b] = 预警对的最小链路成本估计（5s+复位+转移+指向），
    两任务车的顺序按链路成本选取（转移感知）。"""
    nv, na = pmat.shape
    outs = []

    def build(noise, allow_double=True, order=None):
        cap = np.full(nv, 2 if allow_double else 1)
        assign = {a: [] for a in range(na)}
        if order is None:
            order = list(range(na))
        pairs = [(pmat[v, a] + (0.0 if noise == 0 else
                                rng.normal(0, 0.5)), v, a)
                 for a in order for v in range(nv)]
        pairs.sort()
        for _, v, a in pairs:
            if len(assign[a]) < 2 and cap[v] > 0:
                assign[a].append(v)
                cap[v] -= 1
        tasks = {}
        for v in range(nv):
            seq = [a for a in range(na) if v in assign[a]]
            if len(seq) == 2 and link is not None:
                a, b = seq
                c_ab = pmat[v, a] + link[a, b]
                c_ba = pmat[v, b] + link[b, a]
                seq = [a, b] if c_ab <= c_ba else [b, a]
            elif seq:
                seq.sort(key=lambda a: pmat[v, a])
            if seq:
                tasks[v] = seq
        if all(len(assign[a]) == 2 for a in range(na)):
            outs.append(tasks)

    # 全单任务结构（每车至多 1 任务）：nv >= 2na 时是可行且最优的平凡解
    if nv >= 2 * na:
        build(0, allow_double=False)
        for _ in range(6):
            order = rng.permutation(na)
            build(0.1, allow_double=False, order=order)
    for it in range(n_var + 1):
        build(it)
        if it:
            order = rng.permutation(na)
            build(it, order=order)
    # 去重
    uniq = []
    seen = set()
    for t in outs:
        key = tuple(sorted((v, tuple(seq)) for v, seq in t.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


def link_costs(cands, pmat, rects, tgts):
    """link[a][b] = min over v of (5 + τ_min(v,a) + d(a,b)/3 + τ_min(v,b))
    的松弛估计（用 p 最优站位与共享候选集）。"""
    na = len(cands)
    link = np.zeros((na, na))
    for a in range(na):
        for b in range(na):
            if a == b:
                continue
            Ca, Cb = cands[a], cands[b]
            dAB = exact_dist_matrix(Ca, Cb, rects=rects)[0]
            tab = (slew_at(Ca, tgts[a])[:, None] + dAB / cm.VEH_SPEED
                   + slew_at(Cb, tgts[b])[None, :])
            link[a, b] = 5.0 + float(tab.min())
    return link


# ----------------------------------------------------------------------
# 逐结构证书（精简 CP-SAT，实例参数化）
# ----------------------------------------------------------------------
def certify_structure(inst, tasks, sol, time_limit=TIME_LIMIT):
    """结构钉死、只选站位。候选 = 共享 top-K + 解 ±0.25 m @0.05 m。
    转移块 = 双班车数。返回 (makespan, ok)。"""
    from sci_boundary_arc import observable_open
    rects = np.array(inst["buildings"], dtype=float)
    vehs = np.array(inst["vehicles"], dtype=float)
    tgts = [tuple(t) for t in inst["targets"]]
    cands, pmat, _, _, _ = p_table(inst, k=30)
    m = cp_model.CpModel()
    # 每 (v,a) 候选：共享集 + 精细网格（0.1 m，控制转移表 <= ~1 万项）
    cand = {}
    for v, seq in tasks.items():
        for a in seq:
            sel = [cands[a]]
            if (v, a) in sol:
                sx, sy = sol[(v, a)]
                gx = np.arange(sx - 0.25, sx + 0.25 + 1e-9, 0.1)
                gy = np.arange(sy - 0.25, sy + 0.25 + 1e-9, 0.1)
                X, Y = np.meshgrid(gx, gy)
                om, _, _ = observable_open(X.ravel(), Y.ravel(),
                                           tgts[a][0], tgts[a][1], tgts[a][2],
                                           rects=rects)
                sel.append(np.stack([X.ravel()[om], Y.ravel()[om]], 1))
                sel.append(np.asarray([sx, sy], float).reshape(1, 2))  # 解点本身
            cand[(v, a)] = np.vstack(sel)
    st, point = {}, {}
    for v, seq in tasks.items():
        for a in seq:
            C = cand[(v, a)]
            d = exact_dist_matrix(vehs[v].reshape(1, 2), C, rects=rects)[0][0]
            P = np.round((d / cm.VEH_SPEED + slew_at(C, tgts[a])) * 1000.0)
            st[(v, a)] = m.NewIntVar(0, len(C) - 1, f"st_{v}_{a}")
            point[(v, a)] = m.NewIntVar(0, M_MS, f"pt_{v}_{a}")
            m.AddElement(st[(v, a)], P.astype(int).tolist(), point[(v, a)])
    obs = {a: m.NewIntVar(0, M_MS, f"obs_{a}") for a in tgts_range(tasks)}
    for v, seq in tasks.items():
        for a in seq:
            m.Add(obs[a] >= point[(v, a)])
    for v, seq in tasks.items():
        for k in range(len(seq) - 1):
            a, b = seq[k], seq[k + 1]
            Ca, Cb = cand[(v, a)], cand[(v, b)]
            dAB = exact_dist_matrix(Ca, Cb, rects=rects)[0]
            tab = (slew_at(Ca, tgts[a])[:, None] + dAB / cm.VEH_SPEED
                   + slew_at(Cb, tgts[b])[None, :])
            za = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"za_{v}_{k}")
            m.AddMultiplicationEquality(za, st[(v, a)], len(Cb))
            z = m.NewIntVar(0, len(Ca) * len(Cb) - 1, f"z_{v}_{k}")
            m.Add(z == za + st[(v, b)])
            tr = m.NewIntVar(0, M_MS, f"tr_{v}_{k}")
            m.AddElement(z, np.round(tab * 1000.0).astype(int).ravel().tolist(),
                         tr)
            m.Add(obs[b] >= obs[a] + 5000 + tr)
    mk = m.NewIntVar(0, M_MS, "mk")
    for a in obs:
        m.Add(mk >= obs[a])
    m.Minimize(mk)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.max_deterministic_time = time_limit
    solver.parameters.num_search_workers = 8
    status = solver.Solve(m)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return solver.ObjectiveValue() / 1000.0, status == cp_model.OPTIMAL
    return np.inf, False


def tgts_range(tasks):
    return sorted({a for seq in tasks.values() for a in seq})


def run_instance(inst, tag, n_var=4, ls_iters=2, ls_sweeps=30,
                cert=True):
    """cert=False: 轻量臂（多种子稳定性实验用），跳过逐结构 CP-SAT。"""
    cands, pmat, rects, vehs, tgts = p_table(inst)
    nv, na = pmat.shape
    lb1 = float(max(np.sort(pmat[:, a])[1] for a in range(na)))
    link = link_costs(cands, pmat, rects, tgts)
    rng = np.random.default_rng(20261125 + si.TAG_SEED.get(tag, 0))
    structs = greedy_structures(pmat, rng, n_var=n_var, link=link)
    print(f"[{tag}] {nv} 车 × {na} 预警 | LB1 = {lb1:.4f} s | "
          f"结构池 {len(structs)} 个", flush=True)
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    best = np.inf
    best_info = None
    t0 = time.time()
    for si_, tasks in enumerate(structs):
        if structure_deadlock(tasks):
            print(f"    [结构{si_}] 静态死锁，剔除", flush=True)
            continue
        # 连续起点：每 (v,a) 取 p 最优站
        sol0 = {}
        for v, seq in tasks.items():
            for a in seq:
                C = cands[a]
                dmat = exact_dist_matrix(vehs[v].reshape(1, 2), C,
                                         rects=rects)[0][0]
                f = dmat / cm.VEH_SPEED + slew_at(C, tgts[a])
                sol0[(v, a)] = C[int(np.argmin(f))]
        tasks_t = {v: seq for v, seq in tasks.items()}
        pair = {}
        for v, seq in tasks.items():
            for a in seq:
                pair.setdefault(a, []).append(v)
        st1, m1 = local_search(sol0, dc, tasks=tasks_t, pair=pair,
                               v0=v0, tgts=tgts, rects=rects,
                               iters=ls_iters, max_sweeps=ls_sweeps)
        if cert:
            m_cp, cp_opt = certify_structure(inst, tasks_t, st1)
            m = min(m1, m_cp) if cp_opt else m1
        else:
            m, cp_opt = m1, False
        if m < best:
            best = m
            best_info = (si_, m1, m_cp if cp_opt else np.inf, cp_opt)
    print(f"  最优 {best:.4f} s（连续 {best_info[1]:.4f}, CP-SAT "
          f"{'OPT ' + str(best_info[2]) if best_info[3] else '未证'}）| "
          f"间隙 {best - lb1:.4f} s | 用时 {time.time() - t0:.1f} s",
          flush=True)
    return best, lb1


def lb2_guided_structure(pmat, chains):
    """LB2 链覆盖解 → 结构：链 (a,b) 分配给 p 和最小的空闲车，
    单任务分配给 p 最小的空闲车（与 LB2 解的可行性一致）。"""
    nv, na = pmat.shape
    cnt = {a: 2 for a in range(na)}
    for a, b in chains:
        cnt[a] -= 1
        cnt[b] -= 1
    tasks = {}
    used = set()
    items = sorted(chains, key=lambda ab: pmat[:, ab[0]].min()
                   + pmat[:, ab[1]].min())
    for a, b in items:
        cands = [(pmat[v, a] + pmat[v, b], v)
                 for v in range(nv) if v not in used]
        if not cands:
            continue
        _, v = min(cands)
        used.add(v)
        tasks[v] = [a, b] if pmat[v, a] <= pmat[v, b] else [b, a]
    singles = [a for a in range(na) for _ in range(cnt[a])]
    for a in singles:
        cands = [(pmat[v, a], v) for v in range(nv) if v not in used]
        if not cands:
            break
        _, v = min(cands)
        used.add(v)
        tasks[v] = [a]
    return tasks


def run_scarce_with_lb2(tag, nv, na, nb, n_var=4, it_=1, sw_=15):
    """短缺区制：结构池 + LB2 引导结构。"""
    import sci_lb2 as lb2m
    inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
    si.save_instance(inst, os.path.join(si.INSTDIR,
                                        f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
    print(f"\n[{tag}] seed={inst['seed']}")
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    lb2, link, chains = lb2m.lb2_solve(inst, stats, pmin, nv, na)
    lb1 = float(max(s["q"] for s in stats))
    print(f"[{tag}] LB1 = {lb1:.4f} | LB2 = {lb2:.4f} | "
          f"链覆盖 {sorted(chains)}", flush=True)
    cands, pmat, rects, vehs, tgts = p_table(inst)
    rng = np.random.default_rng(20261125 + si.TAG_SEED.get(tag, 0))
    linkc = link_costs(cands, pmat, rects, tgts)
    structs = greedy_structures(pmat, rng, n_var=n_var, link=linkc)
    guided = lb2_guided_structure(pmat, chains)
    structs = [guided] + structs
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    best = np.inf
    best_info = None
    t0 = time.time()
    for si_, tasks in enumerate(structs):
        sol0 = {}
        for v, seq in tasks.items():
            for a in seq:
                C = cands[a]
                dmat = exact_dist_matrix(vehs[v].reshape(1, 2), C,
                                         rects=rects)[0][0]
                f = dmat / cm.VEH_SPEED + slew_at(C, tgts[a])
                sol0[(v, a)] = C[int(np.argmin(f))]
        pair = {}
        for v, seq in tasks.items():
            for a in seq:
                pair.setdefault(a, []).append(v)
        st1, m1 = local_search(sol0, dc, tasks=tasks, pair=pair,
                               v0=v0, tgts=tgts, rects=rects,
                               iters=it_, max_sweeps=sw_)
        m_cp, cp_opt = certify_structure(inst, tasks, st1)
        m = min(m1, m_cp) if cp_opt else m1
        if m < best:
            best = m
            best_info = (si_, m1, m_cp if cp_opt else np.inf, cp_opt)
    print(f"  最优 {best:.4f} s（连续 {best_info[1]:.4f}, CP-SAT "
          f"{'OPT ' + str(best_info[2]) if best_info[3] else '未证'}）| "
          f"LB1 {lb1:.4f} | LB2 {lb2:.4f} | 间隙 {best - lb2:.4f} s | "
          f"用时 {time.time() - t0:.1f} s", flush=True)
    return best, lb1, lb2


def main():
    print("=" * 72)
    print("随机算例全调度：结构池 + 逐结构证书 + 连续细化")
    print("=" * 72)
    for tag, nv, na, nb, nv_, it_, sw_ in [
            ("S", 10, 5, 5, 8, 2, 30),
            ("M", 25, 10, 6, 6, 1, 15),
            ("L", 50, 20, 8, 4, 1, 10)]:
        inst = si.gen_instance(20261124 + si.TAG_SEED[tag], nv, na, nb)
        si.save_instance(inst, os.path.join(si.INSTDIR,
                                            f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
        print(f"\n[{tag}] seed={inst['seed']}")
        run_instance(inst, tag, n_var=nv_, ls_iters=it_, ls_sweeps=sw_)
    # 短缺区制：加 LB2 引导结构
    for tag, nv, na, nb in [("Sc", 8, 5, 5), ("Mc", 15, 10, 6),
                            ("Lc", 30, 20, 8)]:
        run_scarce_with_lb2(tag, nv, na, nb)


if __name__ == "__main__":
    main()
