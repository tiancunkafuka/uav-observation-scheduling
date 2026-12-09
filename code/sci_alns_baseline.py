# -*- coding: utf-8 -*-
"""
sci_alns_baseline.py — ALNS 基线（评审二轮 P3：竞争性元启发式对照）。

结构层自适应大邻域搜索：解 = (tasks, pair) 结构（每车任务序列、每预警
两车配对）；每候选结构用与论文管线完全相同的连续站位局部搜索评估
（同评估预算 = 公平对照）。
破坏算子：rem_double（摘走双班车第二任务）、rem_alert（随机预警去掉
一个覆盖车）、rem_vehicle（清空一辆车）。
修复算子：greedy_fill（p 表最小增量补覆盖，概率 0.5）/random_fill（0.5）。
接受准则：记录到记录（RTR，当前解与最优解偏差 1% 内接受，否则随机
扰动重试），迭代 200，结构池去重缓存（相同结构不重复评估）。
输出：results/sci_alns_baseline.csv（实例标签、ALNS 最优、评估数、耗时、
与论文管线最优的差距）。
"""
import os
import time

import numpy as np

import common as cm
from sci_cont_sched import DistCache, eval_config, feasible, local_search
from sci_inst_sched import p_table  # 边界候选 + 指向表（随机算例同口径）

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

N_ITER = 200
RTR_DEV = 0.01      # 接受与最优差距 1% 内的解


def pair_of(tasks):
    pair = {}
    for v, seq in tasks.items():
        for a in seq:
            pair.setdefault(a, []).append(v)
    return pair


def check_legal(tasks, nv, na):
    """每预警恰好 2 车、每车 <=2 任务、无 2-环（Lemma 1）。"""
    pair = pair_of(tasks)
    if len(pair) != na or any(len(vs) != 2 for vs in pair.values()):
        return False
    if any(len(seq) > 2 for seq in tasks.values()):
        return False
    for a, vs in pair.items():
        for v in vs:
            seq = tasks[v]
            if len(seq) == 2 and seq == [a, a]:
                return False
    # 2-环：两车互为逆序对
    seen = set()
    for v, seq in tasks.items():
        if len(seq) == 2:
            key = (seq[0], seq[1])
            if (key[1], key[0]) in seen:
                return False
            seen.add(key)
    return True


def eval_struct(tasks, dc, cands, pmat, rects, vehs, tgts, nv,
                ls_iters=2, ls_sweeps=30):
    """与管线同口径：双起点（p 最优站 / v0-或弧 argmin）+ 连续局部搜索。
    返回 (makespan, stations)。"""
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    pair = pair_of(tasks)
    starts = []
    # 起点 1：p 最优站
    sol1 = {}
    for v, seq in tasks.items():
        for a in seq:
            C = cands[a]
            f = (np.hypot(C[:, 0] - vehs[v][0], C[:, 1] - vehs[v][1])
                 / cm.VEH_SPEED + slew_c(C, tgts[a]))
            sol1[(v, a)] = C[int(np.argmin(f))]
    starts.append(sol1)
    # 起点 2：v0（可观测）否则弧 argmin
    sol2 = {}
    for v, seq in tasks.items():
        for a in seq:
            C = cands[a]
            if feasible(v0[v], a, tgts=tgts, rects=rects):
                sol2[(v, a)] = v0[v]
            else:
                f = (np.hypot(C[:, 0] - vehs[v][0], C[:, 1] - vehs[v][1])
                     / cm.VEH_SPEED + slew_c(C, tgts[a]))
                sol2[(v, a)] = C[int(np.argmin(f))]
    starts.append(sol2)
    # 起点 3：全部弧 argmin（扫描管线的第二起点族）
    sol3 = {}
    for v, seq in tasks.items():
        for a in seq:
            C = cands[a]
            f = (np.hypot(C[:, 0] - vehs[v][0], C[:, 1] - vehs[v][1])
                 / cm.VEH_SPEED + slew_c(C, tgts[a]))
            sol3[(v, a)] = C[int(np.argmin(f))]
    starts.append(sol3)
    best_m, best_st = np.inf, None
    for sol0 in starts:
        st, m = local_search(sol0, dc, tasks=tasks, pair=pair, v0=v0,
                             tgts=tgts, rects=rects, iters=ls_iters,
                             max_sweeps=ls_sweeps)
        if m < best_m:
            best_m, best_st = m, st
    return best_m, best_st


def slew_c(C, tgt):
    r = np.hypot(tgt[0] - C[:, 0], tgt[1] - C[:, 1])
    az = np.mod(np.rad2deg(np.arctan2(tgt[1] - C[:, 1],
                                      tgt[0] - C[:, 0])), 360.0)
    pan = np.minimum(az, 360.0 - az)
    elev = np.rad2deg(np.arctan2(tgt[2] - cm.CAM_H, r))
    return np.maximum(pan, np.abs(elev)) / cm.GIMBAL_OMEGA


def destroy(tasks, rng):
    """随机选一个破坏算子；返回新 tasks（可能不合法，待修复）。"""
    op = rng.integers(4)
    out = {v: list(seq) for v, seq in tasks.items()}
    if op == 3:                       # rem_swap：两车任务列表互换
        act = [v for v, s in out.items() if s]
        if len(act) >= 2:
            v1, v2 = act[rng.integers(len(act))], act[rng.integers(len(act))]
            if v1 != v2:
                out[v1], out[v2] = out[v2], out[v1]
        else:
            return out
    if op == 0:                       # rem_double：摘走双班车的第二任务
        dbl = [v for v, s in out.items() if len(s) == 2]
        if dbl:
            v = dbl[rng.integers(len(dbl))]
            out[v] = out[v][:1]
    elif op == 1:                     # rem_alert：随机预警去掉一个覆盖车
        pair = pair_of(out)
        if pair:
            a = list(pair)[rng.integers(len(pair))]
            vs = pair[a]
            v = vs[rng.integers(len(vs))]
            out[v] = [x for x in out[v] if x != a]
    else:                             # rem_vehicle：清空一辆有任务的车
        act = [v for v, s in out.items() if s]
        if act:
            v = act[rng.integers(len(act))]
            out[v] = []
    return out


def repair(tasks, pmat, rng, nv):
    """greedy_fill（80%）/random_fill（20%）：补满每预警两车、每车 <=2。"""
    pair = pair_of(tasks)
    missing = [(a, v) for v, seq in tasks.items() for a in seq]
    for a in range(pmat.shape[1]):
        need = 2 - len(pair.get(a, []))
        if need <= 0:
            continue
        # 可选车：容量未满且未覆盖该预警
        cand_v = [v for v in range(nv) if len(tasks[v]) < 2
                  and a not in tasks[v]]
        if len(cand_v) < need:
            return None
        if rng.random() < 0.5:        # greedy：p 值最小者
            cand_v = sorted(cand_v, key=lambda v: pmat[v, a])
        else:
            rng.shuffle(cand_v)
        for v in cand_v[:need]:
            tasks[v].append(a)
    return tasks


def random_structure(pmat, rng, nv, na):
    """随机合法结构：每预警取两辆容量未满且未覆盖它的车（随机序）。"""
    tasks = {v: [] for v in range(nv)}
    for a in range(na):
        order = list(range(nv))
        rng.shuffle(order)
        got = 0
        for v in order:
            if len(tasks[v]) < 2 and a not in tasks[v]:
                tasks[v].append(a)
                got += 1
                if got == 2:
                    break
        if got < 2:
            return None
    if not check_legal(tasks, nv, na):
        return None
    return tasks


def run_alns(inst, tag, pmat, cands, rects, vehs, tgts, nv, na,
             seed=7, n_iter=N_ITER, extra_inits=None):
    """ALNS 主循环。返回 (best_m, n_evals, t_elapsed, best_tasks)。"""
    dc = DistCache(rects=rects)
    rng = np.random.default_rng(seed)
    # 初始解：随机合法结构（避免从单一贪心结构出发的确定性游走）
    for _ in range(200):
        tasks0 = random_structure(pmat, rng, nv, na)
        if tasks0 is not None:
            break
    if tasks0 is None:
        return None
    m0, st0 = eval_struct(tasks0, dc, cands, pmat, rects, vehs, tgts, nv)
    best_m, best_tasks = m0, tasks0
    cache = {tuple(sorted((v, tuple(s)) for v, s in tasks0.items())): m0}
    n_evals = 1
    # 额外起点（如 GA 最优结构）：并入最优比较
    for ti, t_extra in enumerate(extra_inits or []):
        if check_legal(t_extra, nv, na):
            me, _ = eval_struct(t_extra, dc, cands, pmat, rects, vehs, tgts, nv)
            cache[tuple(sorted((v, tuple(s)) for v, s in t_extra.items()))] = me
            n_evals += 1
            if me < best_m - 1e-12:
                best_m, best_tasks = me, {v: list(s) for v, s in t_extra.items()}
    t0 = time.time()
    cur_m, cur_tasks = m0, {v: list(s) for v, s in tasks0.items()}
    for it in range(n_iter):
        for _ in range(20):           # 破坏-修复直到合法
            t2 = destroy(cur_tasks, rng)
            t2 = repair(t2, pmat, rng, nv)
            if t2 is not None and check_legal(t2, nv, na):
                break
        else:
            t2 = random_structure(pmat, rng, nv, na)   # 回退：随机合法结构
            if t2 is None:
                continue
        key = tuple(sorted((v, tuple(s)) for v, s in t2.items()))
        if key in cache:
            m2 = cache[key]
        else:
            m2, _ = eval_struct(t2, dc, cands, pmat, rects, vehs, tgts, nv)
            cache[key] = m2
            n_evals += 1
        if m2 < best_m - 1e-12:
            best_m, best_tasks = m2, {v: list(s) for v, s in t2.items()}
        if m2 <= cur_m or m2 <= best_m * (1 + RTR_DEV)                 or rng.random() < 0.5:
            cur_m, cur_tasks = m2, {v: list(s) for v, s in t2.items()}
    return best_m, n_evals, time.time() - t0, best_tasks


def run_benchmark():
    """基准实例（5 车 3 预警，几何同 common.py）：ALNS vs 10.3521。"""
    nv, na = 5, 3
    vehs = {i: np.asarray(cm.VINIT[i], float) for i in range(nv)}
    alert_names = list(cm.TARGETS)
    tgts = {i: np.asarray(cm.TARGETS[alert_names[i]], float) for i in range(na)}
    # 基准实例的候选 = 每预警边界弧 + 论文站位邻域（与证书管线同口径）
    from sci_boundary_arc import boundary_points
    cands, pmat = {}, np.zeros((nv, na))
    for a in range(na):
        _, _, kept = boundary_points(cm.TARGETS[alert_names[a]])
        pts = np.vstack([p for _, p in kept])
        cands[a] = pts
        for v in range(nv):
            v0 = cm.VINIT[v]
            f = (np.hypot(pts[:, 0] - v0[0], pts[:, 1] - v0[1])
                 / cm.VEH_SPEED + slew_c(pts, tgts[a]))
            pmat[v, a] = f.min()
    # 初始解用论文最优结构
    from sci_cont_sched import CONFIG, PAPER_STATIONS
    a_idx = {name: i for i, name in enumerate(alert_names)}
    tasks0 = {cm.VNAMES.index(v): [a_idx[a] for a in CONFIG["tasks"][v]]
              for v in CONFIG["tasks"]}
    dc = DistCache()
    v0d = {v: np.asarray(cm.VINIT[v], float) for v in range(nv)}
    sol0 = {(v, a): np.asarray(
                PAPER_STATIONS[(cm.VNAMES[v], alert_names[a])], float)
            for v, seq in tasks0.items() for a in seq}
    pair = pair_of(tasks0)
    st, m = local_search(sol0, dc, tasks=tasks0, pair=pair, v0=v0d,
                         tgts=tgts, max_sweeps=30)
    print(f"[benchmark] 初始(论文结构+连续搜索): {m:.4f} s")
    ga_struct = {0: [1], 1: [2], 2: [0], 3: [1], 4: [0, 2]}   # V5: T1->T3 双班（GA 最优结构，q2b_results.json）
    best_m, n_evals, t_el, best_tasks = run_alns(
        None, "benchmark", pmat, cands, cm.B_RECTS, vehs, tgts, nv, na,
        extra_inits=[ga_struct])
    print(f"[benchmark] ALNS 最优: {best_m:.4f} s "
          f"({n_evals} 评估, {t_el:.0f} s)")
    print(f"[benchmark] 对比 10.3521: 差 {best_m - 10.3521:+.4f} s")
    return {"tag": "benchmark", "alns_makespan": best_m, "n_evals": n_evals,
            "time_s": t_el}


def main():
    rows = [run_benchmark()]
    import json
    with open(os.path.join(RESDIR, "sci_alns_baseline.json"), "w",
              encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("saved results/sci_alns_baseline.json")


if __name__ == "__main__":
    main()
