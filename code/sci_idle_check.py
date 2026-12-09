# -*- coding: utf-8 -*-
"""
sci_idle_check.py — 空闲车结构的完整枚举与评估(修复 sci_excl_chains 的
case A 跳过 bug):对每个空闲结构(4 活跃车,容量 2)计算
  (a) config_lb(论文 §3 的链下界口径);
  (b) arc-argmin 站位的实际评估值(eval_config);
取最小值,判断 360 家族完备性论证("空闲结构不可能优于 10.3521")是否成立。
"""
import itertools
import time

import numpy as np

import common as cm
import sci_instances as si
from sci_boundary_arc import p_arc_single
from sci_cont_sched import DistCache, eval_config
from sci_cont_sweep import load_tau_region
from sci_ga_structure import build_stations, p_table

V = list(cm.VNAMES)
T = list(cm.TARGETS)
pmin = {(v, a): p_arc_single(cm.VINIT[i], cm.TARGETS[a])[0]
        for i, v in enumerate(V) for a in T}
tau = load_tau_region()
tgt = {i: tuple(cm.TARGETS[a]) for i, a in enumerate(T)}
v0 = {i: np.asarray(cm.VINIT[i], float) for i in range(len(V))}


def config_lb(tasks, pair):
    lb = 0.0
    for a, vs in pair.items():
        for v in vs:
            lb = max(lb, pmin[(v, a)])
    for v, seq in tasks.items():
        if len(seq) == 2:
            a, b = seq
            lb = max(lb, pmin[(v, a)] + cm.OBS_DUR + tau[(v, a)]
                     + tau[(v, b)])
    return lb


def gen_idle_structures():
    """yield (tasks, pair) for every idle structure with capacity 2."""
    for idle in V:
        act = [x for x in V if x != idle]
        for dv0, dv1 in itertools.permutations(act, 2):
            for p1 in itertools.permutations(T, 2):
                for p2 in itertools.permutations(T, 2):
                    cnt = {t: 0 for t in T}
                    for t in p1:
                        cnt[t] += 1
                    for t in p2:
                        cnt[t] += 1
                    if any(cnt[t] > 2 for t in T):
                        continue
                    need = [t for t in T if cnt[t] < 2]
                    if sum(2 - cnt[t] for t in need) != 2:
                        continue
                    rem = [x for x in act if x not in (dv0, dv1)]
                    # need 的槽数 = 2;分配 rem(2 辆单任务车)
                    if len(need) == 1:
                        t0 = need[0]
                        # 两辆单任务车按顺序服务 t0
                        for q0, q1 in itertools.permutations(rem, 2):
                            tasks = {dv0: list(p1), dv1: list(p2),
                                     q0: [t0], q1: [t0]}
                            pair = {t: [] for t in T}
                            for t in p1:
                                pair[t].append(dv0)
                            for t in p2:
                                pair[t].append(dv1)
                            pair[t0] += [q0, q1]
                            yield tasks, pair, idle
                    elif len(need) == 2:
                        for q0, q1 in itertools.permutations(rem, 2):
                            tasks = {dv0: list(p1), dv1: list(p2),
                                     q0: [need[0]], q1: [need[1]]}
                            pair = {t: [] for t in T}
                            for t in p1:
                                pair[t].append(dv0)
                            for t in p2:
                                pair[t].append(dv1)
                            pair[need[0]].append(q0)
                            pair[need[1]].append(q1)
                            yield tasks, pair, idle


def evaluate(tasks, inst, cands, pmat, stations, dc):
    """arc-argmin 站位评估(与 GA 适应度同口径),返回 makespan。"""
    vi = {v: i for i, v in enumerate(V)}
    ai = {a: i for i, a in enumerate(T)}
    tasks_i = {vi[v]: [ai[a] for a in seq] for v, seq in tasks.items()}
    sol = {(v, a): stations[(v, a)] for v, seq in tasks_i.items()
           for a in seq}
    pair_i = {}
    for a_i, a in enumerate(T):
        for v, seq in tasks.items():
            if a in seq:
                pair_i.setdefault(a_i, []).append(vi[v])
    m, _, _ = eval_config(sol, dc, tasks=tasks_i, pair=pair_i,
                          v0=v0, tgts=tgt)
    return m


def main():
    t0 = time.time()
    inst = si.gen_instance(20261124 + si.TAG_SEED["Sc"], 5, 3, 5)
    # 用基准几何(非随机实例):手工构造
    rects = np.array(cm.B_RECTS, dtype=float)
    inst = {"buildings": rects.tolist(),
            "vehicles": [tuple(v) for v in cm.VINIT],
            "targets": [tuple(v) for v in cm.TARGETS.values()]}
    cands, pmat, _, _, _ = p_table(inst)
    stations = build_stations(inst, cands, pmat)
    dc = DistCache(rects=rects)
    best_lb = None
    best_eval = None
    arg_lb = arg_eval = None
    n = 0
    for tasks, pair, idle in gen_idle_structures():
        n += 1
        lb = config_lb(tasks, pair)
        if best_lb is None or lb < best_lb:
            best_lb, arg_lb = lb, (idle, tasks, pair)
        m = evaluate(tasks, inst, cands, pmat, stations, dc)
        if best_eval is None or m < best_eval:
            best_eval, arg_eval = m, (idle, tasks)
        if n % 2000 == 0:
            print(f"  {n} 个结构 | min LB {best_lb:.4f} | "
                  f"min eval {best_eval:.4f} | {time.time()-t0:.0f}s",
                  flush=True)
    print("=" * 64)
    print(f"空闲结构总数: {n}")
    print(f"最小 config_lb = {best_lb:.4f} s | {arg_lb[0]} 空闲 | "
          f"tasks={arg_lb[1]}")
    print(f"最小实际评估 = {best_eval:.4f} s | {arg_eval[0]} 空闲 | "
          f"tasks={arg_eval[1]}")
    print(f"对比: 360 家族最优 10.3521 s")
    print(f"耗时 {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
