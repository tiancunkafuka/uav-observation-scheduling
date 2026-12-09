# -*- coding: utf-8 -*-
"""
sci_idle_refine.py — 对评估值最小的 30 个空闲结构做多起点局部搜索细化,
给出"空闲结构最优 makespan"的经验性排除数字(与主实验同评估语义)。
"""
import heapq
import itertools
import time

import numpy as np

import common as cm
from sci_boundary_arc import slew_at
from sci_cont_sched import DistCache, eval_config, local_search
from sci_ga_structure import build_stations, p_table

V = list(cm.VNAMES)
T = list(cm.TARGETS)
vi = {v: i for i, v in enumerate(V)}
ai = {a: i for i, a in enumerate(T)}
tgt = {i: tuple(cm.TARGETS[a]) for i, a in enumerate(T)}
v0 = {i: np.asarray(cm.VINIT[i], float) for i in range(len(V))}
rects = np.array(cm.B_RECTS, dtype=float)
inst = {"buildings": rects.tolist(),
        "vehicles": [tuple(v) for v in cm.VINIT],
        "targets": [tuple(v) for v in cm.TARGETS.values()]}
cands, pmat, _, _, _ = p_table(inst)
stations = build_stations(inst, cands, pmat)
dc = DistCache(rects=rects)


def gen():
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
                    if len(need) == 1:
                        for q0, q1 in itertools.permutations(rem, 2):
                            yield {dv0: list(p1), dv1: list(p2),
                                   q0: [need[0]], q1: [need[0]]}, idle
                    else:
                        for q0, q1 in itertools.permutations(rem, 2):
                            yield {dv0: list(p1), dv1: list(p2),
                                   q0: [need[0]], q1: [need[1]]}, idle


def ev(tasks):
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
    return m, tasks_i, pair_i


def main():
    t0 = time.time()
    top = []
    counter = 0
    for tasks, idle in gen():
        m, tasks_i, pair_i = ev(tasks)
        counter += 1
        entry = (-m, counter, idle, tasks, tasks_i, pair_i)
        if len(top) < 30:
            heapq.heappush(top, entry)
        elif -m > top[0][0]:
            heapq.heapreplace(top, entry)
    print(f"枚举完成, top-30 收集完毕 ({time.time()-t0:.0f} s)")
    best_ref = np.inf
    best_arg = None
    for k, (negm, _c, idle, tasks, tasks_i, pair_i) in enumerate(sorted(top)):
        sol = {(v, a): stations[(v, a)] for v, seq in tasks_i.items()
               for a in seq}
        st1, m1 = local_search(sol, dc, tasks=tasks_i, pair=pair_i,
                               v0=v0, tgts=tgt, rects=rects)
        print(f"  [{k+1}/30] idle={idle} arc-argmin={-negm:.4f} "
              f"-> 细化 {m1:.4f}", flush=True)
        if m1 < best_ref:
            best_ref, best_arg = m1, (idle, tasks)
    print("=" * 64)
    print(f"30 个最佳空闲结构细化后的最小值: {best_ref:.4f} s")
    print(f"最佳空闲结构: idle={best_arg[0]} tasks={best_arg[1]}")
    print(f"对比: 360 家族认证值 10.3521 s;差 {best_ref-10.3521:.4f} s")
    print(f"耗时 {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
