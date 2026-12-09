# -*- coding: utf-8 -*-
"""
sci_excl_chains.py — 基准结构族排除链 LB(修复后 τ_min):
1) 三任务车结构族的最小 config_lb;
2) 含空闲车结构族的最小 config_lb。
供论文 §3 修订使用(旧值 14.06/12.51 基于修复前 τ_min,需更新)。
"""
import itertools
import time

import common as cm
from sci_boundary_arc import p_arc_single
from sci_cont_sweep import load_tau_region

V = list(cm.VNAMES)
T = list(cm.TARGETS)
pmin = {(v, a): p_arc_single(cm.VINIT[i], cm.TARGETS[a])[0]
        for i, v in enumerate(V) for a in T}
tau = load_tau_region()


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
        if len(seq) == 3:
            a, b, c = seq
            lb = max(lb, pmin[(v, a)] + 2 * cm.OBS_DUR + tau[(v, a)]
                     + 2 * tau[(v, b)] + tau[(v, c)])
    return lb


def three_task_min():
    best = None
    arg = None
    for v3 in V:
        others = [x for x in V if x != v3]
        for a, b, c in itertools.permutations(T, 3):
            for p1, p2, p3 in itertools.permutations(others, 3):
                tasks = {v3: [a, b, c]}
                pair = {a: [v3, p1], b: [v3, p2], c: [v3, p3]}
                lb = config_lb(tasks, pair)
                if best is None or lb < best:
                    best, arg = lb, (v3, (a, b, c), (p1, p2, p3))
    return best, arg


def idle_min():
    """空闲族:一车空闲,4 车覆盖 6 槽。分 A(两辆双任务)与 B(一辆三任务)。"""
    best = None
    arg = None
    for idle in V:
        act = [x for x in V if x != idle]
        # A: 两辆双任务车(dv0,dv1),各有序 2 目标;其余 2 车各 1 槽
        for dv0, dv1 in itertools.permutations(act, 2):
            rem = [x for x in act if x not in (dv0, dv1)]
            for p1 in itertools.permutations(T, 2):
                cnt = {t: 0 for t in T}
                for t in p1:
                    cnt[t] += 1
                for p2 in itertools.permutations(T, 2):
                    c2 = dict(cnt)
                    for t in p2:
                        c2[t] += 1
                    if any(c2[t] > 2 for t in T):
                        continue
                    need = [t for t in T if c2[t] == 0]
                    if len(need) != 2:
                        continue
                    for q1, q2 in itertools.permutations(rem, 2):
                        tasks = {dv0: list(p1), dv1: list(p2)}
                        pair = {t: [] for t in T}
                        for t in p1:
                            pair[t].append(dv0)
                        for t in p2:
                            pair[t].append(dv1)
                        pair[need[0]].append(q1)
                        pair[need[1]].append(q2)
                        lb = config_lb(tasks, pair)
                        if best is None or lb < best:
                            best, arg = lb, (idle, 'A', dv0, p1, dv1, p2,
                                             need, (q1, q2))
        # B: 一辆三任务车 + 两辆单任务车 + 一车空闲?4 车覆盖 6 槽:
        #    3 任务车占 3 槽,余 3 槽需 2 车 → 一车 2 槽(双任务)、一车 1 槽
        #    已含于 A 的 dv 选择?A 要求两辆双任务车;此形是一双一单。补:
        for v3 in act:
            rem3 = [x for x in act if x != v3]
            for a, b, c in itertools.permutations(T, 3):
                for p1, p2, p3 in itertools.permutations(rem3, 3):
                    tasks = {v3: [a, b, c]}
                    pair = {a: [v3, p1], b: [v3, p2], c: [v3, p3]}
                    lb = config_lb(tasks, pair)
                    if best is None or lb < best:
                        best, arg = lb, (idle, 'B', v3, (a, b, c))
    return best, arg


if __name__ == "__main__":
    t0 = time.time()
    b3, a3 = three_task_min()
    print(f"三任务族 min config_lb = {b3:.4f} s | {a3} | {time.time()-t0:.1f}s",
          flush=True)
    t1 = time.time()
    b4, a4 = idle_min()
    print(f"空闲族 min config_lb = {b4:.4f} s | {a4} | {time.time()-t1:.1f}s",
          flush=True)
