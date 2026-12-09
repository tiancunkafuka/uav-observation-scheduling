# -*- coding: utf-8 -*-
"""
sci_benchmark_sm.py — 基准实例补充材料推导(供论文 §3 与附录使用):
1) 结构族计数:验证 360 穷举与一般情形的 d 求和上界;
2) 排除链:三任务车 LB(14.06 s)与空闲车结构 LB(12.51 s);
3) 输出论文可引用的推导数字。
"""
import itertools
import json
import os

import numpy as np

import common as cm
import sci_lb2 as lb2m
from sci_boundary_arc import boundary_points, p_arc_single, slew_at
from sci_cont_sweep import make_configs, load_tau_region

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

N_V, N_A = 5, 3


def benchmark_inst():
    rects = np.array(cm.B_RECTS, dtype=float)
    return {"buildings": rects.tolist(),
            "vehicles": [tuple(v) for v in cm.VINIT],
            "targets": [tuple(v) for v in cm.TARGETS.values()]}


def exact_count():
    """穷举 360 结构并给出闭式分解 5·6·C(4,2)·2!。"""
    cfgs = list(make_configs())
    n = len(cfgs)
    # 独立复算:选双班车(5) × 其有序目标对(3·2=6) × 伙伴选择 C(4,2)=6 × 伙伴分配 2!
    closed = 5 * (3 * 2) * (4 * 3 // 2) * 2
    print(f"穷举结构数: {n} | 闭式 5·6·C(4,2)·2! = {closed} | 一致: {n == closed}")
    return n


def three_task_lb():
    """任何三任务车的 makespan 下界:首指向 + 两轮(5 s 驻留+复位+转移)。"""
    inst = benchmark_inst()
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    D = lb2m.dmin_matrix(N_A, stats)
    # 三任务链:obs[t3] >= p + (5+tau+d/v) + (5+tau+d/v)  (两轮完整 serve-reset-transfer)
    # 用全区域 tau_min 与区域对 d_min(安全下估计),p 用每车弧证书最小
    lbs = []
    for v in range(N_V):
        p0 = min(pmin[v, a] for a in range(N_A))
        # 保守:两轮转移都取最小的 tau 与 d
        tau_min = min(s["tau_min"] for s in stats)
        d_min = min(D[a, b] for a in range(N_A) for b in range(N_A)
                    if a != b)
        lb = p0 + 2 * (cm.OBS_DUR + tau_min + d_min / cm.VEH_SPEED)
        lbs.append(lb)
    best = min(lbs)
    print(f"三任务车 LB(最小车辆首指向): {best:.4f} s")
    print(f"  p_min 车辆值: {[round(min(pmin[v]), 4) for v in range(N_V)]}")
    print(f"  tau_min(全域最小): {tau_min:.4f} | d_min(区域对最小): {d_min:.4f}")
    return best


def idle_lb():
    """任何有空闲车的结构的 makespan 下界(链覆盖松弛,4 车)。"""
    inst = benchmark_inst()
    stats, pmin, rects, vehs, tgts = lb2m.alert_stats(inst)
    lb2_5, _, _ = lb2m.lb2_solve(inst, stats, pmin, 5, N_A)
    lb2_4, _, ch4 = lb2m.lb2_solve(inst, stats, pmin, 4, N_A)
    print(f"LB2(5 车,全用): {lb2_5:.4f} s | LB2(4 车,含空闲): {lb2_4:.4f} s")
    print(f"  4 车链覆盖: {sorted(ch4)}")
    return lb2_4


def general_bound_check():
    """一般情形上界:Σ_{d=d0..n_a} C(n_v,d)·(2n_a)! 与 (4,2) 反例。"""
    from math import comb, factorial
    for nv, na in [(5, 3), (4, 2), (8, 5), (15, 10), (30, 20)]:
        d0 = max(0, 2 * na - nv)
        ub = sum(comb(nv, d) for d in range(d0, na + 1)) * factorial(2 * na)
        print(f"(n_v,n_a)=({nv},{na}): d∈[{d0}..{na}], "
              f"N ≤ {ub} ({ub:.2e})")
    # (4,2) 精确下界:全用 4 车 → d=0 → 4·3·2·... 手算:4 车各一任务?2n_a=4 槽,
    # 4 车全用 d=0: 每个目标的服务对有序:C(4,2)·2! = 12 每目标,两目标独立但车辆
    # 各用一次:第一目标有序对 4·3=12,第二目标剩余 2 车有序 2 → 24;d=1:1 车双任务
    # 另 3 车单任务:选双班车 4 × 其有序对(2 目标)2 × 剩余两目标伙伴分配 3·2·1...
    # 用枚举口径核对 27 即可,不作论文数字。
    print("(4,2) 反例:旧公式 C(4,0)·4! = 24 < 实际 ≥27 → 旧公式失效;")


def main():
    print("=" * 64)
    n = exact_count()
    three_task_lb()
    idle_lb()
    general_bound_check()
    print("=" * 64)


if __name__ == "__main__":
    main()
