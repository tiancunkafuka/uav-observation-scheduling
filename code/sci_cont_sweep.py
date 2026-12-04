# -*- coding: utf-8 -*-
"""
sci_cont_sweep.py — 360 结构 × 连续站位优化扫描（LB 剪枝）。

对全部 360 个双班车结构（v: a→b，pa/pb 为配对，c 由剩余两车服务）：
  1. 用弧上单预警表 p(v,a)（精确）构造快速下界 LB(cfg)：
     LB = max( p(v,a), p(pa,a), p(v,a)+5+tau_min(v,a), p(pb,b)+5,
               p(pc1,c), p(pc2,c) )  （tau_min = v 在 a 的最优站位转向）
     实际还含 b 的双车指向，更紧的 LB 留待逐配置精确评估前再算；
  2. LB >= best + tol 的配置剪枝；
  3. 剩余配置跑连续局部搜索（多起点：弧上 argmin + p-最优站 + v0）；
  4. 汇总：连续口径的全局最优与结构分布，对比论文 10.3702。
"""
import itertools
import os
import time

import numpy as np

import common as cm
from sci_boundary_arc import p_arc_single
from sci_cont_sched import (DistCache, eval_config, feasible, local_search,
                            slew_at)

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")

ALERTS = list(cm.TARGETS)
PAPER_OPT = 10.3702
TOL = 0.5          # LB 剪枝容差（s）：LB 比当前最优差超过 TOL 的配置跳过


def make_configs():
    """全部 360 个双班车结构：tasks + pair dict。"""
    for v in cm.VNAMES:
        for a, b in itertools.permutations(ALERTS, 2):
            others = [w for w in cm.VNAMES if w != v]
            for pa in others:
                for pb in others:
                    if pb == pa:
                        continue
                    c = (set(ALERTS) - {a, b}).pop()
                    pc1, pc2 = [w for w in others if w not in (pa, pb)]
                    tasks = {w: [x] for w, x in
                             ((pa, a), (pb, b), (pc1, c), (pc2, c))}
                    tasks[v] = [a, b]
                    pair = {a: [v, pa], b: [v, pb], c: [pc1, pc2]}
                    yield (v, a, b, pa, pb, c, pc1, pc2), tasks, pair


def config_lb(tasks, pair, pmin, tau_min):
    """结构下界 LB4（2026-11-28 修正版）。

    对双班车 v: a→b，由复位规则：
      obs[b] >= obs[a] + 5 + reset(s_a,a) + travel + slew(s_b,b)
             >= p_min(v,a) + 5 + tau_min[(v,a)] + tau_min[(v,b)]
    其中 tau_min 必须是"区域内最小 slew 的安全下估计"
    （sci_tau_region.json，网格最小 + Lipschitz 修正），
    不能用 p-argmin 站位的 slew（那会高估下界、错误剪枝）。"""
    lb = 0.0
    for a, vs in pair.items():
        for v in vs:
            lb = max(lb, pmin[(v, a)])
    for v, seq in tasks.items():
        if len(seq) == 2:
            a, b = seq
            lb = max(lb, pmin[(v, a)] + cm.OBS_DUR + tau_min[(v, a)]
                     + tau_min[(v, b)])
    return lb


def load_tau_region():
    """安全 τ 表：区域内最小 slew（0.1 m 网格最小 − Lipschitz 修正）。"""
    import json
    with open(os.path.join(RESDIR, "sci_tau_region.json"),
              encoding="utf-8") as f:
        d = json.load(f)
    return {tuple(k.split("->")): float(v) for k, v in d.items()}


def start_stations(tasks, pmin):
    """起点池（两个）：起点 1 = v0（不可观测处用弧上 argmin）；
    起点 2 = 全部弧上 argmin。"""
    st1, st2 = {}, {}
    for v, seq in tasks.items():
        v0 = cm.VINIT[cm.VNAMES.index(v)]
        for a in seq:
            _, _, argpts = p_arc_single(v0, cm.TARGETS[a])
            arg_s = (np.asarray(argpts[0], float) if len(argpts)
                     else v0.astype(float))
            st1[(v, a)] = (v0.astype(float) if feasible(v0, a) else arg_s)
            st2[(v, a)] = arg_s
    return [st1, st2]


def main():
    dc = DistCache()
    # 单预警表（弧上精确）——全局共享
    pmin = {}
    for a in ALERTS:
        tgt = cm.TARGETS[a]
        for vi, v in enumerate(cm.VNAMES):
            v0 = cm.VINIT[vi]
            p, _, argpts = p_arc_single(v0, tgt)
            pmin[(v, a)] = p
    tau_min = load_tau_region()
    print("=" * 72)
    print("360 结构连续扫描（LB 剪枝）")
    print("=" * 72)
    t_all = time.time()
    results = []
    n_skip = 0
    best = PAPER_OPT            # 以论文证书最优为初始基准
    for cfg, tasks, pair in make_configs():
        lb = config_lb(tasks, pair, pmin, tau_min)
        if lb >= best + TOL:
            n_skip += 1
            continue
        m1 = np.inf
        for st0 in start_stations(tasks, pmin):
            st2, m = local_search(st0, dc, tasks=tasks, pair=pair)
            m1 = min(m1, m)
        results.append((m1, cfg))
        if m1 < best:
            best = m1
            print(f"  新最优 {best:.4f} s: {cfg[0]} {cfg[1]}→{cfg[2]} "
                  f"(pa={cfg[3]}, pb={cfg[4]}, c={cfg[5]} 由 "
                  f"{cfg[6]}+{cfg[7]})", flush=True)
    print("\n" + "=" * 72)
    print(f"扫描完成: 评估 {len(results)} 个配置, LB 剪枝 {n_skip} 个, "
          f"用时 {time.time() - t_all:.1f} s")
    print(f"连续口径全局最优: {best:.4f} s (论文证书 10.3702, "
          f"改进 {PAPER_OPT - best:+.4f} s)")
    results.sort()
    print("最优 5 个结构:")
    for m, cfg in results[:5]:
        print(f"  {m:.4f} s  {cfg[0]} {cfg[1]}→{cfg[2]} pa={cfg[3]} "
              f"pb={cfg[4]} c={cfg[5]}:{cfg[6]}+{cfg[7]}")
    return best, results


if __name__ == "__main__":
    main()
