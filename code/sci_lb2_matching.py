# -*- coding: utf-8 -*-
"""
sci_lb2_matching.py — LB2 引导结构的车辆-链最小代价匹配（Lc 间隙修复）。

旧版 lb2_guided_structure 用贪心：链按 min_p 排序逐个抢空闲车，链之间
互相"抢车"导致次优分配——Lc（30 车 20 警）间隙 22.53 s 的已定位瓶颈。
本脚本把链→车、单任务→车两阶段分配换成 Hungarian（scipy），并在
Sc/Mc/Lc 上与贪心引导结构对比，重跑连续细化（+Sc/Mc 逐结构证书）。
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import linear_sum_assignment

import common as cm
from sci_boundary_arc import slew_at
from sci_cpsat_compare import exact_dist_matrix
from sci_inst_sched import p_table, certify_structure
from sci_cont_sched import DistCache, local_search
import sci_instances as si
import sci_lb2 as lb2m

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
BIG = 1e9


def guided_matching(pmat, chains):
    """链覆盖 → 结构：链与车做 Hungarian 最小代价匹配（代价 = p 和），
    单任务在剩余车上再匹配一次。返回 tasks {v: [a,...]}。"""
    nv, na = pmat.shape
    cnt = {a: 2 for a in range(na)}
    for a, b in chains:
        cnt[a] -= 1
        cnt[b] -= 1
    tasks = {}
    used = set()
    if chains:
        C = np.full((len(chains), nv), BIG)
        for j, (a, b) in enumerate(chains):
            C[j] = pmat[:, a] + pmat[:, b]
        rj, cv = linear_sum_assignment(C)
        for j, v in zip(rj, cv):
            a, b = chains[j]
            tasks[v] = [a, b] if pmat[v, a] <= pmat[v, b] else [b, a]
            used.add(v)
    singles = [a for a in range(na) for _ in range(cnt[a])]
    if singles:
        C2 = np.full((len(singles), nv), BIG)
        for j, a in enumerate(singles):
            C2[j] = pmat[:, a]
        C2[:, sorted(used)] = BIG
        rj2, cv2 = linear_sum_assignment(C2)
        for j, v in zip(rj2, cv2):
            tasks[v] = [singles[j]]
            used.add(v)
    return tasks


def run_guided(tag, tasks, inst, cands, pmat, rects, vehs, tgts,
               it_=1, sw_=15, certify=True, label=""):
    """对单个引导结构跑连续细化（+ 可选逐结构证书）。"""
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(len(vehs))}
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
    st1, m1 = local_search(sol0, dc, tasks=tasks, pair=pair, v0=v0,
                           tgts=tgts, rects=rects, iters=it_,
                           max_sweeps=sw_)
    m_cp, cp_opt = np.inf, False
    if certify:
        m_cp, cp_opt = certify_structure(inst, tasks, st1)
    m = min(m1, m_cp) if cp_opt else m1
    print(f"  [{label}] 连续 {m1:.4f}" +
          (f" | CP-SAT {'OPT ' + format(m_cp, '.4f') if cp_opt else '未证'}"
           if certify else "") +
          f" => {m:.4f} s", flush=True)
    return m


def main():
    print("=" * 72)
    print("LB2 引导结构：贪心 vs Hungarian 匹配（Sc/Mc/Lc）")
    print("=" * 72)
    results = {}
    for tag, nv, na, nb in [("Sc", 8, 5, 5), ("Mc", 15, 10, 6),
                            ("Lc", 30, 20, 8)]:
        print(f"\n[{tag}] {nv} 车 × {na} 警", flush=True)
        inst = si.load_instance(os.path.join(
            si.INSTDIR, f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
        stats, rects, vehs, tgts = lb2m.alert_stats(inst)
        lb2, link, chains = lb2m.lb2_solve(inst, stats, nv, na)
        lb1 = float(max(s["q"] for s in stats))
        cands, pmat, rects, vehs, tgts = p_table(inst)
        print(f"  LB1 = {lb1:.4f} | LB2 = {lb2:.4f} | "
              f"链覆盖 {sorted(chains)}", flush=True)

        from sci_inst_sched import lb2_guided_structure
        t_g = lb2_guided_structure(pmat, chains)
        t_m = guided_matching(pmat, chains)
        same = (sorted((v, tuple(s)) for v, s in t_g.items()) ==
                sorted((v, tuple(s)) for v, s in t_m.items()))
        print(f"  贪心与匹配结构相同: {same}", flush=True)

        t0 = time.time()
        certify = tag in ("Sc", "Mc")
        m_g = run_guided(tag, t_g, inst, cands, pmat, rects, vehs, tgts,
                         certify=certify, label="贪心引导")
        m_m = run_guided(tag, t_m, inst, cands, pmat, rects, vehs, tgts,
                         certify=certify, label="匹配引导")
        results[tag] = {"lb1": lb1, "lb2": lb2, "greedy": m_g,
                        "matching": m_m, "same": same,
                        "t_sec": round(time.time() - t0, 1)}
        print(f"  => 贪心 {m_g:.4f} vs 匹配 {m_m:.4f} | "
              f"间隙(匹配) {m_m - lb2:.4f} s | 用时 "
              f"{results[tag]['t_sec']} s", flush=True)
    print("\n" + "=" * 72)
    for tag, r in results.items():
        print(f"{tag}: LB1={r['lb1']:.4f} LB2={r['lb2']:.4f} | "
              f"贪心 {r['greedy']:.4f} | 匹配 {r['matching']:.4f} | "
              f"改进 {r['greedy'] - r['matching']:+.4f} s | "
              f"间隙 {r['matching'] - r['lb2']:.4f}")
    import json
    with open(os.path.join(RESDIR, "sci_lb2_matching.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
