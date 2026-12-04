# -*- coding: utf-8 -*-
"""
sci_deadlock_audit.py — 随机算例结构池静态死锁审计 v2（带缓存 + Lc 重派生）。

背景（2026-11-27）：simulate 交叉验证抓到重调度环状互等死锁；eval_config
不动点语义对环结构给有限值，模拟器判不可行。v1 审计发现 Lc 池 15 结构中
1 个死锁（车3/车16 在预警 0/3 交叉配对）。本版：
  1) 六实例池重建 + 每标签缓存（pools/数据 pickle，重跑免重建）；
  2) 打印每标签死锁计数与死锁结构索引；
  3) 对有死锁的标签重派生 Table 4 口径排名：fixed_eval 粗筛 → top-3
     连续细化（剔除死锁）→ 最佳可行结构终值，与已报值对比。

用法：python sci_deadlock_audit.py            # 全量（含缓存）
      python sci_deadlock_audit.py rerun Lc   # 只重派生 Lc
"""
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sci_instances as si
from sci_inst_sched import (p_table, greedy_structures,
                            lb2_guided_structure, structure_deadlock)
from sci_lb2_matching import guided_matching
from sci_baseline_greedy import baseline_structures
import sci_lb2 as lb2m

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CACHE = os.path.join(RES, "sci_audit_cache")
os.makedirs(CACHE, exist_ok=True)

CONFIGS = [
    ("S", 10, 5, 5, 4, False, 2, 30),
    ("M", 25, 10, 6, 4, False, 1, 15),
    ("L", 50, 20, 8, 4, False, 1, 10),
    ("Sc", 8, 5, 5, 4, True, 1, 15),
    ("Mc", 15, 10, 6, 4, True, 1, 15),
    ("Lc", 30, 20, 8, 4, True, 1, 15),
]


def _t2j(tasks):
    return {str(v): [int(a) for a in seq] for v, seq in tasks.items()}


def _j2t(d):
    return {int(v): [int(a) for a in seq] for v, seq in d.items()}


def build_data(tag, nv, na, nb, n_var, scarce, use_cache=True):
    """重建实例数据 + 结构池（p_table/LB2 较慢，缓存到磁盘）。"""
    pk = os.path.join(CACHE, f"data_{tag}.pkl")
    if use_cache and os.path.exists(pk):
        with open(pk, "rb") as f:
            data = pickle.load(f)
        cands, pmat, pools = data["cands"], data["pmat"], data["pools"]
        return [_j2t(t) for t in pools], cands, pmat

    inst = si.load_instance(os.path.join(
        si.INSTDIR, f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
    rng = np.random.default_rng(20261125 + si.TAG_SEED.get(tag, 0))
    cands, pmat, rects, vehs, tgts = p_table(inst)
    structs = greedy_structures(pmat, rng, n_var=n_var)
    if scarce:
        stats, _, _, _ = lb2m.alert_stats(inst)
        lb2, link, chains = lb2m.lb2_solve(inst, stats, nv, na)
        structs = ([guided_matching(pmat, chains),
                    lb2_guided_structure(pmat, chains)] + structs)
    rng_b = np.random.default_rng(20261125 + si.TAG_SEED.get(tag, 0))
    structs += [t for m, t in baseline_structures(inst, cands, pmat, rng_b)]
    uniq, seen = [], set()
    for tasks in structs:
        key = tuple(sorted((v, tuple(seq)) for v, seq in tasks.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(tasks)
    with open(pk, "wb") as f:
        pickle.dump({"cands": cands, "pmat": pmat,
                     "pools": [_t2j(t) for t in uniq]}, f)
    return uniq, cands, pmat


def fixed_eval(tasks, cands, pmat):
    """与 sci_rerun_table4.fixed_eval 同口径（不动点语义，注意环结构）。"""
    from sci_boundary_arc import slew_at
    from sci_cpsat_compare import exact_dist_matrix
    from sci_cont_sched import DistCache, eval_config
    nv = pmat.shape[0]
    rects, vehs, tgts = _rects_tgts(tasks, cands, pmat)
    dc = DistCache(rects=rects)
    v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
    stations = {}
    for v, seq in tasks.items():
        for a in seq:
            C = cands[a]
            dmat = exact_dist_matrix(vehs[v].reshape(1, 2), C,
                                     rects=rects)[0][0]
            f = dmat / 3.0 + slew_at(C, tgts[a])
            stations[(v, a)] = C[int(np.argmin(f))]
    pair = {}
    for v, seq in tasks.items():
        for a in seq:
            pair.setdefault(a, []).append(v)
    m, _, _ = eval_config(stations, dc, tasks=tasks, pair=pair, v0=v0,
                          tgts=tgts)
    return m


_rect_cache = {}


def _rects_tgts(tasks, cands, pmat):
    """从缓存取实例 rects/vehs/tgts（audit 缓存里没存，重新载实例）。"""
    return _rects_tgts._data


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    rerun_tag = sys.argv[2] if len(sys.argv) > 2 else None
    final = json.load(open(os.path.join(RES, "sci_rerun_table4.json"),
                          encoding="utf-8"))
    print("=" * 72)
    print("Table 4/5 结构池静态死锁审计 v2")
    print("=" * 72)
    for tag, nv, na, nb, n_var, scarce, it_, sw_ in CONFIGS:
        if only and tag != only:
            continue
        inst = si.load_instance(os.path.join(
            si.INSTDIR, f"inst_{tag}_{nv}v_{na}a_{nb}b.json"))
        _rects_tgts._data = None
        rects = np.array(inst["buildings"], dtype=float)
        vehs = np.array(inst["vehicles"], dtype=float)
        tgts = [tuple(t) for t in inst["targets"]]
        _rects_tgts._data = (rects, vehs, tgts)
        pools, cands, pmat = build_data(tag, nv, na, nb, n_var, scarce)
        dead = [i for i, t in enumerate(pools) if structure_deadlock(t)]
        print(f"[{tag}] 池 {len(pools)} 结构 | 死锁 {len(dead)}"
              + (f" (索引 {dead})" if dead else "")
              + f" | 已报终值 {final[tag]['makespan']:.4f} s", flush=True)
        if dead and (rerun_tag is None or rerun_tag == tag):
            print(f"  >> {tag} 重派生（剔除死锁结构）:", flush=True)
            scored = []
            for i, tasks in enumerate(pools):
                m = fixed_eval(tasks, cands, pmat)
                scored.append((m, i, tasks))
            scored.sort(key=lambda x: x[0])
            for rank, (m0, i, tasks) in enumerate(scored[:5]):
                flag = " [死锁!]" if i in dead else ""
                print(f"    #{rank} 粗筛 {m0:.4f} (池索引 {i}){flag}",
                      flush=True)
            # top-3 有效结构连续细化
            from sci_cont_sched import DistCache, local_search
            from sci_boundary_arc import slew_at
            from sci_cpsat_compare import exact_dist_matrix
            dc = DistCache(rects=rects)
            v0 = {v: np.asarray(vehs[v], float) for v in range(nv)}
            best_m, best_i = np.inf, None
            for rank, (m0, i, tasks) in enumerate(scored[:5]):
                if i in dead:
                    continue
                sol0 = {}
                for v, seq in tasks.items():
                    for a in seq:
                        C = cands[a]
                        dmat = exact_dist_matrix(
                            vehs[v].reshape(1, 2), C, rects=rects)[0][0]
                        f = dmat / 3.0 + slew_at(C, tgts[a])
                        sol0[(v, a)] = C[int(np.argmin(f))]
                pair = {}
                for v, seq in tasks.items():
                    for a in seq:
                        pair.setdefault(a, []).append(v)
                st1, m1 = local_search(sol0, dc, tasks=tasks, pair=pair,
                                       v0=v0, tgts=tgts, rects=rects,
                                       iters=it_, max_sweeps=sw_)
                print(f"    [池{i}] 细化 {m1:.4f}", flush=True)
                if m1 < best_m:
                    best_m, best_i = m1, i
            print(f"  >> {tag} 剔除死锁后最佳可行: {best_m:.4f} s"
                  f"（池索引 {best_i}）；已报 {final[tag]['makespan']:.4f}"
                  f"；差异 {best_m - final[tag]['makespan']:+.4f} s",
                  flush=True)


if __name__ == "__main__":
    main()
